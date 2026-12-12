"""Bilevel LoRA fine-tuning of Pythia-1B on AG News. Run as a module from BOAT."""

import argparse
import json
import time
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

from . import data, pythia
from .report import summarize
from .training import CONFIGS, NOISE, metrics, train


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--na_op", choices=["RAD", "NS", "CG"])
    mode.add_argument(
        "--compare", action="store_true", help="Run both controls and all three solvers"
    )
    parser.add_argument("--model", type=Path, help="Local Pythia-1B checkpoint and tokenizer")
    parser.add_argument(
        "--data-dir", type=Path, help="Local AG News train.parquet and test.parquet"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("examples/data/llm_finetuning"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.encode_batch_size, args.rank) < 1:
        parser.error("Steps, batch sizes and rank must be positive")
    if args.batch_size < 2:
        parser.error("Learning relative source weights needs at least two examples per batch")
    return args


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.no_grad()
def test_model(model, tokenizer, rows, targets, ids, batch_size, output):
    """Run the whole model on official test prompts with no label constraints."""
    totals = {}
    predictions = torch.empty_like(targets)
    for indices, inputs, last in pythia.batches(tokenizer, rows, batch_size):
        hidden = model.gpt_neox(**inputs, use_cache=False).last_hidden_state
        scores = model.embed_out(hidden[last])
        predictions[indices] = scores.argmax(1)
        for key, value in metrics(scores, targets[indices], ids).items():
            totals[key] = totals.get(key, 0.0) + len(indices) * value
    write_json(output / "predictions.json", predictions.tolist())
    return {key: total / len(rows) for key, total in totals.items()}


def main():
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("This Pythia-1B example requires a CUDA GPU")
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    config = json.loads((CONFIGS / "boat_config_llm.json").read_text())
    methods = (
        ["uniform", "pooled", "RAD", "NS", "CG"]
        if args.compare
        else [args.na_op or config["na_op"][0]]
    )
    model, tokenizer = pythia.load_model(args.model)
    ids = pythia.label_ids(tokenizer)
    raw = data.load_splits(args.data_dir)
    splits = {}
    seen = set()
    for name, (texts, labels) in raw.items():
        rows = pythia.encode(tokenizer, texts, max_length=128)
        prompts = set(map(tuple, rows))
        if seen.intersection(prompts):
            raise ValueError(f"Overlapping tokenized prompts in {name}")
        seen.update(prompts)
        target = torch.tensor(labels, device="cuda")
        if name == "test":
            test_rows, test_targets = rows, ids[target]
        else:
            print("Caching", name, len(rows), flush=True)
            splits[name] = (
                *pythia.extract(model, tokenizer, rows, args.encode_batch_size),
                target,
            )

    frozen = {"norm": model.gpt_neox.final_layer_norm, "head": model.embed_out}
    weight = pythia.projection(model).weight
    original = weight.detach().clone()

    def evaluate(output):
        return test_model(
            model, tokenizer, test_rows, test_targets, ids, args.encode_batch_size, output
        )

    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "parameters": model.num_parameters(),
        "model": str(args.model or pythia.MODEL),
        "label_ids": ids.tolist(),
        "noise": NOISE,
        "model_revision": None if args.model else pythia.REVISION,
        "dataset": str(args.data_dir or data.DATASET),
        "dataset_revision": None if args.data_dir else data.REVISION,
        "split_seed": data.SPLIT_SEED,
        "sizes": {key: len(value[0]) for key, value in raw.items()},
        "steps": args.steps,
        "rank": args.rank,
        "batch_size": args.batch_size,
        "encode_batch_size": args.encode_batch_size,
        "default_boat_config": config,
        "loss_config": json.loads((CONFIGS / "loss_config_llm.json").read_text()),
        "base": evaluate(root),
        "runs": [],
    }
    print("Base test", report["base"], flush=True)
    for seed in args.seeds:
        for method in methods:
            output = root / str(seed) / method
            print("Seed", seed, method, flush=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            adapter, history = train(
                method, splits, frozen, ids, output, args.steps, seed, args.rank, args.batch_size
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            write_json(output / "validation.json", history)
            checkpoint = output / "adapter.safetensors"
            save_file({"A": adapter[0].weight, "B": adapter[1].weight}, str(checkpoint))
            # Test the saved update, then restore the exact base weights for the next run.
            pythia.merge_adapter(model, checkpoint)
            test = evaluate(output)
            weight.copy_(original)
            result = {
                "seed": seed,
                "method": method,
                "train_seconds": elapsed,
                "trainable_adapter": sum(p.numel() for p in adapter.parameters()),
                "validation": history[-1],
                "test": test,
            }
            print(method, "test", test, flush=True)
            report["runs"].append(result)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            write_json(root / "results.json", report)
    if args.compare:
        summarize(root)


if __name__ == "__main__":
    main()
