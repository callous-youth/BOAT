"""Learn source weights (upper level) and a Pythia-1B LoRA adapter (lower level).

From the BOAT root, with CUDA PyTorch and the BOAT dependencies installed:
    python -m pip install transformers==4.45.1 pyarrow==17.0.0 safetensors huggingface-hub
    python examples/llm_finetuning/llm_finetuning.py --na_op CG
    python examples/llm_finetuning/llm_finetuning.py --compare --seeds 42 43 44

AG News labels are corrupted only in the lower split. The upper split stays clean.
Use --compare to run two equal-weight controls and BOAT's RAD, NS and CG solvers.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = Path(__file__).resolve().parent / "configs"
sys.path.insert(0, str(ROOT))

import boat_torch
from examples.llm_finetuning.configs.loss_func_llm import ll_loss, logits

TOPICS = [" World", " Sports", " Business", " Technology"]
NOISE = [0.0, 0.2, 0.5, 0.8]
SOLVERS = ["RAD", "NS", "CG"]
BOAT_CONFIG = json.loads((CONFIGS / "boat_config_llm.json").read_text())
LOSS_CONFIG = json.loads((CONFIGS / "loss_config_llm.json").read_text())


def load_splits(data_dir):
    """Sample disjoint balanced splits and preserve the full official test set."""

    def read(split):
        path = (
            data_dir / f"{split}.parquet"
            if data_dir
            else hf_hub_download(
                "fancyzhx/ag_news",
                f"data/{split}-00000-of-00001.parquet",
                repo_type="dataset",
                revision="eb185aade064a813bc0b7f42de02595523103ca4",
            )
        )
        table = pq.read_table(path, columns=["text", "label"]).to_pydict()
        return table["text"], table["label"]

    test = read("test")
    seen = set(test[0])
    groups = [[] for _ in TOPICS]
    for text, label in zip(*read("train")):
        if text not in seen:
            groups[label].append(text)
            seen.add(text)

    rng = random.Random(42)
    for group in groups:
        rng.shuffle(group)
    splits = {}
    for name, size in [("train", 16384), ("meta", 1024), ("val", 1024)]:
        rows = [(g.pop(), i) for i, g in enumerate(groups) for _ in range(size // 4)]
        rng.shuffle(rows)
        texts, labels = zip(*rows)
        splits[name] = (list(texts), list(labels))
    splits["test"] = test
    return splits


def load_model(path):
    source = path or "EleutherAI/pythia-1b"
    options = (
        {"local_files_only": True} if path else {"revision": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"}
    )
    tokenizer = AutoTokenizer.from_pretrained(source, clean_up_tokenization_spaces=False, **options)
    tokenizer.pad_token = tokenizer.eos_token
    tokens = tokenizer(TOPICS, add_special_tokens=False).input_ids
    if any(len(t) != 1 for t in tokens):
        raise ValueError("Each topic must be a single token")
    model = (
        AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=torch.float16, use_safetensors=True, **options
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    proj = model.gpt_neox.layers[-1].mlp.dense_4h_to_h.float()
    proj.register_forward_pre_hook(lambda module, args: (args[0].float(),))
    model.gpt_neox.final_layer_norm.float()
    model.embed_out.float()
    return model, tokenizer, proj, torch.tensor(tokens, device="cuda").flatten()


def batches(tokenizer, rows, size):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    for start in range(0, len(rows), size):
        idx = order[start : start + size]
        inputs = tokenizer.pad(
            {"input_ids": [rows[i] for i in idx]}, padding=True, return_tensors="pt"
        ).to("cuda")
        last = (torch.arange(len(idx), device="cuda"), inputs.attention_mask.sum(1) - 1)
        yield idx, inputs, last


@torch.no_grad()
def prepare_data(model, tokenizer, proj, args):
    # At the last token, the LoRA update adds B(A(x)) to the pre-norm residual.
    # Everything needed before this addition is frozen and can be cached once.
    def save_input(module, inputs):
        x[idx] = inputs[0][last].half()

    def save_residual(module, inputs):
        residual[idx] = inputs[0][last]

    suffix = tokenizer.encode("\nTopic:", add_special_tokens=False)
    seen, splits = set(), {}
    for name, (texts, labels) in load_splits(args.data_dir).items():
        tokens = tokenizer(
            texts, add_special_tokens=False, truncation=True, max_length=128 - len(suffix)
        ).input_ids
        rows = [t + suffix for t in tokens]
        prompts = set(map(tuple, rows))
        if seen.intersection(prompts):
            raise ValueError(f"Overlapping prompts in {name}")
        seen.update(prompts)
        if name == "test":
            splits[name] = (rows, torch.tensor(labels, device="cuda"))
            continue
        print("Caching", name, len(rows), flush=True)
        x = torch.empty(len(rows), proj.in_features, device="cuda", dtype=torch.float16)
        residual = torch.empty(len(rows), proj.out_features, device="cuda")
        norm = model.gpt_neox.final_layer_norm
        with proj.register_forward_pre_hook(save_input), norm.register_forward_pre_hook(save_residual):
            for idx, inputs, last in batches(tokenizer, rows, args.encode_batch_size):
                model.gpt_neox(**inputs, use_cache=False)
        splits[name] = (x, residual, torch.tensor(labels, device="cuda"))
    return splits


def noisy_labels(labels, seed):
    rng = torch.Generator().manual_seed(seed)
    source = torch.randint(len(NOISE), labels.shape, generator=rng)
    flip = torch.rand(labels.shape, generator=rng) < torch.tensor(NOISE)[source]
    offset = torch.randint(1, len(TOPICS), labels.shape, generator=rng)
    noisy = (labels.cpu() + flip * offset) % len(TOPICS)
    return noisy.cuda(), source.cuda()


def train(method, seed, splits, model, ids, output, args):
    config = BOAT_CONFIG.copy()
    torch.manual_seed(seed)
    x, residual, labels = splits["train"]
    noisy, source = noisy_labels(labels, seed)
    lower_data = (x, residual, noisy)
    meta = splits["meta"]
    if method == "pooled":
        # Give the equal-weight control the same clean examples as the upper level.
        lower_data = tuple(torch.cat([a, b]) for a, b in zip(lower_data, meta))
        source = torch.cat([source, torch.zeros_like(meta[2])])

    def batch(data, idx):
        features, base, target = data
        return dict(
            x=features[idx].float(),
            residual=base[idx],
            target=ids[target[idx]],
            norm=model.gpt_neox.final_layer_norm,
            head=model.embed_out,
        )

    lower = nn.Sequential(
        nn.Linear(x.size(1), args.rank, bias=False), nn.Linear(args.rank, residual.size(1), bias=False)
    )
    nn.init.normal_(lower[0].weight, std=0.02)
    nn.init.zeros_(lower[1].weight)
    lower.cuda()
    upper = nn.Embedding(len(NOISE), 1, device="cuda")
    nn.init.zeros_(upper.weight)
    optimizer = torch.optim.SGD(lower.parameters(), lr=config["lower_lr"])
    if method in ("uniform", "pooled"):
        upper.requires_grad_(False)
        problem = None
    else:
        config.update(
            na_op=[method],
            loss_log_path=str(output / "loss.json"),
            lower_level_model=lower,
            upper_level_model=upper,
            lower_level_var=list(lower.parameters()),
            upper_level_var=list(upper.parameters()),
            lower_level_opt=optimizer,
            upper_level_opt=torch.optim.Adam(upper.parameters(), lr=config["upper_lr"]),
        )
        problem = boat_torch.Problem(config, LOSS_CONFIG).build_ll_solver().build_ul_solver()

    rng = torch.Generator(device="cuda").manual_seed(seed)
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(source), (args.batch_size,), device="cuda", generator=rng)
        midx = torch.randint(len(meta[0]), (args.batch_size,), device="cuda", generator=rng)
        ll = dict(batch(lower_data, idx), source=source[idx])
        if problem is not None:
            problem.run_iter(ll, batch(meta, midx), step)
        else:
            for _ in range(config["lower_iters"]):
                optimizer.zero_grad()
                ll_loss(ll, upper, lower, **LOSS_CONFIG["lower_level_loss"]["params"]).backward()
                optimizer.step()
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                val = batch(splits["val"], slice(None))
                nll = F.cross_entropy(logits(val, lower), val["target"])
                weights = upper.weight.flatten().softmax(0).tolist()
                print(
                    method,
                    step,
                    "val NLL",
                    round(nll.item(), 4),
                    "weights",
                    [round(w, 3) for w in weights],
                    flush=True,
                )
    return lower, weights


@torch.no_grad()
def evaluate(model, tokenizer, test, ids, batch_size):
    rows, labels = test
    nll = correct = choices = 0
    for idx, inputs, last in batches(tokenizer, rows, batch_size):
        hidden = model.gpt_neox(**inputs, use_cache=False).last_hidden_state
        scores = model.embed_out(hidden[last])
        target = ids[labels[idx]]
        nll += F.cross_entropy(scores, target, reduction="sum").item()
        correct += (scores.argmax(1) == target).sum().item()
        choices += (scores[:, ids].argmax(1) == labels[idx]).sum().item()
    return dict(nll=nll / len(rows), accuracy=correct / len(rows), choice_accuracy=choices / len(rows))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--na_op", choices=SOLVERS)
    mode.add_argument("--compare", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--model", type=Path, help="Local Pythia-1B checkpoint and tokenizer")
    parser.add_argument("--data-dir", type=Path, help="Directory with train.parquet and test.parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "examples/data/llm_finetuning")
    args = parser.parse_args()
    if min(args.steps, args.rank, args.encode_batch_size) < 1 or args.batch_size < 2:
        parser.error("Use positive steps, rank and encoding batch size, and batch size >= 2")
    if not torch.cuda.is_available():
        parser.error("Pythia-1B fine-tuning requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    default = BOAT_CONFIG["na_op"][0]
    methods = ["uniform", "pooled", *SOLVERS] if args.compare else [args.na_op or default]
    model, tokenizer, proj, ids = load_model(args.model)
    splits = prepare_data(model, tokenizer, proj, args)
    original = proj.weight.detach().clone()
    report = {
        "base": evaluate(model, tokenizer, splits["test"], ids, args.encode_batch_size),
        "steps": args.steps,
        "runs": [],
    }
    print("Base test", report["base"], flush=True)
    for seed in args.seeds:
        for method in methods:
            output = args.output_dir / str(seed) / method
            output.mkdir(parents=True, exist_ok=True)
            adapter, weights = train(method, seed, splits, model, ids, output, args)
            a, b = (p.detach() for p in adapter.parameters())
            save_file({"A": a, "B": b}, str(output / "adapter.safetensors"))
            # Test the merged model on raw prompts. Restore the base before the next run.
            proj.weight.addmm_(b, a)
            test = evaluate(model, tokenizer, splits["test"], ids, args.encode_batch_size)
            proj.weight.copy_(original)
            print(seed, method, "test", test, flush=True)
            report["runs"].append(dict(seed=seed, method=method, weights=weights, test=test))
            (args.output_dir / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
