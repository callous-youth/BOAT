"""Run the same lower updates with learned or uniform source weights."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import boat_torch
from .configs.loss_func_llm import ll_loss, logits

CONFIGS = Path(__file__).parent / "configs"
NOISE = (0.0, 0.2, 0.5, 0.8)


def noisy_labels(labels, seed):
    """Assign simulated annotators independently of topic, then flip to a wrong class."""
    rng = torch.Generator().manual_seed(seed)
    labels = labels.cpu()
    source = torch.randint(len(NOISE), labels.shape, generator=rng)
    flip = torch.rand(labels.shape, generator=rng) < torch.tensor(NOISE)[source]
    offset = torch.randint(1, 4, labels.shape, generator=rng)
    return (labels + flip * offset) % 4, source


def make_adapter(in_dim, out_dim, rank):
    adapter = nn.Sequential(
        nn.Linear(in_dim, rank, bias=False), nn.Linear(rank, out_dim, bias=False)
    )
    nn.init.normal_(adapter[0].weight, std=0.02)
    nn.init.zeros_(adapter[1].weight)
    return adapter


def batch(split, indices, frozen):
    x, residual, target, *source = split
    result = dict(frozen, x=x[indices].float(), residual=residual[indices], target=target[indices])
    if source:
        result["source"] = source[0][indices]
    return result


def metrics(scores, target, ids):
    return {
        "nll": F.cross_entropy(scores, target).item(),
        "accuracy": (scores.argmax(1) == target).float().mean().item(),
        "choice_accuracy": (ids[scores[:, ids].argmax(1)] == target).float().mean().item(),
    }


@torch.no_grad()
def evaluate(split, frozen, adapter, ids):
    scores = torch.cat(
        [
            logits(batch(split, slice(i, i + 256), frozen), adapter)
            for i in range(0, len(split[0]), 256)
        ]
    )
    return metrics(scores, split[2], ids)


def train(method, splits, frozen, ids, output, steps, seed, rank=16, batch_size=128):
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((CONFIGS / "boat_config_llm.json").read_text())
    losses = json.loads((CONFIGS / "loss_config_llm.json").read_text())
    device = ids.device
    torch.manual_seed(seed)
    x, residual, labels = splits["train"]
    noisy, source = noisy_labels(labels, seed)
    train_split = (x, residual, ids[noisy.to(device)], source.to(device))
    meta = (*splits["meta"][:2], ids[splits["meta"][2]])
    validation = (*splits["val"][:2], ids[splits["val"][2]])
    if method == "pooled":
        # Same supervision budget as BOAT, all annotations treated equally.
        extra = (*meta, torch.zeros_like(meta[2]))
        train_split = tuple(torch.cat([a, b]) for a, b in zip(train_split, extra))
    lower = make_adapter(x.size(1), residual.size(1), rank).to(device)
    upper = nn.Embedding(len(NOISE), 1, device=device)
    nn.init.zeros_(upper.weight)
    lower_opt = torch.optim.SGD(lower.parameters(), lr=config["lower_lr"])
    if method in ("uniform", "pooled"):
        upper.requires_grad_(False)
        problem = None
    else:
        config.update(
            na_op=[method],
            device=str(device),
            loss_log_path=str(output / "loss.json"),
            lower_level_model=lower,
            upper_level_model=upper,
            lower_level_var=list(lower.parameters()),
            upper_level_var=list(upper.parameters()),
            lower_level_opt=lower_opt,
            upper_level_opt=torch.optim.Adam(upper.parameters(), lr=config["upper_lr"]),
        )
        problem = boat_torch.Problem(config, losses).build_ll_solver().build_ul_solver()

    history = []
    rng = torch.Generator(device=device).manual_seed(seed)
    for step in range(1, steps + 1):
        idx = torch.randint(len(train_split[0]), (batch_size,), device=device, generator=rng)
        meta_idx = torch.randint(len(meta[0]), (batch_size,), device=device, generator=rng)
        ll = batch(train_split, idx, frozen)
        if problem is None:
            for _ in range(config["lower_iters"]):
                lower_opt.zero_grad()
                ll_loss(ll, upper, lower, **losses["lower_level_loss"]["params"]).backward()
                lower_opt.step()
        else:
            problem.run_iter(ll, batch(meta, meta_idx, frozen), step)

        if step % 100 == 0 or step == steps:
            val = evaluate(validation, frozen, lower, ids)
            weights = upper.weight.detach().flatten().softmax(0).tolist()
            if not math.isfinite(val["nll"]) or not all(map(math.isfinite, weights)):
                raise FloatingPointError(f"{method} diverged at step {step}")
            history.append(dict(step=step, weights=weights, **val))
            print(
                method,
                step,
                "validation",
                round(val["nll"], 4),
                round(val["accuracy"], 4),
                "weights",
                [round(w, 3) for w in weights],
                flush=True,
            )
    return lower, history
