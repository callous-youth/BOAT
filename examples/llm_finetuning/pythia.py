"""Cache the frozen part of Pythia for single-token completion tuning."""

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "EleutherAI/pythia-1b"
REVISION = "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
LABELS = (" World", " Sports", " Business", " Technology")
SUFFIX = "\nTopic:"


def projection(model):
    return model.gpt_neox.layers[-1].mlp.dense_4h_to_h


def load_model(local_path=None):
    source = str(local_path or MODEL)
    options = {"local_files_only": True} if local_path else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(
        source, clean_up_tokenization_spaces=False, **options
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=torch.float16, use_safetensors=True, **options
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    # Keep the adapted projection, residual addition, norm and logits in FP32.
    projection(model).float().register_forward_pre_hook(lambda module, args: (args[0].float(),))
    model.gpt_neox.final_layer_norm.float()
    model.embed_out.float()
    return model, tokenizer


@torch.no_grad()
def merge_adapter(model, path):
    """Apply one saved rank-r update to a freshly loaded Pythia model."""
    weight = projection(model).weight
    factors = load_file(str(path), device=str(weight.device))
    weight.addmm_(factors["B"], factors["A"])


def label_ids(tokenizer):
    ids = tokenizer(list(LABELS), add_special_tokens=False).input_ids
    if any(len(row) != 1 for row in ids):
        raise ValueError("Each topic must encode as a single token")
    return torch.tensor([row[0] for row in ids], device="cuda")


def encode(tokenizer, texts, max_length):
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    if max_length <= len(suffix):
        raise ValueError("The context must have room for both the news and the topic prompt")
    tokens = tokenizer(
        texts, add_special_tokens=False, truncation=True, max_length=max_length - len(suffix)
    ).input_ids
    return [row + suffix for row in tokens]


def batches(tokenizer, rows, batch_size):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    for start in range(0, len(rows), batch_size):
        indices = order[start : start + batch_size]
        inputs = tokenizer.pad(
            {"input_ids": [rows[i] for i in indices]},
            padding=True,
            return_tensors="pt",
            verbose=False,
        ).to("cuda")
        last = (torch.arange(len(indices), device="cuda"), inputs.attention_mask.sum(1) - 1)
        yield indices, inputs, last


@torch.no_grad()
def extract(model, tokenizer, rows, batch_size):
    """Save only the last prompt position of the two tensors needed by the adapter."""
    proj = projection(model)
    x = torch.empty(len(rows), proj.in_features, device="cuda", dtype=torch.float16)
    residual = torch.empty(len(rows), proj.out_features, device="cuda")

    def capture_x(module, args):
        x[indices] = args[0][last].half()

    def capture_residual(module, args):
        residual[indices] = args[0][last]

    with proj.register_forward_pre_hook(
        capture_x
    ), model.gpt_neox.final_layer_norm.register_forward_pre_hook(capture_residual):
        for indices, inputs, last in batches(tokenizer, rows, batch_size):
            model.gpt_neox(**inputs, use_cache=False)
    return x, residual
