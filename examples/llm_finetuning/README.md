# Bilevel LoRA fine-tuning with Pythia-1B

Can a small clean set teach a language model which annotators to trust?
This example tunes [Pythia-1B](https://huggingface.co/EleutherAI/pythia-1b/tree/f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2)
to complete a news item ending in `\nTopic:` with one token. The four targets
are ` World`, ` Sports`, ` Business` and ` Technology` (including the leading
space). The loss and greedy prediction use all 50,304 vocabulary entries.

## Results on one RTX 4090

On all 7,600 official test articles, NGD + CG reduced mean negative
log-likelihood (NLL) by **52.9%** relative to ordinary LoRA trained on the
same noisy and clean data. Its mean greedy accuracy rose by 1.57 percentage
points. The table shows means and sample standard deviations over seeds
42, 43 and 44. [Per-seed test scores](results/test.csv) include both accuracy
measures.

| Method | Test NLL ↓ | Greedy accuracy ↑ | Four-choice accuracy ↑ | Training seconds |
| --- | ---: | ---: | ---: | ---: |
| Frozen Pythia-1B | 5.795 | 0.07% | 63.75% | — |
| Uniform LoRA | 0.660 ± 0.004 | 87.91 ± 0.24% | 87.91% | 6.0 |
| Pooled LoRA | 0.624 ± 0.011 | 88.69 ± 0.25% | 88.69% | 5.1 |
| NGD + RAD | 0.357 ± 0.015 | 90.08 ± 0.22% | 90.08% | 28.0 |
| NGD + NS | 0.338 ± 0.012 | 90.15 ± 0.24% | 90.15% | 43.3 |
| NGD + CG | 0.294 ± 0.008 | 90.25 ± 0.17% | 90.25% | 45.0 |

The base model rarely generates one of the four label words. Four-choice
accuracy restricts the argmax to those words so the comparison also measures
topic recognition. These results cover single-token topic generation with
simulated annotation noise. Training times include validation and logging
and exclude feature extraction and testing. Peak PyTorch allocation was
3.47 GiB with TF32 matrix multiplication enabled.

![Mean validation loss and final source weights across three seeds](results/validation.png)

## Run

Use a CUDA environment with BOAT installed from this checkout. Run from the
repository root. The reference run used Python 3.11, PyTorch 2.7.1+cu128,
NumPy 1.26.4, higher 0.2.1 and Transformers 4.45.1 on one RTX 4090.

```bash
python -m pip install -r examples/llm_finetuning/requirements.txt
python -m examples.llm_finetuning.llm_finetuning --na_op RAD
```

Choose `RAD`, `NS` or `CG` for a single solver. The following command reproduces
the comparison, including both ordinary fine-tuning controls.

```bash
python -m examples.llm_finetuning.llm_finetuning --compare --seeds 42 43 44
```

The first run downloads pinned snapshots from Hugging Face. For offline use,
add `--model PATH` pointing to a Pythia-1B safetensors checkpoint and tokenizer,
and `--data-dir PATH` containing the two [AG News Parquet files](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4/data)
renamed to `train.parquet` and `test.parquet`. Lower `--encode-batch-size` if
memory is tight. To check the solvers on CPU with tiny synthetic tensors,
run `python -m unittest examples.llm_finetuning.test_llm_finetuning`.

## What BOAT optimizes

We sample three disjoint, balanced subsets of the official training split
with split seed 42. Exact duplicate articles are excluded from training and
the script checks for overlap after truncation to 128 tokens.

| Split | Examples | Use |
| --- | ---: | --- |
| Lower | 16,384 | Train the adapter on simulated noisy annotations |
| Upper | 1,024 | Learn source weights on clean labels |
| Validation | 1,024 | Monitor every 100 outer iterations |
| Official test | 7,600 | Score the base model and each final adapter |

Each lower example gets one of four simulated annotators uniformly at random.
Their probabilities of replacing the topic with a uniformly sampled wrong
topic are 0%, 20%, 50% and 80%. Only source IDs and observed labels enter the
lower loss. The model never receives the flip probabilities or flags.

* **Lower level.** Two SGD steps (learning rate 0.02) on the same batch of
  128 examples update a rank-16 LoRA adapter on the final transformer block's
  MLP output projection (`dense_4h_to_h`). Its 163,840 trainable parameters
  give the update `B @ A`. The loss is next-token NLL weighted by the softmax
  of source logits across examples in the batch, plus an L2 penalty.
* **Upper level.** Adam (learning rate 0.04) updates four initially equal
  source logits to minimize clean next-token NLL through the lower updates.
  BOAT pairs NGD with reverse-mode differentiation (RAD), a Neumann series
  (NS), or conjugate gradients (CG). Both implicit solvers use the `CG`
  settings in [boat_config_llm.json](configs/boat_config_llm.json).
  [loss_config_llm.json](configs/loss_config_llm.json) selects the
  [two losses](configs/loss_func_llm.py).
* **Controls.** Uniform uses the same noisy batches with fixed equal weights.
  Pooled samples uniformly from the union of the lower and clean upper sets.
  All methods start from the same adapter per seed and take 3,200 SGD steps
  in 1,600 outer iterations. Seeds vary initialization, corruption and batch
  draws. The last iterate is always evaluated.

The frozen FP16 backbone runs once per training prompt. At the last prompt
position we cache the input to the adapted projection and the residual before
the final layer norm. Each step adds the LoRA output to that residual and runs
the frozen norm and LM head in FP32. For testing, the script reloads the saved
factors, merges them into the model and runs all transformer blocks on raw
test prompts. No activations are shared between training and testing.

## Outputs

The default output directory is `examples/data/llm_finetuning`. Use
`--output-dir` for separate experiments. `results.json` records the base and
per-run test metrics. Each `<seed>/<method>/` directory contains the adapter,
validation history and greedy token IDs in official test order. BOAT also
writes `loss.json` with both minibatch losses. Validation weights are the
softmax over the four source logits, in increasing order of noise rate.
`--compare` also writes `test.csv` and `validation.png` in the output directory.

To try a saved adapter on a new headline, run the following from the repo root.

```python
import torch
from examples.llm_finetuning import pythia

model, tokenizer = pythia.load_model()
pythia.merge_adapter(model, "examples/data/llm_finetuning/42/RAD/adapter.safetensors")
text = "The team won the championship after scoring twice in the final minute."
prompt = torch.tensor(pythia.encode(tokenizer, [text], 128), device="cuda")
with torch.no_grad():
    token = model(prompt, use_cache=False).logits[0, -1].argmax().item()
print(tokenizer.decode([token]))
```
