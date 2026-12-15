# LLM Fine-Tuning

Fine-tune Pythia-1B to predict the topic of an AG News article while learning
which label sources to trust. Given a news article followed by `\nTopic:`,
the model generates a single topic token, such as ` Sports`.

## Step 1: Install Dependencies

Use a CUDA GPU and a CUDA-enabled PyTorch installation. From the BOAT
repository root, install the extra packages.

```bash
python -m pip install transformers==4.45.1 pyarrow==17.0.0 safetensors huggingface-hub
```

## Step 2: Set Up the Model and Data

The first run downloads [Pythia-1B](https://huggingface.co/EleutherAI/pythia-1b)
and [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) automatically.
For offline use, pass `--model PATH` for the checkpoint and tokenizer, and
`--data-dir PATH` for the directory containing `train.parquet` and `test.parquet`.

## Step 3: Configure BOAT

The example simulates annotators with different error rates. BOAT learns how
much weight to give each source without knowing those rates.

- **Lower level.** NGD updates a LoRA adapter in the final transformer block
  using the source-weighted loss on noisy labels.
- **Upper level.** Adam adjusts the source weights using a separate set of
  clean labels. Choose RAD, NS or CG to compute the hypergradient.

In `examples/llm_finetuning/configs/`, edit `boat_config_llm.json` for solver
settings and learning rates. `loss_config_llm.json` selects the objectives
defined in `loss_func_llm.py`.

## Step 4: Run and Compare Solvers

Run a single solver with `--na_op`. The default is `RAD`.

```bash
python examples/llm_finetuning/llm_finetuning.py --na_op CG
```

Use `--compare` to run all three solvers and two equal-weight LoRA baselines.
The `uniform` baseline uses only noisy labels. The `pooled` baseline also
includes the clean upper-level examples.

```bash
python examples/llm_finetuning/llm_finetuning.py --compare --seeds 42 43 44
```

By default, `examples/data/llm_finetuning/results.json` contains the test scores
and learned source weights. Each `<seed>/<method>/` directory contains
`adapter.safetensors`. BOAT runs also write both training losses to `loss.json`.
