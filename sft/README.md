# SFT pipeline for Qwen 3.5 9B

this folder turns the existing context-sufficiency dataset into regular supervised fine-tuning data, then trains a Qwen 3.5 9B LoRA w Unsloth.

## what it does

`prepare_sft_dataset.py`:
- Reads the stage-2 context CSV plus either:
  - one single wide CSV containing both long-context fields and LC reasoning fields, or
  - a separate wide Gemini reasoning CSV from `dataset_gen/gen_reasoning_csv.py`, or
  - the long-form eval-detail CSV if you already flattened reasoning elsewhere.
- Converts each source row into two independent SFT examples:
  - positive: `Long context(+)` + positive reasoning + `Yes`
  - negative: `Long context(-)` + negative reasoning + `No`
- ignores short-context fields entirely. this pipeline is long-context only
- wraps reasoning in native Qwen `<think>` tags
- optionally downsamples toward a balanced 50/50 or 60/40 split.
- writes `train.jsonl`, `val.jsonl`, `all.jsonl`, and `summary.json`

`train_qwen_sft.py`:
- loads `unsloth/Qwen3.5-9B` in bf16 without 4-bit quantization
- applies LoRA to all major attention and MLP linear layers.
- uses `trl.SFTTrainer` with chat templating, no packing, cosine LR, warmup ratio `0.1`, and eval-based early stopping

## install

```bash
pip install -r sft/requirements.txt
```

if your env already pins PyTorch or CUDA on its own install those first, then the python packages here.

## expected Inputs

default paths are wired to files already in this repo:

- Contexts: `dataset_gen/synthetic_mixed_60_allseeds.csv`
- Gemini reasoning: `dataset_gen/31Pro_remaining_reasoning.csv` or another wide reasoning CSV with:
  - `ID`
  - `LC (+) Reasoning`
  - `LC (+) Label`
  - `LC (-) Reasoning`
  - `LC (-) Label`
- Prompt template: `dataset_gen/Autorater QA Dataset - Long Reasoning Examples + Query.csv`

if you want to build from a long-form detail CSV instead, pass `--detail_csv`

if your dataset is a single CSV with this shape:
- `ID`
- `Query`
- `Synthetic`
- `Multi-hop`
- `False Premise`
- `Short context(+)`
- `Short context(-)`
- `Long context(+)`
- `Long context(-)`
- `Source`
- `LC (+) Reasoning`
- `LC (+) Label`
- `LC (-) Reasoning`
- `LC (-) Label`

then use `--input_csv` and the prep script reads both context + reasoning from that same file.

## prepare data

example using the stage-2 contexts plus wide reasoning csv:

```bash
python sft/prepare_sft_dataset.py \
  --contexts_csv dataset_gen/synthetic_mixed_60_allseeds.csv \
  --reasoning_csv dataset_gen/31Pro_remaining_reasoning.csv \
  --output_dir sft/data \
  --target_total 12000 \
  --positive_ratio 0.5 \
  --val_ratio 0.05
```

example using a single wide csv:

```bash
python sft/prepare_sft_dataset.py \
  --input_csv path/to/your_sft_source.csv \
  --output_dir sft/data \
  --target_total 12000 \
  --positive_ratio 0.5 \
  --val_ratio 0.05
```

example using a long-form detail csv:

```bash
python sft/prepare_sft_dataset.py \
  --contexts_csv dataset_gen/synthetic_mixed_60_allseeds.csv \
  --detail_csv dataset_gen/qwen_context_eval_details.csv \
  --output_dir sft/data
```

## train

```bash
python sft/train_qwen_sft.py \
  --train_file sft/data/train.jsonl \
  --val_file sft/data/val.jsonl \
  --output_dir sft/outputs/qwen3_5_9b_sft \
  --max_seq_length 4096 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8
```

## notes

- this pipeline intentionally uses `packing=False`
- the trainer defaults to `learning_rate=2e-5`, `lr_scheduler_type=cosine`, and `warmup_ratio=0.1`
- Early stopping is enabled on validation loss
- if your source data doesnt contain enough rows to reach 10k-15k examples, the prep script just keeps all valid rows and reports the final count in `summary.json`
