# synthetic autorater pipeline , 3 scripts

this folder is the 3-step data gen pipeline for synthetic autorater rows. query/source rows come first, then contexts, then eval output after that. steps are meant to run in order

## files
- `01_generate_queries_and_sources.py`
- `02_generate_contexts.py`
- `03_evaluate_qwen_context_sufficiency.py`

## install
```bash
pip install google-genai requests beautifulsoup4 python-dotenv ollama
```

for stage 3 install the Ollama runtime separately too, then pull the default eval model
```bash
ollama pull qwen3.5:9b
```

## required env vars.
make a `.env` file in the project root (or `dataset_gen/`) :
```bash
GEMINI_API_KEY="..."
SERPER_API_KEY="..."   # used by script 1 for Google search
```

the scripts load `.env` automatically, existing shell env vars stay higher priority

## stage 1: generate Query/Multi-hop/False Premise + top-3 source texts.
```bash
python 01_generate_queries_and_sources.py \
  --input_csv "Autorater QA Dataset - Sheet1.csv" \
  --output_csv stage1_generated_queries_and_sources.csv \
  --batch_size 45 \
  --query_mode mixed \
  --seed_range 10-15 \
  --custom_prompt "<optional prompt for how to interpret the 5 examples>" \
  --gemini_model gemini-3.1-pro
```

`--query_mode` options:
- `multi-hop`
- `false-premise`
- `mixed`

seed examples selection:
- `--seed_range 10-15` uses rows 10..14 (1-based, end-exclusive)
- if `--seed_range` is omitted then `--seed_rows` (default 5) is used from the top of the csv .

## stage 2 generate contexts from retrieved article text
```bash
python 02_generate_contexts.py \
  --seed_csv "Autorater QA Dataset - Sheet1.csv" \
  --stage1_csv stage1_generated_queries_and_sources.csv \
  --output_csv synthetic_autorater_output.csv \
  --seed_range 10-15 \
  --custom_prompt "<optional prompt for context style>" \
  --gemini_model gemini-3.1-pro
```

## stage 3 : evaluate context sufficiency w Qwen via Ollama
```bash
python 03_evaluate_qwen_context_sufficiency.py \
  --input_csv synthetic_autorater_output.csv \
  --output_csv qwen_context_eval_details.csv \
  --metrics_json qwen_context_eval_metrics.json \
  --ollama_model qwen3.5:9b
```

## output
stage 2 final output csv columns match the dataset layout:
- `ID`
- `Query`
- `Multi-hop`
- `False Premise`
- `Short context(+)`
- `Short context(-)`
- `Long context(+)`
- `Long context(-)`
- `Source`
- `Source Methedology`

## notes
- script 2 sends each generated query separately to Gemini
- paywall filtering in script 1 is pretty minimal/trivial only
- if `gemini-3.1-pro` is unavailable in the account/SDK version, pass the model id available via `--gemini_model`
- script 3 defaults to `qwen3.5:9b` and needs a local Ollama server/runtime running
