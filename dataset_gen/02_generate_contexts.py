#!/usr/bin/env python3
"""stage 2 thing

Takes stage1 rows, asks Gemini for the short/long contexts, then dumps the csv
we actually want at the end.

env vars:
- GOOGLE_CLOUD_PROJECT: required
- GOOGLE_CLOUD_LOCATION: required
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from google import genai
from google.genai.types import HttpOptions


DEFAULT_MODEL = "gemini-3.1-pro-preview"
SOURCE_METHODOLOGY = (
    "1. Perform a google search with the Query. Select top three results and label Text 1, Text 2, and Text 3 respectively.\n\n"
    "2. Extract single sentance of necessary context from Text 1 to answer query for Short context(+) and single insuffcient sentance to answer query for Short context(-).\n\n"
    "3. Extract one ~200 word chunk of text from Text 1, Text 2 and Text 3. One of these must contain suffcient context. Use these chunks for Long context(+).\n\n"
    "4. Extract one ~200 word chunk of text from Text 1, Text 2 and Text 3. None of these should contain suffcient context. Use these chunks for Long context(-)."
)


def load_dotenv() -> None:
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    dotenv_path = next((p for p in candidates if p.exists() and p.is_file()), None)
    if dotenv_path is None:
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate contexts for stage1 rows.")
    parser.add_argument("--seed_csv", default="initial_dataset.csv")
    parser.add_argument("--stage1_csv", default="Running_01output.csv")
    parser.add_argument("--output_csv", default="Final_02output.csv")
    parser.add_argument("--gemini_model", default=DEFAULT_MODEL)
    parser.add_argument("--seed_rows", type=int, default=5)
    parser.add_argument(
        "--seed_range",
        default="",
        help="Optional 1-based half-open range like 10-15 (includes rows 10..14). Overrides --seed_rows.",
    )
    parser.add_argument(
        "--custom_prompt",
        default="",
        help="Optional instruction appended to context-generation prompt.",
    )
    parser.add_argument("--max_retries", type=int, default=8)
    parser.add_argument("--retry_delay_seconds", type=int, default=20)
    return parser.parse_args()


def extract_json(text: str):
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    return json.loads(text)


def load_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_seed_range(seed_range: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", seed_range or "")
    if not m:
        raise ValueError(f"Invalid --seed_range '{seed_range}'. Expected format start-end, e.g. 10-15.")
    start = int(m.group(1))
    end = int(m.group(2))
    if start < 1 or end <= start:
        raise ValueError(f"Invalid --seed_range '{seed_range}'. Require start>=1 and end>start.")
    return start, end


def select_seed_examples(rows: List[Dict[str, str]], seed_rows: int, seed_range: str) -> List[Dict[str, str]]:
    if seed_range:
        start, end = parse_seed_range(seed_range)
        start_idx = start - 1
        end_idx = end - 1
        if start_idx >= len(rows):
            raise RuntimeError(f"--seed_range start ({start}) exceeds row count ({len(rows)}).")
        sliced = rows[start_idx:min(end_idx, len(rows))]
        if not sliced:
            raise RuntimeError(f"--seed_range '{seed_range}' produced 0 rows.")
        return sliced
    return rows[:seed_rows]


def build_prompt(
    seed_examples: List[Dict[str, str]],
    row: Dict[str, str],
    custom_prompt: str,
) -> str:
    # keep prompt explicit or Gemini drifts around
    demo = []
    for i, r in enumerate(seed_examples, start=1):
        demo.append(
            {
                "example_id": i,
                "Query": r.get("Query", ""),
                "Short context(+)": r.get("Short context(+)", ""),
                "Short context(-)": r.get("Short context(-)", ""),
                "Long context(+)": r.get("Long context(+)", ""),
                "Long context(-)": r.get("Long context(-)", ""),
            }
        )

    current = {
        "Query": row.get("Query", ""),
        "Multi-hop": row.get("Multi-hop", ""),
        "False Premise": row.get("False Premise", ""),
        "Text 1 URL": row.get("Text 1 URL", ""),
        "Text 1": row.get("Text 1", ""),
        "Text 2 URL": row.get("Text 2 URL", ""),
        "Text 2": row.get("Text 2", ""),
        "Text 3 URL": row.get("Text 3 URL", ""),
        "Text 3": row.get("Text 3", ""),
    }

    prompt = f"""
You are creating one Autorater QA row and must match style/patterns from examples.

Examples:
{json.dumps(demo, indent=2, ensure_ascii=False)}

Methodology to follow:
{SOURCE_METHODOLOGY}

Input row with source texts:
{json.dumps(current, indent=2, ensure_ascii=False)}

Requirements:
- Generate exactly one JSON object.
- Keys: "Short context(+)", "Short context(-)", "Long context(+)", "Long context(-)".
- "Short context(+)": one or two sentences, synthetically generated by yourself,that are undeniably sufficient to answer the Query.
- "Short context(-)": one or two sentences, synthetically generated by yourself,that are insufficient to answer the Query.
- "Long context(+)": include chunks from Text 1, Text 2, Text 3; at least one chunk should contain sufficient context or context should be sufficient when chunks are combined.
- "Long context(-)": include one chunk from Text 1, Text 2, Text 3; each chunk must be insufficient independently and also insufficient when combined.
- Keep formatting simmilar to examples (Text 1:, Text 2:, Text 3: blocks).
- Use only provided source text and do not invent facts.

User custom guidance (if any):
{custom_prompt or "<none>"}

Return JSON only
""".strip()
    return prompt


def is_transient_model_error(exc: Exception) -> bool:
    text = str(exc).upper()
    return any(tok in text for tok in ("503", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "INTERNAL", "499", "CANCELLED"))


def generate_context_with_retries(
    client: genai.Client,
    model: str,
    prompt: str,
    max_retries: int,
    retry_delay_seconds: int,
) -> Dict[str, str]:
    attempt = 0
    while True:
        try:
            return generate_context_for_row(client, model, prompt)
        except Exception as exc:
            attempt += 1
            if attempt > max_retries or not is_transient_model_error(exc):
                raise
            sleep_seconds = retry_delay_seconds * attempt
            print(
                f"Transient model error on attempt {attempt}/{max_retries}: {exc}. "
                f"Retrying in {sleep_seconds}s...",
                flush=True,
            )
            time.sleep(sleep_seconds)


def generate_context_for_row(client: genai.Client, model: str, prompt: str) -> Dict[str, str]:
    resp = client.models.generate_content(model=model, contents=prompt)
    data = extract_json(resp.text or "")
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from Gemini")

    out = {
        "Short context(+)": str(data.get("Short context(+)", "")).strip(),
        "Short context(-)": str(data.get("Short context(-)", "")).strip(),
        "Long context(+)": str(data.get("Long context(+)", "")).strip(),
        "Long context(-)": str(data.get("Long context(-)", "")).strip(),
    }
    return out


def build_source_field(row: Dict[str, str]) -> str:
    t1 = row.get("Text 1 URL", "")
    t2 = row.get("Text 2 URL", "")
    t3 = row.get("Text 3 URL", "")
    return f"Text 1: {t1}\nText 2: {t2}\nText 3: {t3}".strip()


def next_start_id(seed_csv: str) -> int:
    rows = load_rows(seed_csv)
    max_id = 0
    for r in rows:
        try:
            max_id = max(max_id, int(str(r.get("ID", "0")).strip()))
        except ValueError:
            continue
    return max_id + 1


def output_fieldnames() -> List[str]:
    return [
        "ID",
        "Query",
        "Multi-hop",
        "False Premise",
        "Short context(+)",
        "Short context(-)",
        "Long context(+)",
        "Long context(-)",
        "Source",
        "Source Methedology",
    ]


def init_output(path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=output_fieldnames()).writeheader()


def append_output_row(path: str, row: Dict[str, str]) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=output_fieldnames()).writerow(row)


def main() -> None:
    args = parse_args()
    load_dotenv()
    gcp_project = os.getenv("GOOGLE_CLOUD_PROJECT")
    gcp_location = os.getenv("GOOGLE_CLOUD_LOCATION")
    if not gcp_project or not gcp_location:
        raise RuntimeError("Missing GOOGLE_CLOUD_PROJECT or GOOGLE_CLOUD_LOCATION")

    # seed examples are only for style anchoring
    seed_source_rows = load_rows(args.seed_csv)
    seed_examples = select_seed_examples(seed_source_rows, args.seed_rows, args.seed_range)
    if not args.seed_range and len(seed_examples) < args.seed_rows:
        raise RuntimeError(f"Need at least {args.seed_rows} seed rows in {args.seed_csv}")

    stage1_rows = load_rows(args.stage1_csv)
    client = genai.Client(
        vertexai=True,
        project=gcp_project,
        location=gcp_location,
        http_options=HttpOptions(api_version="v1"),
    )

    init_output(args.output_csv)
    written = 0
    next_id = next_start_id(args.seed_csv)

    total = len(stage1_rows)
    for pair_start in range(0, total, 10):
        pair = stage1_rows[pair_start : pair_start + 10]
        prompts = [build_prompt(seed_examples, row, args.custom_prompt) for row in pair]
        print(
            f"Processing rows {pair_start + 1}-{pair_start + len(pair)}/{total} "
            f"({len(pair)} in parallel)",
            flush=True,
        )

        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = [
                pool.submit(
                    generate_context_with_retries,
                    client,
                    args.gemini_model,
                    p,
                    args.max_retries,
                    args.retry_delay_seconds,
                )
                for p in prompts
            ]
            results = [f.result() for f in futures]

        for i, (row, generated) in enumerate(zip(pair, results)):
            idx = pair_start + i
            out_row = {
                "ID": str(next_id + idx),
                "Query": row.get("Query", "").strip(),
                "Multi-hop": row.get("Multi-hop", "").strip() or "No",
                "False Premise": row.get("False Premise", "").strip() or "No",
                "Short context(+)": generated["Short context(+)"],
                "Short context(-)": generated["Short context(-)"],
                "Long context(+)": generated["Long context(+)"],
                "Long context(-)": generated["Long context(-)"],
                "Source": build_source_field(row),
                "Source Methedology": "",
            }
            append_output_row(args.output_csv, out_row)
            written += 1

    print(f"Wrote {written} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
