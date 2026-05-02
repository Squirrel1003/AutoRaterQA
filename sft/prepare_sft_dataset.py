#!/usr/bin/env python3
"""prep flattened SFT data for context-sufficiency cot distillation, more or less."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


DEFAULT_CONTEXTS_CSV = "dataset_gen/synthetic_mixed_60_allseeds.csv"
DEFAULT_PROMPT_CSV = "dataset_gen/Autorater QA Dataset - Long Reasoning Examples + Query.csv"
WIDE_REASONING_REQUIRED_COLUMNS = [
    "ID",
    "LC (+) Reasoning",
    "LC (+) Label",
    "LC (-) Reasoning",
    "LC (-) Label",
]
DETAIL_REQUIRED_COLUMNS = [
    "ID",
    "Evaluated Context Column",
    "Gold Label",
    "Reasoning",
]
LONG_CONTEXT_COLUMNS = {
    "Long context(+)": ("LC (+) Reasoning", "LC (+) Label", "Yes"),
    "Long context(-)": ("LC (-) Reasoning", "LC (-) Label", "No"),
}
DETAIL_CONTEXT_COLUMNS = {
    "Long context(+)": "Yes",
    "Long context(-)": "No",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="flatten context sufficiency stuff into SFT jsonl")
    parser.add_argument(
        "--input_csv",
        default="",
        help="single wide csv w/ both long-context fields + LC reasoning labels",
    )
    parser.add_argument("--contexts_csv", default=DEFAULT_CONTEXTS_CSV)
    parser.add_argument("--reasoning_csv", default="", help="wide reasoning csv, the one w LC (+/-) cols")
    parser.add_argument("--detail_csv", default="", help="long-form detail csv. one row per context")
    parser.add_argument("--prompt_csv", default=DEFAULT_PROMPT_CSV)
    parser.add_argument("--output_dir", default="sft/data")
    parser.add_argument("--target_total", type=int, default=12000)
    parser.add_argument(
        "--positive_ratio",
        type=float,
        default=0.5,
        help="target fraction of positive examples after balancing i guess",
    )
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def require_columns(rows: List[Dict[str, str]], columns: Iterable[str], path: str) -> None:
    if not rows:
        raise RuntimeError(f"{path} is empty.")
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        raise RuntimeError(f"{path} is missing required columns: {missing}")


def load_prompt_template(path: str) -> str:
    rows = load_csv_rows(path)
    require_columns(rows, ["Query Template"], path)
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly 1 row in {path}, found {len(rows)}")
    raw_template = str(rows[0]["Query Template"] or "")
    normalized = raw_template.replace("[RESULT] TRUE/FALSE", "[RESULT] YES/NO")
    normalized = re.sub(
        r"\s*<query>\s*\{query\}\s*</query>\s*",
        "\n\n",
        normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    normalized = re.sub(
        r"\s*<context>\s*\{context\}\s*</context>\s*",
        "\n\n",
        normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return normalized.strip()


def build_user_prompt(system_prompt: str, query: str, context: str) -> str:
    return (
        f"{system_prompt}\n\n"
        f"Context:\n{context.strip()}\n\n"
        f"Query:\n{query.strip()}"
    ).strip()


def normalize_label(value: str, fallback: str = "") -> str:
    lowered = (value or "").strip().lower()
    if lowered in {"yes", "y", "true", "[result] yes"}:
        return "Yes"
    if lowered in {"no", "n", "false", "[result] no"}:
        return "No"
    if fallback:
        return fallback
    raise ValueError(f"Unsupported label value: {value!r}")


def normalize_reasoning(text: str) -> str:
    value = (text or "").strip()
    value = re.sub(r"(?is)^<think>\s*", "", value)
    value = re.sub(r"(?is)\s*</think>\s*$", "", value)
    value = re.sub(r"(?im)^\s*\[result\]\s*(yes|no)\s*$", "", value)
    return value.strip()


def build_assistant_text(reasoning: str, label: str) -> str:
    cleaned_reasoning = normalize_reasoning(reasoning)
    cleaned_label = normalize_label(label)
    return f"<think>\n{cleaned_reasoning}\n</think>\n{cleaned_label}"


def load_context_rows(path: str) -> Dict[str, Dict[str, str]]:
    rows = load_csv_rows(path)
    require_columns(rows, ["ID", "Query", "Long context(+)", "Long context(-)"], path)
    indexed: Dict[str, Dict[str, str]] = {}
    for row in rows:
        indexed[str(row["ID"]).strip()] = row
    return indexed


def load_wide_reasoning_rows(path: str) -> Dict[str, Dict[str, str]]:
    rows = load_csv_rows(path)
    require_columns(rows, WIDE_REASONING_REQUIRED_COLUMNS, path)
    indexed: Dict[str, Dict[str, str]] = {}
    for row in rows:
        indexed[str(row["ID"]).strip()] = row
    return indexed


def build_records_from_wide(
    contexts_by_id: Dict[str, Dict[str, str]],
    reasoning_by_id: Dict[str, Dict[str, str]],
    system_prompt: str,
) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    for row_id, reasoning_row in reasoning_by_id.items():
        context_row = contexts_by_id.get(row_id)
        if context_row is None:
            continue
        for context_column, (reasoning_column, label_column, fallback_label) in LONG_CONTEXT_COLUMNS.items():
            context = str(context_row.get(context_column, "") or "").strip()
            reasoning = str(reasoning_row.get(reasoning_column, "") or "").strip()
            label = normalize_label(str(reasoning_row.get(label_column, "") or ""), fallback=fallback_label)
            if not context or not reasoning:
                continue
            records.append(
                {
                    "id": row_id,
                    "query": str(context_row.get("Query", "") or "").strip(),
                    "context_column": context_column,
                    "label": label,
                    "user": build_user_prompt(system_prompt, context_row.get("Query", ""), context),
                    "assistant": build_assistant_text(reasoning, label),
                    "context": context,
                    "reasoning": normalize_reasoning(reasoning),
                    "query_category": infer_query_category(context_row),
                }
            )
    return records


def build_records_from_detail(
    contexts_by_id: Dict[str, Dict[str, str]],
    detail_path: str,
    system_prompt: str,
) -> List[Dict[str, str]]:
    rows = load_csv_rows(detail_path)
    require_columns(rows, DETAIL_REQUIRED_COLUMNS, detail_path)
    records: List[Dict[str, str]] = []
    for row in rows:
        row_id = str(row.get("ID", "") or "").strip()
        context_column = str(row.get("Evaluated Context Column", "") or "").strip()
        if context_column not in DETAIL_CONTEXT_COLUMNS:
            continue
        context_row = contexts_by_id.get(row_id)
        if context_row is None:
            continue
        context = str(context_row.get(context_column, "") or "").strip()
        reasoning = str(row.get("Reasoning", "") or "").strip()
        label = normalize_label(str(row.get("Gold Label", "") or ""), fallback=DETAIL_CONTEXT_COLUMNS[context_column])
        if not context or not reasoning:
            continue
        records.append(
            {
                "id": row_id,
                "query": str(context_row.get("Query", "") or "").strip(),
                "context_column": context_column,
                "label": label,
                "user": build_user_prompt(system_prompt, context_row.get("Query", ""), context),
                "assistant": build_assistant_text(reasoning, label),
                "context": context,
                "reasoning": normalize_reasoning(reasoning),
                "query_category": infer_query_category(context_row),
            }
        )
    return records


def infer_query_category(row: Dict[str, str]) -> str:
    multi_hop = str(row.get("Multi-hop", "") or "").strip().lower()
    false_premise = str(row.get("False Premise", "") or "").strip().lower()
    if multi_hop == "yes" and false_premise == "no":
        return "multi-hop"
    if multi_hop == "no" and false_premise == "yes":
        return "false-premise"
    if multi_hop == "no" and false_premise == "no":
        return "regular"
    return "other"


def balance_records(
    records: List[Dict[str, str]],
    target_total: int,
    positive_ratio: float,
    seed: int,
) -> List[Dict[str, str]]:
    if not records:
        return []
    rng = random.Random(seed)
    positive = [record for record in records if record["label"] == "Yes"]
    negative = [record for record in records if record["label"] == "No"]
    rng.shuffle(positive)
    rng.shuffle(negative)

    if target_total <= 0 or target_total >= len(records):
        sampled = positive + negative
        rng.shuffle(sampled)
        return sampled

    requested_positive = int(round(target_total * positive_ratio))
    requested_negative = target_total - requested_positive
    take_positive = min(len(positive), requested_positive)
    take_negative = min(len(negative), requested_negative)

    remaining = target_total - (take_positive + take_negative)
    if remaining > 0:
        extra_positive = min(len(positive) - take_positive, remaining)
        take_positive += extra_positive
        remaining -= extra_positive
    if remaining > 0:
        extra_negative = min(len(negative) - take_negative, remaining)
        take_negative += extra_negative

    sampled = positive[:take_positive] + negative[:take_negative]
    rng.shuffle(sampled)
    return sampled


def split_train_val(records: List[Dict[str, str]], val_ratio: float, seed: int) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rng = random.Random(seed)
    grouped = {"Yes": [], "No": []}
    for record in records:
        grouped.setdefault(record["label"], []).append(record)

    train_records: List[Dict[str, str]] = []
    val_records: List[Dict[str, str]] = []
    for group_records in grouped.values():
        rng.shuffle(group_records)
        val_count = int(round(len(group_records) * val_ratio))
        if len(group_records) > 1 and val_count == 0 and val_ratio > 0:
            val_count = 1
        if val_count >= len(group_records) and len(group_records) > 1:
            val_count = len(group_records) - 1
        val_records.extend(group_records[:val_count])
        train_records.extend(group_records[val_count:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


def write_jsonl(path: Path, records: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            payload = {
                "id": record["id"],
                "query": record["query"],
                "context_column": record["context_column"],
                "label": record["label"],
                "query_category": record["query_category"],
                "User": record["user"],
                "Assistant": record["assistant"],
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def summarize(records: List[Dict[str, str]], train_records: List[Dict[str, str]], val_records: List[Dict[str, str]]) -> Dict[str, object]:
    label_counts = Counter(record["label"] for record in records)
    category_counts = Counter(record["query_category"] for record in records)
    return {
        "total_records": len(records),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "label_counts": dict(sorted(label_counts.items())),
        "query_category_counts": dict(sorted(category_counts.items())),
    }


def main() -> None:
    args = parse_args()
    if args.input_csv and (args.contexts_csv != DEFAULT_CONTEXTS_CSV or args.reasoning_csv):
        raise RuntimeError("--input_csv cannot be combined with --contexts_csv or --reasoning_csv.")
    if args.input_csv and args.detail_csv:
        raise RuntimeError("--input_csv cannot be combined with --detail_csv.")

    if args.input_csv:
        args.contexts_csv = args.input_csv
        args.reasoning_csv = args.input_csv

    if not args.reasoning_csv and not args.detail_csv:
        raise RuntimeError("Pass either --reasoning_csv or --detail_csv.")
    if args.reasoning_csv and args.detail_csv:
        raise RuntimeError("Pass only one of --reasoning_csv or --detail_csv.")
    if not 0 < args.positive_ratio < 1:
        raise RuntimeError("--positive_ratio must be between 0 and 1.")
    if not 0 <= args.val_ratio < 1:
        raise RuntimeError("--val_ratio must be between 0 and 1.")

    system_prompt = load_prompt_template(args.prompt_csv)
    contexts_by_id = load_context_rows(args.contexts_csv)

    if args.reasoning_csv:
        reasoning_by_id = load_wide_reasoning_rows(args.reasoning_csv)
        records = build_records_from_wide(contexts_by_id, reasoning_by_id, system_prompt)
    else:
        records = build_records_from_detail(contexts_by_id, args.detail_csv, system_prompt)

    if not records:
        raise RuntimeError("No valid long-context SFT records were built from the provided inputs.")

    balanced_records = balance_records(
        records=records,
        target_total=args.target_total,
        positive_ratio=args.positive_ratio,
        seed=args.seed,
    )
    train_records, val_records = split_train_val(
        records=balanced_records,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "all.jsonl", balanced_records)
    write_jsonl(output_dir / "train.jsonl", train_records)
    write_jsonl(output_dir / "val.jsonl", val_records)
    (output_dir / "summary.json").write_text(
        json.dumps(summarize(balanced_records, train_records, val_records), indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summarize(balanced_records, train_records, val_records), indent=2))


if __name__ == "__main__":
    main()
