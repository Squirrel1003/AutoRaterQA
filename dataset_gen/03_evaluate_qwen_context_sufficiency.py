#!/usr/bin/env python3
"""runs eval w/ ollama model after stage 2 of pipeline

workflow: 
reads stage-2 csv and runs eval on each of the four context fields independently,

output:
csv containing eval results 
json metrics

"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from ollama import ChatResponse, chat


DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"
EXAMPLES_CSV = Path("dataset_gen/Autorater QA Dataset - Reasoning Examples + Query.csv")
CONTEXT_SPECS = [
    ("Short context(+)", "short_positive", "Yes"),
    ("Short context(-)", "short_negative", "No"),
    ("Long context(+)", "long_positive", "Yes"),
    ("Long context(-)", "long_negative", "No"),
]
EVAL_EXAMPLE_ORDER = [
    "False-premise +",
    "False-premise -",
    "Multi-hop +  ",
    "Multi-hop -",
    "Regular + ",
    "Regular -",
]
NUM_RANDOM_EXAMPLES = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate stage-2 context sufficiency with Qwen via Ollama.")
    parser.add_argument("--input_csv", default="dataset_gen/synthetic_mixed_60_allseeds.csv")
    parser.add_argument("--output_csv", default="dataset_gen/qwen_context_eval_details.csv")
    parser.add_argument("--metrics_json", default="dataset_gen/qwen_context_eval_metrics.json")
    parser.add_argument(
        "--examples_csv",
        default=str(EXAMPLES_CSV),
        help="CSV containing the prompt template and example reasoning blocks.",
    )
    parser.add_argument("--ollama_model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--request_timeout", type=int, default=180)
    parser.add_argument("--max_retries", type=int, default=6)
    parser.add_argument("--retry_delay_seconds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing detailed output CSV if present.",
    )
    return parser.parse_args()


def load_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_existing_rows(path: str) -> List[Dict[str, str]]:
    if not Path(path).exists():
        return []
    return load_rows(path)


def load_prompt_assets(path: Path) -> tuple[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly 1 prompt row in {path}, found {len(rows)}")

    row = rows[0]
    template = row["Query Template"].replace("[RESULT] TRUE/FALSE", "[RESULT] YES/NO")
    examples = {}
    for key, value in row.items():
        if key == "Query Template":
            continue
        examples[key] = (
            str(value or "")
            .replace("[RESULT] TRUE", "[RESULT] YES")
            .replace("[RESULT] FALSE", "[RESULT] NO")
        )
    return template, examples


def detail_fieldnames() -> List[str]:
    return [
        "ID",
        "Query",
        "Multi-hop",
        "False Premise",
        "Query Category",
        "Evaluated Context Column",
        "Evaluated Context Type",
        "Context",
        "Gold Label",
        "Predicted Label",
        "Correct",
        "Input Tokens",
        "Output Tokens",
        "Final Output",
        "Reasoning",
    ]


def select_example_names(query: str, context: str, seed: int) -> List[str]:
    sample_size = min(NUM_RANDOM_EXAMPLES, len(EVAL_EXAMPLE_ORDER))
    digest = hashlib.sha256(f"{seed}\n{query}\n{context}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    return sorted(rng.sample(EVAL_EXAMPLE_ORDER, sample_size), key=EVAL_EXAMPLE_ORDER.index)


def build_prompt(query: str, context: str, prompt_template: str, prompt_examples: dict[str, str], seed: int) -> str:
    example_names = select_example_names(query, context, seed)
    examples_block = "\n\n".join(prompt_examples[name] for name in example_names)
    prompt = prompt_template.replace("{query}", query).replace("{context}", context)
    return f"{prompt}{examples_block}"


def parse_response(text: str, fallback_reasoning: str = "") -> tuple[str, str, str]:
    normalized = (text or "").strip()
    reasoning = (fallback_reasoning or "").strip()
    result_match = re.search(r"(?i)\[RESULT\]\s*(YES|NO)", normalized)
    if result_match:
        answer = "Yes" if result_match.group(1).upper() == "YES" else "No"
        return reasoning, answer, normalized

    for marker in ["Answer:", "Final Answer:", "Label:"]:
        idx = normalized.lower().rfind(marker.lower())
        if idx != -1:
            suffix = normalized[idx + len(marker):].strip()
            first_token = suffix.split()[0] if suffix else ""
            answer = normalize_yes_no(first_token)
            if answer in {"Yes", "No"}:
                return reasoning or normalized[:idx].replace("Reasoning:", "").strip(), answer, normalized

    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    candidates = []
    if lines:
        candidates.append(lines[-1])
    candidates.append(normalized)
    for candidate in candidates:
        lowered = candidate.lower()
        if "yes" in lowered and "no" not in lowered:
            return reasoning or normalized, "Yes", normalized
        if "no" in lowered and "yes" not in lowered:
            return reasoning or normalized, "No", normalized

    return reasoning or normalized, "Unknown", normalized


def normalize_yes_no(value: str) -> str:
    token = (value or "").strip().lower().rstrip(".,:;!?)\"]'")
    if token in {"yes", "y", "true"}:
        return "Yes"
    if token in {"no", "n", "false"}:
        return "No"
    return "Unknown"


def call_ollama(prompt: str, model: str) -> tuple[str, str, int, int]:
    # request_timeout is handled by the outer flow, ollama call stays simple here
    response: ChatResponse = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0.1,
        },
    )
    content = response.message.content or ""
    thinking = getattr(response.message, "thinking", "") or ""
    input_tokens = int(getattr(response, "prompt_eval_count", 0) or 0)
    output_tokens = int(getattr(response, "eval_count", 0) or 0)
    return thinking, content, input_tokens, output_tokens


def evaluate_with_retries(
    query: str,
    context: str,
    prompt_template: str,
    prompt_examples: dict[str, str],
    model: str,
    seed: int,
    request_timeout: int,
    max_retries: int,
    retry_delay_seconds: int,
) -> tuple[str, str, str, int, int]:
    if not (context or "").strip():
        return "skipped: empty context", "unknown", "", 0, 0

    prompt = build_prompt(query, context, prompt_template, prompt_examples, seed)
    for attempt in range(max_retries + 1):
        try:
            thinking, content, input_tokens, output_tokens = call_ollama(prompt, model)
            parse_text = content if content.strip() else thinking
            reasoning, predicted_label, final_output = parse_response(parse_text, fallback_reasoning=thinking)
            return reasoning, predicted_label, final_output, input_tokens, output_tokens
        except Exception as exc:
            if attempt >= max_retries:
                return f"Error: {exc}", "Error", "", 0, 0
            sleep_seconds = retry_delay_seconds * (attempt + 1)
            print(
                f"ollama error on attempt {attempt + 1}/{max_retries}: {exc}. "
                f"retyr in {sleep_seconds}s...",
                flush=True,
            )
            time.sleep(sleep_seconds)
    return "Error: retry loop exhausted", "Error", "", 0, 0


def query_mode_from_row(row: Dict[str, str]) -> str:
    multi_hop = (row.get("Multi-hop", "") or "").strip()
    false_premise = (row.get("False Premise", "") or "").strip()
    if multi_hop == "Yes" and false_premise == "No":
        return "multi-hop"
    if multi_hop == "No" and false_premise == "Yes":
        return "false-premise"
    if multi_hop == "No" and false_premise == "No":
        return "regular"
    return "other"


def init_detail_csv(path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fieldnames())
        writer.writeheader()


def append_detail_row(path: str, row: Dict[str, str]) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fieldnames())
        writer.writerow(row)


def build_detail_rows(
    rows: List[Dict[str, str]],
    args: argparse.Namespace,
    prompt_template: str,
    prompt_examples: dict[str, str],
) -> List[Dict[str, str]]:
    details: List[Dict[str, str]] = load_existing_rows(args.output_csv) if args.resume else []
    completed_keys = {(row.get("ID", ""), row.get("Evaluated Context Column", "")) for row in details}
    if not args.resume or not details:
        init_detail_csv(args.output_csv)
        details = []
        completed_keys = set()
    total = len(rows) * len(CONTEXT_SPECS)
    completed = len(details)

    for row_idx, row in enumerate(rows, start=1):
        query = row.get("Query", "")
        for context_column, context_type, gold_label in CONTEXT_SPECS:
            key = (row.get("ID", ""), context_column)
            if key in completed_keys:
                continue
            completed += 1
            print(
                f"Evaluating item {completed}/{total} "
                f"(row {row_idx}/{len(rows)}, {context_type})",
                flush=True,
            )
            context = row.get(context_column, "")
            reasoning, predicted_label, final_output, input_tokens, output_tokens = evaluate_with_retries(
                query=query,
                context=context,
                prompt_template=prompt_template,
                prompt_examples=prompt_examples,
                model=args.ollama_model,
                seed=args.seed,
                request_timeout=args.request_timeout,
                max_retries=args.max_retries,
                retry_delay_seconds=args.retry_delay_seconds,
            )
            correct = predicted_label == gold_label
            detail_row = {
                "ID": row.get("ID", ""),
                "Query": query,
                "Multi-hop": row.get("Multi-hop", ""),
                "False Premise": row.get("False Premise", ""),
                "Query Category": query_mode_from_row(row),
                "Evaluated Context Column": context_column,
                "Evaluated Context Type": context_type,
                "Context": context,
                "Gold Label": gold_label,
                "Predicted Label": predicted_label,
                "Correct": "Yes" if correct else "No",
                "Input Tokens": str(input_tokens),
                "Output Tokens": str(output_tokens),
                "Final Output": final_output,
                "Reasoning": reasoning,
            }
            details.append(detail_row)
            append_detail_row(args.output_csv, detail_row)
            completed_keys.add(key)
    return details


def accuracy(rows: List[Dict[str, str]]) -> float:
    if not rows:
        return 0.0
    correct = sum(1 for row in rows if row.get("Correct") == "Yes")
    return correct / len(rows)


def confusion_matrix(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, int]]:
    matrix = {
        "Yes": {"Yes": 0, "No": 0, "Unknown": 0, "Error": 0},
        "No": {"Yes": 0, "No": 0, "Unknown": 0, "Error": 0},
    }
    for row in rows:
        gold = row.get("Gold Label", "")
        pred = row.get("Predicted Label", "")
        if gold in matrix and pred in matrix[gold]:
            matrix[gold][pred] += 1
    return matrix


def grouped_accuracy(rows: List[Dict[str, str]], key: str) -> Dict[str, Dict[str, float | int]]:
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get(key, "")].append(row)

    out: Dict[str, Dict[str, float | int]] = {}
    for group_name, group_rows in sorted(grouped.items()):
        out[group_name] = {
            "count": len(group_rows),
            "correct": sum(1 for row in group_rows if row.get("Correct") == "Yes"),
            "accuracy": accuracy(group_rows),
        }
    return out


def summarize_metrics(rows: List[Dict[str, str]], args: argparse.Namespace) -> Dict[str, object]:
    # token counts are just copied from the ollama response metadata i think
    predicted_counts = Counter(row.get("Predicted Label", "") for row in rows)
    input_token_consumption = sum(int(row.get("Input Tokens", "0") or 0) for row in rows)
    output_token_consumption = sum(int(row.get("Output Tokens", "0") or 0) for row in rows)
    return {
        "input_csv": args.input_csv,
        "output_csv": args.output_csv,
        "ollama_model": args.ollama_model,
        "total_evaluations": len(rows),
        "Input token consumption": input_token_consumption,
        "Output token consumption": output_token_consumption,
        "Total token consumption": input_token_consumption + output_token_consumption,
        "overall_accuracy": accuracy(rows),
        "predicted_label_counts": dict(sorted(predicted_counts.items())),
        "accuracy_by_context_type": grouped_accuracy(rows, "Evaluated Context Type"),
        "accuracy_by_query_category": grouped_accuracy(rows, "Query Category"),
        "confusion_matrix": confusion_matrix(rows),
    }


def write_detail_csv(path: str, rows: List[Dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fieldnames())
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_json(path: str, metrics: Dict[str, object]) -> None:
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def print_metrics(metrics: Dict[str, object]) -> None:
    print("\nMetrics", flush=True)
    print(f"Input token consumption: {metrics['Input token consumption']}", flush=True)
    print(f"Output token consumption: {metrics['Output token consumption']}", flush=True)
    print(f"Total token consumption: {metrics['Total token consumption']}", flush=True)
    print(f"Overall accuracy: {metrics['overall_accuracy']:.4f}", flush=True)
    print("Accuracy by context type:", flush=True)
    for key, value in metrics["accuracy_by_context_type"].items():
        print(
            f"  {key}: {value['correct']}/{value['count']} = {value['accuracy']:.4f}",
            flush=True,
        )
    print("Accuracy by query category:", flush=True)
    for key, value in metrics["accuracy_by_query_category"].items():
        print(
            f"  {key}: {value['correct']}/{value['count']} = {value['accuracy']:.4f}",
            flush=True,
        )
    print("Confusion matrix (gold -> predicted):", flush=True)
    for gold, row in metrics["confusion_matrix"].items():
        print(f"  {gold}: {row}", flush=True)


def main() -> None:
    args = parse_args()
    prompt_template, prompt_examples = load_prompt_assets(Path(args.examples_csv))
    rows = load_rows(args.input_csv)
    detail_rows = build_detail_rows(rows, args, prompt_template, prompt_examples)
    metrics = summarize_metrics(detail_rows, args)
    write_metrics_json(args.metrics_json, metrics)
    print_metrics(metrics)
    print(f"\nWrote detailed results to {args.output_csv}", flush=True)
    print(f"Wrote metrics summary to {args.metrics_json}", flush=True)


if __name__ == "__main__":
    main()
