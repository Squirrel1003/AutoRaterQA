import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


EXAMPLES_CSV = Path("dataset_gen/Autorater QA Dataset - Reasoning Examples + Query.csv")
TYPE_TO_COLUMNS = {
    "regular": ("Regular + ", "Regular -"),
    "multi-hop": ("Multi-hop +  ", "Multi-hop -"),
    "false-premise": ("False-premise +", "False-premise -"),
}
LONG_CONTEXT_SPECS = [
    ("Long context(+)", "LC (+)"),
    ("Long context(-)", "LC (-)"),
]


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)


def load_prompt_assets() -> tuple[str, dict[str, str]]:
    with EXAMPLES_CSV.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly 1 prompt row in {EXAMPLES_CSV}, found {len(rows)}")

    row = rows[0]
    template = str(row["Query Template"] or "").replace("[RESULT] TRUE/FALSE", "[RESULT] YES/NO").strip()
    examples = {}
    for key, value in row.items():
        if key == "Query Template":
            continue
        if value is None:
            value = ""
        examples[key] = str(value).replace("[RESULT] TRUE", "[RESULT] YES").replace("[RESULT] FALSE", "[RESULT] NO").strip()
    return template, examples


PROMPT_TEMPLATE, PROMPT_EXAMPLES = load_prompt_assets()


def infer_query_type(row: dict) -> str:
    multi_hop = str(row.get("Multi-hop", "")).strip().lower()
    false_premise = str(row.get("False Premise", "")).strip().lower()
    if multi_hop == "yes" and false_premise == "no":
        return "multi-hop"
    if multi_hop == "no" and false_premise == "yes":
        return "false-premise"
    return "regular"


def build_examples_block(query_type: str) -> str:
    positive_col, negative_col = TYPE_TO_COLUMNS[query_type]
    positive_example = PROMPT_EXAMPLES[positive_col]
    negative_example = PROMPT_EXAMPLES[negative_col]
    return "\n\n".join([positive_example, negative_example]).strip()


def build_prompt(query: str, context: str, query_type: str) -> str:
    prompt = PROMPT_TEMPLATE.replace("{query}", query).replace("{context}", context).strip()
    examples_block = build_examples_block(query_type)
    return "\n\n".join([prompt, examples_block]).strip()


def parse_yes_no_result(text: str) -> tuple[str, str]:
    match = re.search(r"(?i)\[RESULT\]\s*(YES|NO)", text or "")
    if match:
        label = "Yes" if match.group(1).upper() == "YES" else "No"
        reasoning = (text or "")[:match.start()].strip()
        return reasoning, label
    return (text or "").strip(), "Unknown"


def evaluate_rag_context(query: str, context: str, query_type: str, model_name: str = "gemini-3.1-pro-preview"):
    if context is None or not str(context).strip():
        return "Skipped: Empty context", "None"

    prompt = build_prompt(query, str(context), query_type)

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
            ),
        )
        return parse_yes_no_result(response.text or "")
    except Exception as e:
        return f"Error: {e}", "Error"


def process_row(row_index: int, row: dict):
    query = row["Query"]
    query_type = infer_query_type(row)
    results = {}

    for context_col_name, output_prefix in LONG_CONTEXT_SPECS:
        context = row.get(context_col_name, "")
        reasoning, label = evaluate_rag_context(query, context, query_type)
        results[f"{output_prefix} Reasoning"] = reasoning
        results[f"{output_prefix} Label"] = label

    return row_index, results


def load_input_rows(input_csv: str) -> list[dict]:
    with open(input_csv, newline="", encoding="utf-8", errors="replace") as f:
        sample = f.read(4096)
        f.seek(0)
        first_line = sample.splitlines()[0] if sample else ""
        if "Query" in first_line:
            rows = list(csv.DictReader(f))
        else:
            # fallback for the older bare csv layout..
            reader = csv.reader(f)
            rows = []
            for raw in reader:
                if not raw:
                    continue
                padded = raw + [""] * max(0, 5 - len(raw))
                rows.append(
                    {
                        "ID": "",
                        "Query": padded[0],
                        "Long context(+)": padded[3],
                        "Long context(-)": padded[4],
                    }
                )

    for row in rows:
        if "ID" not in row:
            row["ID"] = ""
        if "Multi-hop" not in row:
            row["Multi-hop"] = "No"
        if "False Premise" not in row:
            row["False Premise"] = "No"

    if rows:
        missing = [name for name in ["Query", *(name for name, _ in LONG_CONTEXT_SPECS)] if name not in rows[0]]
        if missing:
            raise RuntimeError(f"Input CSV is missing required columns: {missing}")
    return rows


def process_rag_dataset_batched(input_csv: str, output_csv: str, concurrent_rows: int = 5):
    print(f"Loading dataset: {input_csv}...")
    rows = load_input_rows(input_csv)

    for row in rows:
        for _, output_prefix in LONG_CONTEXT_SPECS:
            row[f"{output_prefix} Reasoning"] = ""
            row[f"{output_prefix} Label"] = ""

    total_rows = len(rows)
    print(f"Found {total_rows} rows. Processing {concurrent_rows} rows simultaneously...\n")

    completed_count = 0
    with ThreadPoolExecutor(max_workers=concurrent_rows) as executor:
        futures = {executor.submit(process_row, idx, row): idx for idx, row in enumerate(rows)}
        for future in as_completed(futures):
            row_index, row_results = future.result()
            for col_name, value in row_results.items():
                rows[row_index][col_name] = value
            completed_count += 1
            print(f"Completed {completed_count}/{total_rows} rows...")

    final_columns = [
        "ID",
        "LC (+) Reasoning",
        "LC (+) Label",
        "LC (-) Reasoning",
        "LC (-) Label",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=final_columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in final_columns})
    print(f"\nProcessing complete! Batched results saved to {output_csv}")


if __name__ == "__main__":
    INPUT_FILE = "remaining.csv"
    OUTPUT_FILE = "31Pro_remaining_reasoning.csv"

    process_rag_dataset_batched(INPUT_FILE, OUTPUT_FILE, concurrent_rows=2)
