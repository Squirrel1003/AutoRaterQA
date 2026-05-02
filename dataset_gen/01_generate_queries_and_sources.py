"""stage 1 : generate synthetic queries w/ Gemini and fetch top-3 google results

output csv has one row per generated query kinda like:
- Query, Multi-hop, False Premise
- Text 1/2/3 URL and extracted article text

env vars stuff:
- GOOGLE_CLOUD_PROJECT: required
- GOOGLE_CLOUD_LOCATION: required
- SERPER_API_KEY: required, for google search via Serper
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai.types import HttpOptions


DEFAULT_MODEL = "gemini-3.1-pro-preview"
SEARCH_GENERATION_MODEL = "gemini-3-flash-preview"
SERPER_URL = "https://google.serper.dev/search"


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
    parser = argparse.ArgumentParser(description="Generate synthetic queries and retrieve top-3 sources.")
    parser.add_argument("--input_csv", default="initial_dataset.csv")
    parser.add_argument("--output_csv", default="batch_01output.csv")
    parser.add_argument("--batch_size", type=int, default=51)
    parser.add_argument(
        "--query_mode",
        choices=["multi-hop", "false-premise", "mixed", "mixed-allow-no-no", "no-no", "strict-thirds"],
        default="mixed",
        help="Controls how Multi-hop / False Premise labels are generated.",
    )
    parser.add_argument(
        "--custom_prompt",
        default="",
        help="Optional instruction appended to query-generation prompt.",
    )
    parser.add_argument("--gemini_model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--search_model",
        default=SEARCH_GENERATION_MODEL,
        help="Gemini model used to decompose queries into search questions.",
    )
    parser.add_argument("--request_timeout", type=int, default=20)
    parser.add_argument("--seed_rows", type=int, default=40)
    parser.add_argument(
        "--seed_range",
        default="",
        help="Optional 1-based half-open range like 10-15 (includes rows 10..14). Overrides --seed_rows.",
    )
    parser.add_argument("--max_retries", type=int, default=8)
    parser.add_argument("--retry_delay_seconds", type=int, default=20)
    return parser.parse_args()


@dataclass
class GeneratedQuery:
    query: str
    multi_hop: str
    false_premise: str


def load_seed_examples(input_csv: str, n: int) -> List[Dict[str, str]]:
    with open(input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < n:
        raise ValueError(f"Need at least {n} rows in input CSV, found {len(rows)}")
    return rows[:n]


def parse_seed_range(seed_range: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", seed_range or "")
    if not m:
        raise ValueError(f"Invalid --seed_range '{seed_range}'. Expected format start-end, e.g. 10-15.")
    start = int(m.group(1))
    end = int(m.group(2))
    if start < 1 or end <= start:
        raise ValueError(f"Invalid --seed_range '{seed_range}'. Require start>=1 and end>start.")
    return start, end


def load_seed_examples_by_range(input_csv: str, seed_range: str) -> List[Dict[str, str]]:
    with open(input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    start, end = parse_seed_range(seed_range)
    start_idx = start - 1
    end_idx = end - 1
    if start_idx >= len(rows):
        raise ValueError(f"--seed_range start ({start}) exceeds row count ({len(rows)}).")
    sliced = rows[start_idx:min(end_idx, len(rows))]
    if not sliced:
        raise ValueError(f"--seed_range '{seed_range}' produced 0 rows.")
    return sliced


def normalize_yes_no(value: str) -> str:
    v = (value or "").strip().lower()
    if v in {"yes", "y", "true", "1"}:
        return "Yes"
    return "No"


def extract_json(text: str):
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    return json.loads(text)


def build_query_prompt(seed_examples: List[Dict[str, str]], batch_size: int, query_mode: str, custom_prompt: str) -> str:
    mode_instruction = {
        "multi-hop": "Generate all rows with Multi-hop='Yes' and False Premise='No'.",
        "false-premise": "Generate all rows with False Premise='Yes' and Multi-hop='No'.",
        "mixed": "Generate a mix of rows; each row must have at least one of Multi-hop/False Premise set to 'Yes'.",
        "mixed-allow-no-no": (
            "Generate a mix of rows and include some rows with Multi-hop='No' and False Premise='No' "
            "(at least 20% of rows should be No/No)."
        ),
        "no-no": "Generate all rows with Multi-hop='No' and False Premise='No'.",
    }[query_mode]

    examples = []
    for i, row in enumerate(seed_examples, start=1):
        examples.append(
            {
                "example_id": i,
                "Query": row.get("Query", ""),
                "Multi-hop": row.get("Multi-hop", ""),
                "False Premise": row.get("False Premise", ""),
            }
        )

    prompt = f"""
You are generating synthetic rows for an Autorater QA-style dataset.

Use these 5 examples to match style and difficulty:
{json.dumps(examples, indent=2, ensure_ascii=False)}

Task:
- Generate exactly {batch_size} new rows.
- Output JSON only as a list of objects.
- Each object keys: Query, Multi-hop, False Premise.
- Multi-hop and False Premise must be either "Yes" or "No".
- {mode_instruction}
- Keep queries varied and realistic.

User custom guidance (if any):
{custom_prompt or "<none>"}

Return format example:
[
  {{"<Query>, <Multi-hop>, <False Premise>"}}
]
""".strip()
    return prompt


def is_transient_model_error(exc: Exception) -> bool:
    text = str(exc).upper()
    return any(tok in text for tok in ("503", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "INTERNAL", "499", "CANCELLED"))


def call_with_retries(fn, *args, max_retries: int, retry_delay_seconds: int, **kwargs):
    attempt = 0
    while True:
        try:
            return fn(*args, **kwargs)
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


def generate_queries(client: genai.Client, model: str, prompt: str) -> List[GeneratedQuery]:
    resp = client.models.generate_content(model=model, contents=prompt)
    payload = extract_json(resp.text or "")
    if not isinstance(payload, list):
        raise ValueError("Gemini output is not a JSON list")

    rows: List[GeneratedQuery] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        query = str(item.get("Query", "")).strip()
        if not query:
            continue
        rows.append(
            GeneratedQuery(
                query=query,
                multi_hop=normalize_yes_no(str(item.get("Multi-hop", "No"))),
                false_premise=normalize_yes_no(str(item.get("False Premise", "No"))),
            )
        )
    return rows


def generate_strict_thirds(
    client: genai.Client,
    model: str,
    seed_examples: List[Dict[str, str]],
    batch_size: int,
    custom_prompt: str,
    max_retries: int,
    retry_delay_seconds: int,
) -> List[GeneratedQuery]:
    """make 3 seperate Gemini calls and force-assign the labels after.

    splits *batch_size* into three slices and generates queries using the
    existing ``no-no``, ``false-premise``, and ``multi-hop`` prompts, then
    overwrites returned labels so the model cant really deviate.
    """
    third = batch_size // 3
    remainder = batch_size - 3 * third
    slices = [
        ("no-no", "No", "No", third + (1 if remainder > 0 else 0)),
        ("false-premise", "No", "Yes", third + (1 if remainder > 1 else 0)),
        ("multi-hop", "Yes", "No", third),
    ]

    all_queries: List[GeneratedQuery] = []
    for mode, mh, fp, count in slices:
        if count == 0:
            continue
        prompt = build_query_prompt(seed_examples, count, mode, custom_prompt)
        raw = call_with_retries(
            generate_queries,
            client,
            model,
            prompt,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )
        for gq in raw[:count]:
            gq.multi_hop = mh
            gq.false_premise = fp
        all_queries.extend(raw[:count])
        print(
            f"  [strict-thirds] Generated {min(len(raw), count)} "
            f"queries for Multi-hop={mh}, False Premise={fp}",
            flush=True,
        )

    return all_queries


def build_search_questions_prompt(queries: List[GeneratedQuery]) -> str:
    items = []
    for i, gq in enumerate(queries, start=1):
        items.append({"id": i, "query": gq.query, "multi_hop": gq.multi_hop, "false_premise": gq.false_premise})

    return f"""
You are an expert research assistant. For each query below, determine how many
unique pieces of information are needed to fully answer it (between 1 and 3).
Then produce one concise Google-search-style question for each piece.

Queries:
{json.dumps(items, indent=2, ensure_ascii=False)}

Return JSON only — a list of objects in the same order, one per query:
[
  {{
    "id": 1,
    "search_questions": ["<search question 1>", "<search question 2>"]
  }}
]

Rules:
- Each object must have 1 to 3 search questions.
- Multi-hop queries typically need 2-3 questions (one per hop).
- Simple queries need only 1 question.
- Questions should be short, specific, and optimised for Google Search.
""".strip()


def generate_search_questions(
    client: genai.Client,
    model: str,
    queries: List[GeneratedQuery],
) -> List[List[str]]:
    """return a list of search-question lists, 1 per query in *queries*"""
    prompt = build_search_questions_prompt(queries)
    resp = client.models.generate_content(model=model, contents=prompt)
    payload = extract_json(resp.text or "")
    if not isinstance(payload, list):
        raise ValueError("Search-question generation did not return a JSON list")

    result: List[List[str]] = []
    for entry in payload[: len(queries)]:
        raw = entry.get("search_questions", []) if isinstance(entry, dict) else []
        questions = [str(q).strip() for q in raw if str(q).strip()][:3]
        if not questions:
            questions = [queries[len(result)].query]
        result.append(questions)

    while len(result) < len(queries):
        result.append([queries[len(result)].query])

    return result


def serper_search(query: str, api_key: str, timeout: int) -> List[Dict[str, str]]:
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    payload = {"q": query, "num": 10}
    r = requests.post(SERPER_URL, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data.get("organic", [])


def is_trivial_paywall_url(url: str) -> bool:
    lower = url.lower()
    blocked_tokens = [
        "ft.com/",
        "wsj.com/",
        "bloomberg.com/",
        "economist.com/",
        "nytimes.com/",
        "theinformation.com/",
    ]
    return any(t in lower for t in blocked_tokens)


def extract_text_from_url(url: str, timeout: int) -> str:
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
                )
            },
        )
        resp.raise_for_status()
    except Exception:
        return ""

    content_type = resp.headers.get("content-type", "")
    if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
        return ""

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "img", "aside", "nav", "footer", "header"]):
        tag.decompose()

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = "\n".join(p for p in paragraphs if len(p.split()) >= 6)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:20000]


def top_three_results_with_text(query: str, serper_api_key: str, timeout: int) -> List[Dict[str, str]]:
    organic = serper_search(query, serper_api_key, timeout)
    chosen: List[Dict[str, str]] = []

    for item in organic:
        url = (item or {}).get("link", "").strip()
        if not url:
            continue
        if is_trivial_paywall_url(url):
            continue
        article_text = extract_text_from_url(url, timeout)
        if not article_text:
            continue
        chosen.append({"url": url, "text": article_text})
        if len(chosen) == 3:
            break

    while len(chosen) < 3:
        chosen.append({"url": "", "text": ""})

    return chosen


def search_and_collect_sources(
    search_questions: List[str],
    serper_api_key: str,
    timeout: int,
) -> List[Dict[str, str]]:
    """search each sub-question via Serper, pool results, scrape top 3 unique pages"""
    seen_urls: set[str] = set()
    candidates: List[Dict[str, str]] = []

    for sq in search_questions:
        organic = serper_search(sq, serper_api_key, timeout)
        for item in organic:
            url = (item or {}).get("link", "").strip()
            if not url or url in seen_urls:
                continue
            if is_trivial_paywall_url(url):
                continue
            seen_urls.add(url)
            candidates.append({"url": url, "search_question": sq})

    chosen: List[Dict[str, str]] = []
    for cand in candidates:
        article_text = extract_text_from_url(cand["url"], timeout)
        if not article_text:
            continue
        chosen.append({"url": cand["url"], "text": article_text})
        if len(chosen) == 3:
            break

    while len(chosen) < 3:
        chosen.append({"url": "", "text": ""})

    return chosen


def write_stage1_csv(output_csv: str, rows: List[Dict[str, str]]) -> None:
    fieldnames = [
        "Query",
        "Multi-hop",
        "False Premise",
        "Text 1 URL",
        "Text 1",
        "Text 2 URL",
        "Text 2",
        "Text 3 URL",
        "Text 3",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def build_condense_prompt(
    query: str,
    multi_hop: str,
    false_premise: str,
    sources: List[Dict[str, str]],
) -> str:
    source_data = []
    for i, s in enumerate(sources, start=1):
        source_data.append({"text_id": f"Text {i}", "url": s["url"], "text": s["text"][:8000]})

    return f"""
You are condensing scraped web content into the most relevant excerpts for a
given query.

Query: {query}
Multi-hop: {multi_hop}
False Premise: {false_premise}

Source texts:
{json.dumps(source_data, indent=2, ensure_ascii=False)}

Task:
- For each source, extract the passage (up to ~500 words) that is most relevant
  to answering the query.
- Preserve the original wording from the source as much as possible.
- If a source has no relevant content, return an empty string for it.

Return JSON only:
{{
  "Text 1": "<condensed excerpt from Text 1>",
  "Text 2": "<condensed excerpt from Text 2>",
  "Text 3": "<condensed excerpt from Text 3>"
}}
""".strip()


def condense_sources(
    client: genai.Client,
    model: str,
    query: str,
    multi_hop: str,
    false_premise: str,
    sources: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    """call DEFAULT_MODEL to condense scraped texts into relevant excerpts.

    returns *sources* with the ``text`` values replaced by condensed versions
    """
    prompt = build_condense_prompt(query, multi_hop, false_premise, sources)
    resp = client.models.generate_content(model=model, contents=prompt)
    data = extract_json(resp.text or "")
    if not isinstance(data, dict):
        raise ValueError("Condensation step did not return a JSON object")

    condensed: List[Dict[str, str]] = []
    for i, s in enumerate(sources):
        condensed.append( {
            "url": s["url"] ,
            "text": str(data.get(f"Text {i + 1}", s["text"])).strip(),
        } )
    return condensed


def main() -> None:
    args = parse_args()
    load_dotenv()

    gcp_project = os.getenv("GOOGLE_CLOUD_PROJECT")
    gcp_location = os.getenv("GOOGLE_CLOUD_LOCATION")
    if not gcp_project or not gcp_location:
        raise RuntimeError("Missing GOOGLE_CLOUD_PROJECT or GOOGLE_CLOUD_LOCATION")
    serper_api_key = os.getenv("SERPER_API_KEY")
    if not serper_api_key:
        raise RuntimeError("Missing SERPER_API_KEY")

    if args.seed_range:
        seed_examples = load_seed_examples_by_range(args.input_csv, args.seed_range)
    else:
        seed_examples = load_seed_examples(args.input_csv, args.seed_rows)
    client = genai.Client(
        vertexai=True,
        project=gcp_project,
        location=gcp_location,
        http_options=HttpOptions(api_version="v1"),
    )

    if args.query_mode == "strict-thirds":
        generated = generate_strict_thirds(
            client, args.gemini_model, seed_examples, args.batch_size, args.custom_prompt,
            args.max_retries, args.retry_delay_seconds,
        )
    else:
        prompt = build_query_prompt(seed_examples, args.batch_size, args.query_mode, args.custom_prompt)
        generated = call_with_retries(
            generate_queries, client, args.gemini_model, prompt,
            max_retries=args.max_retries, retry_delay_seconds=args.retry_delay_seconds,
        )

    if len(generated) < args.batch_size:
        raise RuntimeError(
            f"Model returned {len(generated)} queries, expected at least {args.batch_size}. "
            "Retry with adjusted prompt/settings."
        )
    generated = generated[: args.batch_size]

    out_rows: List[Dict[str, str]] = []
    search_batch_size = 2
    total_batches = (len(generated) + search_batch_size - 1) // search_batch_size

    for batch_idx in range(0, len(generated), search_batch_size):
        batch = generated[batch_idx : batch_idx + search_batch_size]
        batch_num = batch_idx // search_batch_size + 1
        print(f"Generating search questions for batch {batch_num}/{total_batches} "
              f"({len(batch)} queries)", flush=True)

        search_questions_batch = call_with_retries(
            generate_search_questions, client, args.search_model, batch,
            max_retries=args.max_retries, retry_delay_seconds=args.retry_delay_seconds,
        )

        print(f"  Scraping sources for {len(batch)} queries in parallel...", flush=True)
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = {
                pool.submit(search_and_collect_sources, sq_list, serper_api_key, args.request_timeout): i
                for i, sq_list in enumerate(search_questions_batch)
            }
            results_by_idx: Dict[int, List[Dict[str, str]]] = {}
            for fut in futures:
                idx = futures[fut]
                results_by_idx[idx] = fut.result()

        for i, gq in enumerate(batch):
            sources = results_by_idx[i]
            query_num = batch_idx + i + 1
            print(f"  [{query_num}/{len(generated)}] Done: {gq.query[:60]}...", flush=True)
            out_rows.append(
                {
                    "Query": gq.query,
                    "Multi-hop": gq.multi_hop,
                    "False Premise": gq.false_premise,
                    "Text 1 URL": sources[0]["url"],
                    "Text 1": sources[0]["text"],
                    "Text 2 URL": sources[1]["url"],
                    "Text 2": sources[1]["text"],
                    "Text 3 URL": sources[2]["url"],
                    "Text 3": sources[2]["text"],
                }
            )

        time.sleep(0.5)

    write_stage1_csv(args.output_csv, out_rows)
    print(f"Wrote {len(out_rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
