"""Fail if any number in README.md is not backed by results/.

Two checks:
1. Every table block in the README (<!-- table:NAME --> ... <!-- /table:NAME -->) must equal,
   character for character, the table that src/make_report.py regenerates from results/ now.
   Every generated table must appear in the README.
2. Every number in README prose (outside tables, code blocks, inline code, links and
   image paths) must appear among the numbers that make_report.py derives from results/
   (all table cells plus results/report_numbers.json) or in the short CONSTANTS list
   below, which holds numbers that are facts about the setup, not results.

Usage: python src/check_readme.py   (exit code 1 on any failure)
"""
import json
import re
import sys

from make_report import build_numbers, build_tables

README = "README.md"

# Numbers allowed in prose that are not results. Each has a reason.
CONSTANTS = {
    "2020": "Banking77 paper year",
    "2021": "LoRA paper year",
    "2003.04807": "Banking77 arXiv id",
    "2106.09685": "LoRA arXiv id",
    "4.0": "model family name, Granite 4.0",
    "4.1": "model family name mentioned in the plan, Granite 4.1",
    "3": "Granite 4.1 3B, model size in name",
    "95": "95% confidence intervals",
    "10,000": "bootstrap resamples (src/stats.py)",
    "13": "n-gram length for the overlap check",
    "500": "size of the valid_500 subset",
    "2,000": "few-shot prompt budget from the plan (about 2,000 tokens)",
    "16": "max new tokens and unified memory size",
    "45": "planned training budget in minutes",
    "1.0": "release tag v1.0",
    "2.0": "Apache 2.0 licence",
}
SMALL_INT_MAX = 12  # counts like "three figures", "step 4", "rank 4" are allowed in prose

NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def norm(tok):
    return tok.replace(",", "").rstrip(".")


def numbers_in(obj, acc):
    if isinstance(obj, dict):
        for v in obj.values():
            numbers_in(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            numbers_in(v, acc)
    else:
        for t in NUM.findall(str(obj)):
            acc.add(norm(t))
    return acc


def strip_non_prose(text):
    text = re.sub(r"<!-- table:(\w+) -->.*?<!-- /table:\1 -->", "", text, flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    return text


def main():
    readme = open(README).read()
    tables = build_tables()
    failures = []

    found = dict(re.findall(r"<!-- table:(\w+) -->\n(.*?)\n<!-- /table:\1 -->", readme, flags=re.S))
    for name, table in tables.items():
        if name not in found:
            failures.append(f"table '{name}' is missing from the README")
        elif found[name].strip() != table.strip():
            failures.append(f"table '{name}' differs from what results/ gives now")
    for name in found:
        if name not in tables:
            failures.append(f"README has table '{name}' that make_report.py does not generate")

    allowed = numbers_in(tables, set())
    numbers_in(build_numbers(), allowed)
    allowed |= {norm(k) for k in CONSTANTS}
    prose = strip_non_prose(readme)
    for lineno, line in enumerate(prose.splitlines(), 1):
        for tok in NUM.findall(line):
            t = norm(tok)
            if t in allowed:
                continue
            if t.isdigit() and int(t) <= SMALL_INT_MAX:
                continue
            failures.append(f"prose number '{tok}' not found in results-derived numbers: {line.strip()[:110]}")

    n_tables = len(found)
    if failures:
        print("check_readme FAILED")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print(f"check_readme OK: {n_tables} tables match results/, every prose number is backed by results/ or a listed constant")


if __name__ == "__main__":
    main()
