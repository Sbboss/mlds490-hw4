#!/usr/bin/env python3
"""Aggregate validation results into validation_summary.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def suite_counts(rows: list[dict]) -> tuple[int, int, int]:
    p = sum(1 for r in rows if r["verdict"] == "PASS")
    nh = sum(1 for r in rows if r["verdict"] == "NOT HELD")
    nr = sum(1 for r in rows if r["verdict"] == "NOT RUN")
    return p, nh, nr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("validation_summary.md"))
    args = parser.parse_args()

    core = load_json(args.results_dir / "core_tests_results.json")
    tc4b = json.loads((args.results_dir / "tc4b_posthoc.json").read_text(encoding="utf-8"))
    core_plus = core + [
        {
            "id": "T-C4b (post hoc)",
            "what": tc4b["what"],
            "prediction": tc4b["prediction"],
            "measured": tc4b["measured"],
            "verdict": tc4b["verdict"],
        }
    ]

    ga = load_json(args.results_dir / "ga_tests_results.json")
    bo = load_json(args.results_dir / "bo_tests_results.json")
    ts = load_json(args.results_dir / "system_tests_results.json")

    suites = [
        ("core (T-C1..T-C8 + T-C4b)", core_plus),
        ("ga (T-G1..T-G11)", ga),
        ("bo (T-B1..T-B7)", bo),
        ("system (T-S1..T-S7)", ts),
    ]

    lines = []
    lines.append("# Validation Summary")
    lines.append("")
    lines.append("| suite | PASS | NOT HELD | NOT RUN |")
    lines.append("|---|---:|---:|---:|")
    for name, rows in suites:
        p, nh, nr = suite_counts(rows)
        lines.append(f"| {name} | {p} | {nh} | {nr} |")
    lines.append("")

    for name, rows in suites:
        lines.append(f"## {name}")
        lines.append("")
        lines.append("| id | what | prediction | measured | verdict |")
        lines.append("|---|---|---|---|---|")
        for r in rows:
            lines.append(
                f"| {r['id']} | {r['what']} | {r['prediction']} | {r['measured']} | {r['verdict']} |"
            )
        lines.append("")

    lines.append("## NOT HELD / NOT RUN details")
    lines.append("")
    for _name, rows in suites:
        for r in rows:
            if r["verdict"] != "PASS":
                lines.append(f"- {r['id']}: {r['verdict']} ({r['measured']})")
    lines.append("")

    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

