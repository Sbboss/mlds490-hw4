#!/usr/bin/env python3
"""Fix T-B6 parsing using ANSI-stripped BO progress log."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


def main() -> None:
    results = Path("results")
    progress = (results / "bo_progress_seed0.txt").read_text(encoding="utf-8")
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    vals = []
    for line in progress.splitlines():
        clean = ansi.sub("", line)
        if "|" not in clean:
            continue
        parts = [p.strip() for p in clean.split("|") if p.strip()]
        if len(parts) < 2:
            continue
        try:
            int(parts[0])
            target = float(parts[1])
        except Exception:
            continue
        vals.append(target)
    max_log = max(vals)

    with (results / "bo_probes_seed0.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    max_probe = max(float(r["fitness"]) for r in rows)
    ok = abs(max_log - max_probe) < 1e-6

    tests_path = results / "bo_tests_results.json"
    tests = json.loads(tests_path.read_text(encoding="utf-8"))
    for row in tests:
        if row["id"] == "T-B6":
            row["measured"] = f"max_log={max_log:.8f}, max_probe={max_probe:.8f}"
            row["verdict"] = "PASS" if ok else "NOT HELD"
    tests_path.write_text(json.dumps(tests, indent=2), encoding="utf-8")

    md_lines = ["| id | measured | verdict |", "|---|---|---|"]
    for row in tests:
        md_lines.append(f"| {row['id']} | {row['measured']} | {row['verdict']} |")
    (results / "bo_tests_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"T-B6 updated: ok={ok}, max_log={max_log:.8f}, max_probe={max_probe:.8f}")


if __name__ == "__main__":
    main()

