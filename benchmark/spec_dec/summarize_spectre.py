#!/usr/bin/env python3
"""Collect per-point SPECTRE summaries into summary.csv."""
import argparse, csv, json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    root = parser.parse_args().run_dir.resolve()
    rows = []
    for path in sorted(root.glob("*/*/*_summary.json")):
        label = path.relative_to(root).parts[0]
        for row in json.loads(path.read_text()):
            rows.append({"label": label, **row})
    if not rows:
        raise SystemExit(f"no summaries found under {root}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {root / 'summary.csv'}")

if __name__ == "__main__":
    main()
