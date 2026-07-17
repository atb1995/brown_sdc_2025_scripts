#!/usr/bin/env python3
"""
extract_gw_results.py
Scans all sk_imex_*.out and sk_sdc_*.out log files and extracts RESULT lines
into a single deduplicated CSV, taking the max elapsed_s across ranks.

Usage: python extract_gw_results.py [logs_dir] [output_csv]
"""

import os
import sys
import csv
from glob import glob

LOGS_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    "/projects/u35z/brown_sdc_2025_scripts/batch_scripts/logs"
OUTPUT_CSV = sys.argv[2] if len(sys.argv) > 2 else \
    "/projects/u35z/brown_sdc_2025_scripts/batch_scripts/gw_wallclock_results.csv"

def parse_result_line(line):
    line = line.strip()
    if line.startswith("RESULT,"):
        line = line[len("RESULT,"):]
    fields = {}
    for token in line.split(","):
        token = token.strip()
        if "=" in token:
            k, v = token.split("=", 1)
            fields[k.strip()] = v.strip()
    return fields if fields else None

def dedup_key(record):
    """Unique key for a run — all fields except elapsed_s and source_log."""
    return (
        record.get("scheme", ""),
        record.get("dt_s", ""),
        record.get("tmax_s", ""),
        record.get("ncells_per_edge", ""),
        record.get("M", ""),
        record.get("k", ""),
        record.get("qdelta_imp", ""),
    )

# Collect all records, keeping max elapsed_s per unique run
best = {}  # dedup_key -> record with max elapsed_s

log_files = sorted(glob(os.path.join(LOGS_DIR, "sk_*.out")))
print(f"Scanning {len(log_files)} log files in {LOGS_DIR}...")

for log_file in log_files:
    with open(log_file, "r", errors="replace") as f:
        for line in f:
            if line.startswith("RESULT,"):
                record = parse_result_line(line)
                if not record:
                    continue
                record["source_log"] = os.path.basename(log_file)
                key = dedup_key(record)
                elapsed = float(record.get("elapsed_s", 0))
                if key not in best or elapsed > float(best[key].get("elapsed_s", 0)):
                    best[key] = record

records = list(best.values())
# Sort by scheme, then dt_s descending, then M, k, qdelta_imp
records.sort(key=lambda r: (
    r.get("scheme", ""),
    r.get("M", ""),
    r.get("k", ""),
    r.get("qdelta_imp", ""),
    float(r.get("dt_s", 0)),
))

print(f"Found {len(records)} unique runs.")

# Fieldnames
priority = ["scheme", "dt_s", "tmax_s", "ncells_per_edge", "elapsed_s",
            "ncores_total", "ncores_spatial", "ncores_temporal",
            "M", "k", "qdelta_imp", "source_log"]
seen_keys = set()
all_keys = []
for k in priority:
    if k not in seen_keys:
        all_keys.append(k)
        seen_keys.add(k)
for record in records:
    for k in record:
        if k not in seen_keys:
            all_keys.append(k)
            seen_keys.add(k)

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        writer.writerow(record)

print(f"Written to {OUTPUT_CSV}")