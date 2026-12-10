#!/usr/bin/env python3
"""exp09: fits campaign_tools/perf_model.py to the stage medians of a
board campaign (exp03 and exp06, class uniform), one model per configuration.
Usage: model_fit.py <campaign_tools dir> <board campaign> <clean dir>"""
import csv
import os
import sys

sys.path.insert(0, sys.argv[1])
import perf_model  # noqa: E402

camp, clean = sys.argv[2], sys.argv[3]
rows = []
for e in ("exp03_time_breakdown", "exp06_throughput"):
    p = os.path.join(camp, e, "clean", "summary.csv")
    if not os.path.exists(p):
        continue
    for r in csv.DictReader(open(p)):
        if r.get("class") != "uniform" or not r.get("t_total_median_s"):
            continue
        if r.get("backend") == "hetero":
            r["backend"] = f"hetero_{r.get('ime_workers')}i{r.get('rvv_workers')}r_{r.get('schedule')}"
        else:
            r["backend"] = f"{r.get('backend')}_1c"
        rows.append(r)
uniq = {}
for r in rows:   # exp06 overrides exp03 for the same configuration, size and moduli
    uniq[(r["backend"], r["n"], r["moduli"])] = r
rows = list(uniq.values())
os.makedirs(clean, exist_ok=True)
print(f"{len(rows)} configurations from {camp}")
print(perf_model.fit_and_predict(rows, clean))
