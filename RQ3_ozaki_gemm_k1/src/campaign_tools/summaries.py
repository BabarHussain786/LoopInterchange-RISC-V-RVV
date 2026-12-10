"""Clean tables of the Ozaki-II GEMM campaigns (stages A3, P2 selection, P3 class test, P6).

Standard library only, except the performance-model fit (perf_model.py, numpy),
which is skipped with a note when numpy is missing (run --only P6 again on the host).
"""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def gamma(k, u):
    return k * u / (1 - k * u)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _write(path, rows, cols):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


# ------------------------------------------------------------------ A3
def dd_target_met(row):
    """double-double level for one ozaki2_dd row: the dd GEMM baseline's bound 2 n 2^-104 sum|ab|."""
    n = int(row["n"])
    ok = row["status"] == "ok" and int(row["nonfinite"] or 0) == 0
    return ok and _f(row["max_scaled"]) <= 2.0 * n * 2.0 ** -104


def targets_met(row, native64):
    """(FP32-level, FP64-level) for one Scheme II row (requirements §2)."""
    n = int(row["n"])
    ms, nr = _f(row["max_scaled"]), _f(row["norm_rel"])
    ok = row["status"] == "ok" and int(row["nonfinite"] or 0) == 0
    fp32 = ok and ms <= gamma(n + 2, 2.0 ** -24)
    fp64 = ok and ms <= gamma(n, 2.0 ** -53) and nr <= native64
    return fp32, fp64


def accuracy_summary(rows, clean):
    clean = Path(clean)
    native64 = {(r["class"], r["n"], r["seed"]): _f(r["norm_rel"]) for r in rows if r["method"] == "native_fp64"}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["moduli"], r["class"], r["n"])].append(r)
    out = []
    for (method, mods, cls, n), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][2], int(kv[0][3]),
                                                                           int(kv[0][1] or 0))):
        rec = {"method": method, "moduli": mods, "int8_products": g[0]["int8_products"], "class": cls, "n": n,
               "seeds": len(g)}
        for m in ("max_scaled", "max_rel", "norm_rel", "max_scaled_zero"):
            v = [_f(r[m]) for r in g]
            rec[f"{m}_median"] = statistics.median(v)
            rec[f"{m}_max"] = max(v)
        if method == "ozaki2":
            met = [targets_met(r, native64.get((r["class"], r["n"], r["seed"]), math.nan)) for r in g]
            rec["fp32_level_all_seeds"] = all(a for a, _ in met)
            rec["fp64_level_all_seeds"] = all(b for _, b in met)
        else:
            rec["fp32_level_all_seeds"] = rec["fp64_level_all_seeds"] = ""
        # double-double level (revision 2026-12): the bound that the dd GEMM baseline
        # guarantees (benchmarks/tools/dd_time.c), |error| <= 2 n 2^-104 sum|ab|
        rec["dd_level_all_seeds"] = all(dd_target_met(r) for r in g) if method == "ozaki2_dd" else ""
        out.append(rec)
    cols = ["method", "moduli", "int8_products", "class", "n", "seeds"] + \
           [f"{m}_{s}" for m in ("max_scaled", "max_rel", "norm_rel", "max_scaled_zero") for s in ("median", "max")] + \
           ["fp32_level_all_seeds", "fp64_level_all_seeds", "dd_level_all_seeds"]
    _write(clean / "accuracy_summary.csv", out, cols)

    # smallest number of moduli reaching each target: per (class, n), and over all sizes
    sel = []
    by = defaultdict(dict)
    for r in out:
        if r["method"] in ("ozaki2", "ozaki2_dd"):
            by[(r["method"], r["class"], r["n"])][int(r["moduli"])] = r
    sizes = defaultdict(set)
    for meth, cls, n in by:
        sizes[cls].add(n)
    for cls in sorted(sizes):
        for target, key, meth in (("fp32", "fp32_level_all_seeds", "ozaki2"), ("fp64", "fp64_level_all_seeds", "ozaki2"),
                                  ("dd", "dd_level_all_seeds", "ozaki2_dd")):
            if not any((meth, cls, n) in by for n in sizes[cls]):
                continue
            per_size = {}
            for n in sorted(sizes[cls], key=int):
                ok = sorted(m for m, r in by[(meth, cls, n)].items() if r[key])
                # the smallest setting from which every larger tested setting also passes
                tested = sorted(by[(meth, cls, n)])
                first = next((m for m in tested if all(by[(meth, cls, n)][x][key] for x in tested if x >= m)), None)
                per_size[n] = first
                sel.append({"class": cls, "n": n, "target": target, "moduli": first if first else "none",
                            "int8_products": by[(meth, cls, n)][first]["int8_products"] if first else "",
                            "note": "" if first else f"not reached with {tested[-1]} moduli"})
            vals = list(per_size.values())
            allm = max(vals) if all(v is not None for v in vals) else None
            sel.append({"class": cls, "n": "all", "target": target, "moduli": allm if allm else "none",
                        "int8_products": "", "note": "largest of the per-size settings" if allm else
                        "not reached at every size"})
    _write(clean / "settings_selected.csv", sel, ["class", "n", "target", "moduli", "int8_products", "note"])
    return len(out), len(sel)


def chosen_settings(rows):
    out = defaultdict(dict)
    for r in rows:
        if r["n"] == "all":
            out[r["class"]][r["target"]] = int(r["moduli"]) if r["moduli"] not in ("none", "") else None
    return {k: v for k, v in out.items() if any(v.values())}


# ------------------------------------------------------------------ P2
def select_native(rows, excluded):
    t = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r["kernel"] not in excluded:
            t[(r["precision"], r["kernel"], r["packing"])].append(_f(r["t_total_s"]))
    best = {}
    for (prec, kern, pack), v in t.items():
        med = statistics.median(v)
        if prec not in best or med < best[prec]["median_s"]:
            best[prec] = {"kernel": kern, "packing": pack, "median_s": med, "runs": len(v)}
    return best


# ------------------------------------------------------------------ P3
def classes_agree(rows, mid):
    """Per back-end: do the five classes agree within run-to-run noise at size mid?

    For every moduli setting: the spread of the class medians, max/min - 1, must not
    exceed the largest run-to-run spread of one class, max/min - 1. All settings must agree."""
    runs = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r["n"] == str(mid) and r["run"] not in ("", "-1"):
            runs[(r["backend"], r["moduli"], r["class"])].append(_f(r["t_total_s"]))
    res = {}
    for b in sorted({k[0] for k in runs}):
        ok = True
        for mods in sorted({k[1] for k in runs if k[0] == b}):
            cl = {k[2]: v for k, v in runs.items() if k[0] == b and k[1] == mods}
            if len(cl) < 5:
                ok = False
                continue
            meds = [statistics.median(v) for v in cl.values()]
            noise = max(max(v) / min(v) - 1 for v in cl.values())
            ok &= max(meds) / min(meds) - 1 <= noise
        res[b] = ok
    return res


def best_split(rows, mid):
    """The IME share (or "dynamic") with the smallest median total time at size mid,
    summed over the moduli settings measured."""
    t = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("status") == "ok" and r["n"] == str(mid) and r["run"] not in ("", "-1"):
            key = "dynamic" if r["schedule"] == "dynamic" else r["ime_share"]
            t[key][r["moduli"]].append(_f(r["t_total_s"]))
    if not t:
        return None
    score = {k: sum(statistics.median(v) for v in d.values()) for k, d in t.items()}
    return min(score, key=score.get)


# ------------------------------------------------------------------ P6
STAGE_COLS = ["t_total_s", "t_shift_s", "t_convert_s", "t_products_s", "t_layout_s", "t_pack_s", "t_kernel_s",
              "t_execute_s", "t_reduce_s", "t_reconstruct_s", "t_check_s"]


def stage_medians(rows):
    g = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok" and r["run"] not in ("", "-1"):
            split = (r.get("schedule") or "") + (":" + r["ime_share"] if r.get("ime_share") else "")
            g[(r["backend"], r["stages"], r["class"], r["n"], r["moduli"], split)].append(r)
    out = []
    for (b, s, cls, n, mods, split), v in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][5], kv[0][2], int(kv[0][3]),
                                                                           int(kv[0][4]))):
        rec = {"backend": b, "split": split, "ime_as_rvv": v[0].get("ime_as_rvv", ""), "stages": s, "class": cls,
               "n": n, "moduli": mods, "runs": len(v),
               "rvv_kernel": v[0]["rvv_kernel"], "ime_kernel": v[0]["ime_kernel"],
               "digests": len({x["digest"] for x in v})}
        for col in STAGE_COLS:
            vals = [_f(x[col]) for x in v]
            vals = [x for x in vals if not math.isnan(x)]
            rec[col[:-2] + "_median_s"] = statistics.median(vals) if vals else ""
        tot = [_f(x["t_total_s"]) for x in v]
        rec["t_total_min_s"], rec["t_total_max_s"] = min(tot), max(tot)
        out.append(rec)
    return out


def performance_summary(raw, clean, state):
    raw, clean = Path(raw), Path(clean)
    notes = []
    p2 = []
    for name in ("p2_tuning.csv", "p2_native.csv"):
        p2 += [dict(r, source=name) for r in _read(raw / name)]
    g = defaultdict(list)
    for r in p2:
        if r["status"] == "ok":
            g[(r["source"], r["precision"], r["kernel"], r["tile"], r["lmul"], r["unroll"], r["packing"],
               r["threads"], r["n"])].append(r)
    nat = []
    for k, v in sorted(g.items()):
        t = [_f(x["t_total_s"]) for x in v]
        nat.append({"source": k[0], "precision": k[1], "kernel": k[2], "tile": k[3], "lmul": k[4], "unroll": k[5],
                    "packing": k[6], "threads": k[7], "n": k[8], "runs": len(v), "t_total_median_s": statistics.median(t),
                    "gflops_median": 2 * int(k[8]) ** 3 / statistics.median(t) * 1e-9,
                    "t_pack_median_s": statistics.median(_f(x["t_pack_sum_s"]) for x in v),
                    "t_kernel_median_s": statistics.median(_f(x["t_kernel_sum_s"]) for x in v)})
    if nat:
        _write(clean / "p2_native_summary.csv", nat, list(nat[0]))
    notes.append(f"{len(nat)} native rows")

    sm = []
    for name, tag in (("p3_timing.csv", "P3"), ("p4_split.csv", "P4"), ("p5_final.csv", "P5")):
        for r in stage_medians(_read(raw / name)):
            r["stage"] = tag
            sm.append(r)
    if sm:
        cols = ["stage"] + [c for c in sm[0] if c != "stage"]
        _write(clean / "scheme2_stage_medians.csv", sm, cols)
        # the same input and moduli must give the same bits on every back-end and run
        by = defaultdict(set)
        for name in ("p3_timing.csv", "p4_split.csv", "p5_final.csv"):
            for r in _read(raw / name):
                if r.get("status") == "ok":
                    by[(r["class"], r["n"], r["moduli"])].add(r["digest"])
        bad = [k for k, v in by.items() if len(v) != 1]
        write = [{"class": k[0], "n": k[1], "moduli": k[2], "distinct_digests": len(by[k])} for k in sorted(by)]
        _write(clean / "scheme2_bit_identity.csv", write, ["class", "n", "moduli", "distinct_digests"])
        notes.append(f"{len(sm)} Scheme II rows; results bit-identical across back-ends and runs: "
                     f"{'yes' if not bad else f'NO ({len(bad)} configurations)'}")

    fails = []
    for p in sorted(raw.glob("*.csv")):
        for r in _read(p):
            st = r.get("status", "")
            if st and st not in ("ok", "pass", "identical"):
                fails.append({"file": p.name, "what": ";".join(f"{k}={r[k]}" for k in list(r)[:12]), "status": st})
    _write(clean / "failures.csv", fails, ["file", "what", "status"])
    notes.append(f"{len(fails)} failure rows")

    try:
        import perf_model
        if sm:
            fit = perf_model.fit_and_predict([r for r in sm if r["stage"] == "P3"], clean)
            notes.append(fit)
    except ImportError as e:
        notes.append(f"model fit skipped ({e}); run --only P6 on a machine with numpy")
    (clean / "p6_notes.json").write_text(json.dumps({"notes": notes, "excluded_backends": state.get("excluded_backends"),
                                                      "excluded_native": state.get("excluded_native")}, indent=1))
    return "; ".join(notes)


def _read(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []
