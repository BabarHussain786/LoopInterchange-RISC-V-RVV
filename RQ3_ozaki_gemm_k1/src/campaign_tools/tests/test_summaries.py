#!/usr/bin/env python3
"""Unit tests of the S9 summaries and the performance model (standard unittest).

    python3 campaign_tools/tests/test_summaries.py
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summaries  # noqa: E402


def acc_row(method, mods, cls, n, seed, ms, nr, status="ok"):
    return {"method": method, "moduli": str(mods) if mods else "", "int8_products": str(mods) if mods else "",
            "class": cls, "param": "0", "n": str(n), "seed": str(seed), "max_rel": "0", "max_scaled": repr(ms),
            "max_scaled_zero": "0", "norm_rel": repr(nr), "nonfinite": "0", "zero_entries": "2", "t_s": "0",
            "status": status}


class Accuracy(unittest.TestCase):
    def test_targets(self):
        n = 64
        g64, g32 = summaries.gamma(n, 2.0 ** -53), summaries.gamma(n + 2, 2.0 ** -24)
        r = acc_row("ozaki2", 14, "uniform", n, 1, g64, 1e-17)
        self.assertEqual(summaries.targets_met(r, 1e-16), (True, True))       # on the bound: met
        r = acc_row("ozaki2", 14, "uniform", n, 1, g64 * 1.0000001, 1e-17)
        self.assertEqual(summaries.targets_met(r, 1e-16), (True, False))      # above the FP64 bound
        r = acc_row("ozaki2", 14, "uniform", n, 1, 1e-17, 2e-16)
        self.assertEqual(summaries.targets_met(r, 1e-16), (True, False))      # normwise worse than native
        r = acc_row("ozaki2", 8, "uniform", n, 1, g32 * 1.01, 1)
        self.assertEqual(summaries.targets_met(r, 1e-16), (False, False))
        r = acc_row("ozaki2", 14, "uniform", n, 1, 1e-20, 1e-20, status="int64_mismatch")
        self.assertEqual(summaries.targets_met(r, 1e-16), (False, False))     # a failed run never counts

    def test_selection_needs_all_larger_settings(self):
        rows = []
        for seed in (1, 2):
            rows.append(acc_row("native_fp64", None, "uniform", 64, seed, 1e-16, 1e-16))
            rows.append(acc_row("native_fp32", None, "uniform", 64, seed, 1e-7, 1e-7))
            # 12 passes FP64 by luck for both seeds, 13 fails one seed, 14 and 16 pass
            rows.append(acc_row("ozaki2", 12, "uniform", 64, seed, 1e-17, 1e-17))
            rows.append(acc_row("ozaki2", 13, "uniform", 64, seed, 1e-17 if seed == 1 else 1e-10, 1e-17))
            rows.append(acc_row("ozaki2", 14, "uniform", 64, seed, 1e-17, 1e-17))
            rows.append(acc_row("ozaki2", 16, "uniform", 64, seed, 1e-17, 1e-17))
        with tempfile.TemporaryDirectory() as d:
            summaries.accuracy_summary(rows, d)
            sel = summaries._read(Path(d) / "settings_selected.csv")
        fp64 = [r for r in sel if r["target"] == "fp64" and r["n"] == "64"][0]
        self.assertEqual(fp64["moduli"], "14")      # not 12: 13 fails, so 12 is not a safe choice
        self.assertEqual(summaries.chosen_settings(sel), {"uniform": {"fp32": 12, "fp64": 14}})


def t_row(backend, cls, n, mods, run, t, status="ok", **kw):
    r = {"backend": backend, "stages": "rvv", "class": cls, "n": str(n), "moduli": str(mods), "run": str(run),
         "t_total_s": repr(t), "status": status, "rvv_kernel": "", "ime_kernel": "", "digest": "d",
         "schedule": "", "ime_share": "", "ime_as_rvv": ""}
    r.update(kw)
    return r


class Timing(unittest.TestCase):
    def test_classes_agree(self):
        rows = [t_row("rvv", c, 512, 14, k, 1.0 + 0.02 * k) for c in summaries_classes() for k in range(3)]
        self.assertEqual(summaries.classes_agree(rows, 512), {"rvv": True})
        rows += [t_row("ime", c, 512, 14, k, (2.0 if c == "outliers" else 1.0) + 0.01 * k)
                 for c in summaries_classes() for k in range(3)]
        self.assertEqual(summaries.classes_agree(rows, 512), {"rvv": True, "ime": False})

    def test_best_split(self):
        rows = []
        for sh, t in (("0", 3.0), ("0.5", 1.5), ("1", 2.0)):
            rows += [t_row("hetero", "uniform", 512, 15, k, t, schedule="static", ime_share=sh) for k in range(3)]
        rows += [t_row("hetero", "uniform", 512, 15, k, 1.7, schedule="dynamic") for k in range(3)]
        self.assertEqual(summaries.best_split(rows, 512), "0.5")

    def test_select_native(self):
        rows = [{"precision": "fp64", "kernel": k, "packing": p, "t_total_s": repr(t), "status": s}
                for k, p, t, s in (("a", "rq2", 2.0, "ok"), ("b", "once", 1.0, "ok"), ("c", "rq2", 0.5, "crashed"),
                                   ("d", "rq2", 0.7, "ok"))]
        self.assertEqual(summaries.select_native(rows, {"d"})["fp64"]["kernel"], "b")


def summaries_classes():
    return ["uniform", "gaussian", "outliers", "cancellation", "wide_exponent"]


class Model(unittest.TestCase):
    def test_recovers_exact_model(self):
        try:
            import perf_model
        except ImportError:
            self.skipTest("numpy not installed")
        coef = {"t_shift_median_s": [1e-9], "t_convert_median_s": [2e-9, 3e-9], "t_products_median_s": [4e-11, 5e-9],
                "t_reduce_median_s": [6e-10], "t_reconstruct_median_s": [7e-10, 8e-10, 9e-10]}
        rows = []
        for n in (128, 256, 512, 1024):
            for N in (8, 12, 14, 16, 20):
                r = {"backend": "rvv", "class": "uniform", "n": str(n), "moduli": str(N)}
                tot = 0
                for col, c in coef.items():
                    v = sum(a * b for a, b in zip(perf_model.FEATURES[col](n, N), c))
                    r[col] = repr(v)
                    tot += v
                r["t_total_median_s"] = repr(tot)
                rows.append(r)
        with tempfile.TemporaryDirectory() as d:
            perf_model.fit_and_predict(rows, d)
            import json
            fit = json.loads((Path(d) / "model_fit.json").read_text())["rvv"]
        self.assertLess(fit["total_max_rel_err"], 1e-9)
        for col, c in coef.items():
            for a, b in zip(fit["stages"][col]["coef"], c):
                self.assertTrue(math.isclose(a, b, rel_tol=1e-6), (col, a, b))


if __name__ == "__main__":
    unittest.main(verbosity=2)
