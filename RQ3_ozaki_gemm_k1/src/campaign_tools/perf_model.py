"""Performance model of Ozaki Scheme II (stage P6, figure 6).

Each stage time is modelled by the operation counts of the algorithm for a square
product (m = k = n) with N moduli; one model per back-end:

  shift          a1 n^2                      (one pass over A and B)
  convert        a2 N n^2 + b2 n^2           (one residue per modulus and entry)
  products       a3 N n^3 + b3 N n^2         (N INT8 GEMMs, with their packing)
  reduce         a4 N n^2                    (one reduction per modulus and entry of C)
  reconstruct    a5 N^2 n^2 + b5 N n^2 + c5 n^2   (Garner O(N^2), Horner O(N), rounding)

The coefficients are fitted by least squares on the relative error (each row is
divided by its measured time), so small and large sizes weigh the same. The total
prediction is the sum of the stage predictions. Written: clean/model_fit.json
(coefficients, relative errors per stage) and clean/model_predictions.csv.
"""
import csv
import json
from pathlib import Path

import numpy as np

FEATURES = {
    "t_shift_median_s": lambda n, N: [n * n],
    "t_convert_median_s": lambda n, N: [N * n * n, n * n],
    "t_products_median_s": lambda n, N: [N * n ** 3, N * n * n],
    "t_reduce_median_s": lambda n, N: [N * n * n],
    "t_reconstruct_median_s": lambda n, N: [N * N * n * n, N * n * n, n * n],
}


def _fit(rows, col):
    X = np.array([FEATURES[col](float(r["n"]), float(r["moduli"])) for r in rows])
    y = np.array([float(r[col]) for r in rows])
    keep = y > 0
    X, y = X[keep], y[keep]
    if len(y) < X.shape[1]:
        return None
    coef, *_ = np.linalg.lstsq(X / y[:, None], np.ones_like(y), rcond=None)
    rel = X @ coef / y - 1
    return coef, float(np.max(np.abs(rel))), float(np.median(np.abs(rel)))


def predict(fit, n, N):
    return sum(float(np.dot(FEATURES[col](float(n), float(N)), np.array(c["coef"])))
               for col, c in fit["stages"].items())


def fit_and_predict(rows, clean):
    clean = Path(clean)
    out, preds = {}, []
    for b in sorted({r["backend"] for r in rows}):
        rb = [r for r in rows if r["backend"] == b]
        stages = {}
        for col in FEATURES:
            f = _fit(rb, col)
            if f:
                stages[col] = {"coef": [float(x) for x in f[0]], "max_rel_err": f[1], "median_rel_err": f[2]}
        if len(stages) < len(FEATURES):
            continue
        fit = {"stages": stages}
        tot = [(predict(fit, r["n"], r["moduli"]), float(r["t_total_median_s"]), r) for r in rb]
        rel = [p / m - 1 for p, m, _ in tot]
        fit["total_max_rel_err"] = max(abs(x) for x in rel)
        fit["total_median_rel_err"] = float(np.median(np.abs(rel)))
        fit["rows"] = len(rb)
        out[b] = fit
        for p, m, r in tot:
            preds.append({"backend": b, "class": r["class"], "n": r["n"], "moduli": r["moduli"],
                          "measured_s": m, "predicted_s": p})
    (clean / "model_fit.json").write_text(json.dumps(out, indent=1))
    with open(clean / "model_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "class", "n", "moduli", "measured_s", "predicted_s"])
        w.writeheader()
        w.writerows(preds)
    return "model: " + ", ".join(f"{b} total median rel. error {v['total_median_rel_err']:.1%}"
                                 for b, v in out.items()) if out else "model: not enough data"
