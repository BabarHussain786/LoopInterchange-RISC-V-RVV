#!/usr/bin/env python3
"""Accuracy on the boards = accuracy on the PC, checked bit for bit (added 2026-12-10).

Every Ozaki-II timing run on a board (oz2_time) stores a digest of its result C.
This script collects each distinct input of the given board campaigns (class,
seed, size, moduli, FP64 or double-double output), computes the same product
once on the PC with the scalar C reference (oz2_time --backend ref --stages
scalar), and checks that every board run, in every engine mix, has the PC's
digest. Equal digests = identical result bits, so the PC accuracy results
(exp02, MPFR) hold unchanged for the board runs.

Usage (PC, after './ozbench host build'):
  python3 compare_digests.py --oz2-time ~/research/ozaki_gemm/work/host/build_tree/src/build/host/oz2_time \
      --out digest_check.csv <campaign folder> [<campaign folder> ...]
Exit code 0 only if every board digest equals the PC digest.
The double-double references at n = 2048 take long on the PC (scalar code):
--output fp64 or --output dd checks one part at a time.
"""
import argparse, csv, glob, os, subprocess, sys, tempfile
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--oz2-time", required=True, help="PC (host) oz2_time binary")
ap.add_argument("--out", default="digest_check.csv")
ap.add_argument("--max-n", type=int, default=4096, help="skip sizes above this")
ap.add_argument("--output", choices=["all", "fp64", "dd"], default="all", help="check only this output type")
ap.add_argument("campaigns", nargs="+")
a = ap.parse_args()

# key -> {(campaign, experiment, setting): set(digests)}
runs = defaultdict(lambda: defaultdict(set))
for camp in a.campaigns:
    board = os.path.basename(os.path.normpath(camp))
    for f in sorted(glob.glob(os.path.join(camp, "exp*", "raw", "*.b*.csv"))):
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            need = {"digest", "moduli", "m", "n", "k", "class", "param", "seed", "status"}
            if not rd.fieldnames or not need <= set(rd.fieldnames):
                continue
            for r in rd:
                if r.get("status") != "ok" or not r.get("digest"):
                    continue
                if not (r["m"] == r["n"] == r["k"]):
                    continue
                if int(r["n"]) > a.max_n:
                    continue
                if a.output != "all" and (r.get("output") or "fp64") != a.output:
                    continue
                key = (r["class"], r["param"], r["seed"], int(r["n"]), int(r["moduli"]), r.get("output") or "fp64")
                setting = os.path.basename(f).split(".b")[0]
                runs[key][(board, f.split(os.sep)[-3], setting)].add(r["digest"])

if not runs:
    sys.exit("no Ozaki-II runs with digests found in " + ", ".join(a.campaigns))

rows, bad = [], 0
with tempfile.TemporaryDirectory() as td:
    for key in sorted(runs, key=lambda k: (k[5], k[3], k[4], k[0])):
        cls, param, seed, n, mod, out = key
        tmp = os.path.join(td, "ref.csv")
        cmd = [a.oz2_time, "--classes", cls, "--sizes", str(n), "--moduli", str(mod), "--seed", seed,
               "--warmup", "0", "--reps", "1", "--out", tmp, "--backend", "ref", "--stages", "scalar"]
        if out == "dd":
            cmd.append("--dd")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        with open(tmp, newline="") as fh:
            ref = [r for r in csv.DictReader(fh)]
        assert len(ref) == 1 and ref[0]["status"] == "ok", ref
        pc = ref[0]["digest"]
        for (board, exp, setting), ds in sorted(runs[key].items()):
            ok = ds == {pc}
            bad += not ok
            rows.append(dict(board=board, experiment=exp, setting=setting, cls=cls, seed=seed, n=n, moduli=mod,
                             output=out, pc_digest=pc, board_digests=" ".join(sorted(ds)),
                             verdict="identical" if ok else "DIFFERENT"))
        print(f"{out:4s} n={n:5d} m={mod:2d} {cls:13s} PC {pc}: "
              f"{sum(1 for v in runs[key].values() if v == {pc})}/{len(runs[key])} board settings identical", flush=True)

with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} board settings checked, {len(rows) - bad} identical to the PC, {bad} different -> {a.out}")
sys.exit(1 if bad else 0)
