#!/usr/bin/env python3
"""One command per machine: the Ozaki-II GEMM campaigns (roadmap Section 4).

    python3 campaign_tools/run_campaign.py --machine host            accuracy, A0-A3
    python3 campaign_tools/run_campaign.py --machine k1 \\
            --accuracy-campaign <host campaign folder>                     performance, P0-P6
    python3 campaign_tools/run_campaign.py --resume <campaign folder>

Run it inside tmux or with nohup and record the governor and pinning (P0 does).

Accuracy campaign (host)
  A0 preflight     machine, compiler, MPFR/GMP; SHA-256 of every code file; build; new folder
  A1 exactness     test_oz2 (every INT8 product vs INT64, every CRT reconstruction vs GMP),
     gate          test_reference, test_oz2_crosscheck, and the digest gate. Any failure
                   stops this campaign (A2 and A3 are not run)
  A2 accuracy      oz2_accuracy: Scheme II x moduli settings x 5 classes x sizes x seeds,
     sweep         error against MPFR, native FP64 and FP32 error (resumable)
  A3 summary       clean error tables; per class and size, the smallest number of moduli
                   that reaches the FP32-level and the FP64-level target (requirements §2)

Performance campaign (K1)
  P0 preflight     CPU, governor, frequency, kernel, compiler, free memory; build; new folder
  P1 bit-equality  oz2_gate for every back-end (ref, RVV, IME) x stage set (scalar, RVV)
     gate          against the host digests; test_s6, test_oz2_rvv, s5_sweep --check.
                   A failing back-end is excluded from P3-P5 and listed
  P2 native        s5_sweep: all 64 kernels x both packings at the tuning size (1 thread);
     baselines     the best FP64 and FP32 configuration then at all sizes, 1 and T threads
  P3 single        oz2_time per back-end (RVV-only, IME-only) x moduli settings x sizes,
     back-end      2 warm-ups + 7 timed runs, stage breakdown. All 5 classes at the mid
                   size first; the other sizes use one class only if the classes agree
                   within run-to-run noise, else all 5
  P4 heterogeneous S8 split sweep: share of the products given to the IME workers
                   0, 1/8, ..., 1 (0 = RVV workers only, 1 = IME workers only) and the
                   dynamic schedule; the best split is used in P5
  P5 final         the settings chosen in A3 (FP32 and FP64 level) end to end, all sizes,
                   RVV-only, IME-only and heterogeneous (best split of P4)
  P6 summary       clean tables, performance-model fit (needs numpy), failure list,
                   MANIFEST rows, campaign summary

A failed stage is recorded and the next stage still runs (except after a failed A1).
Every program writes each run to disk at once; --resume continues where it stopped.

Output: <datasets>/accuracy_host/<id>/ or <datasets>/performance_k1/<id>/ with raw/, clean/,
metadata/; the id is "<UTC time>_<process id>"; a folder is never reused. <datasets>
defaults to ../results next to src.

--qemu (development host only): the K1 campaign with the RISC-V build under QEMU
(VLEN 256), into <datasets>/performance_qemu_dryrun/; timings there are not results.
--quick: small sizes and few runs, for a dry run of the whole chain.

Standard library only, except P6's model fit (numpy).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # src
sys.path.insert(0, str(HERE))
import summaries  # noqa: E402

ACC_STAGES = [("A0", "preflight"), ("A1", "exactness gate"), ("A2", "accuracy sweep"),
              ("A3", "summary")]
PERF_STAGES = [("P0", "preflight"), ("P1", "bit-equality gate"), ("P2", "native baselines"),
               ("P3", "single-back-end timing"), ("P4", "heterogeneous split sweep"),
               ("P5", "final comparison"), ("P6", "summary")]
MANIFEST_COLS = ["figure", "dataset_folder", "status", "clean_exports", "raw_exports",
                 "metadata_exports", "notes"]
FIGURES = {  # figure folder -> (campaign kind, stages it uses)
    "fig02_accuracy_vs_products": ("accuracy", "A2"),
    "fig03_native_baselines": ("performance", "P2"),
    "fig04_time_breakdown": ("performance", "P3"),
    "fig05_accuracy_vs_time_pareto": ("both", "A2 + P3"),
    "fig06_size_breakeven_model": ("performance", "P3, P5"),
    "fig07_heterogeneous_split": ("performance", "P4, P5"),
    "fig08_validation_summary": ("both", "A1, P1"),
}
DEFAULT_MODULI = "6,8,10,12,13,14,15,16,18,20"     # about 10 settings (roadmap A2, P3)
CODE_SUFFIXES = {".c", ".h", ".py", ".md", ".sh", ".mk", ".txt"}
QEMU = ["qemu-riscv64", "-cpu", "rv64,v=true,vext_spec=v1.0,vlen=256"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_atomic(path, text):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def make_vars():
    """Variant folder of the S6 build (Makefile defaults unless set in the environment)."""
    rvv = os.environ.get("S6_RVV_KERNEL", "igemm_kernel_8x4_zvl256b_lmulmf8_unroll2")
    ime = os.environ.get("S6_IME_KERNEL", "ime_kernel_8x4_zvl256b_lmul1_unroll1")
    return f"s6/{rvv}__{ime}", rvv, ime


class Campaign:
    def __init__(self, folder, args, kind):
        self.dir = Path(folder)
        self.kind = kind
        self.raw, self.clean, self.meta = self.dir / "raw", self.dir / "clean", self.dir / "metadata"
        self.logs = self.meta / "logs"
        for d in (self.raw, self.clean, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        self.state_path = self.meta / "stages.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {"campaign_id": self.dir.name, "kind": kind, "created_utc": now(),
                          "options": {k: v for k, v in vars(args).items() if k != "resume"},
                          "stages": {}}
            self.save()
        self.opt = self.state["options"]

    def save(self):
        write_atomic(self.state_path, json.dumps(self.state, indent=1))

    def run(self, cmd, log, stdout_path=None, env=None):
        """Runs cmd in src; stderr (and stdout unless captured) to metadata/logs/."""
        with open(self.logs / f"{log}.log", "a") as lf:
            lf.write(f"\n# {now()}  {' '.join(map(str, cmd))}\n")
            lf.flush()
            out = open(stdout_path, "w") if stdout_path else lf
            try:
                rc = subprocess.run([str(c) for c in cmd], stdout=out, stderr=lf, cwd=ROOT,
                                    env={**os.environ, **(env or {})}).returncode
            except OSError as e:
                lf.write(f"cannot run: {e}\n")
                rc = 127
            finally:
                if stdout_path:
                    out.close()
        return rc

    def stage(self, sid, name, fn):
        prev = self.state["stages"].get(sid, {})
        if prev.get("status") in ("DONE", "SKIPPED"):
            print(f"[{sid}] {name}: {prev['status']} earlier, not repeated", flush=True)
            return prev["status"]
        print(f"[{sid}] {name} ...", flush=True)
        started = now()
        try:
            status, detail = fn()
        except Exception as e:                       # a failed stage must not stop the campaign
            status, detail = "FAIL", f"{type(e).__name__}: {e}"
        self.state["stages"][sid] = {"name": name, "status": status, "detail": detail,
                                     "started_utc": started, "finished_utc": now()}
        self.save()
        print(f"[{sid}] {name}: {status} -- {detail}", flush=True)
        return status


# ------------------------------------------------------------- helpers
def code_manifest(path):
    lines = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if (p.is_file() and (p.suffix in CODE_SUFFIXES or p.name == "Makefile")
                and rel.parts[0] not in ("build", "verification_logs") and "__pycache__" not in rel.parts):
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    path.write_text("\n".join(lines) + "\n")
    return len(lines)


def cmd_out(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def machine_info():
    info = {"utc": now(), "uname": " ".join(platform.uname()), "python": sys.version.split()[0],
            "nproc": os.cpu_count(), "cc": cmd_out([os.environ.get("CC", "cc"), "--version"]).split("\n")[0],
            "free_disk_bytes": shutil.disk_usage(ROOT).free}
    mem = read_text("/proc/meminfo").split("\n")
    info["meminfo"] = {l.split(":")[0]: l.split(":")[1].strip() for l in mem if ":" in l
                       and l.split(":")[0] in ("MemTotal", "MemAvailable")}
    cpus = {}
    for c in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        cpus[c.name] = {"governor": read_text(c / "cpufreq/scaling_governor"),
                        "cur_khz": read_text(c / "cpufreq/scaling_cur_freq"),
                        "max_khz": read_text(c / "cpufreq/scaling_max_freq")}
    info["cpus"] = cpus
    cpuinfo = read_text("/proc/cpuinfo")
    info["cpuinfo_isa"] = sorted({l.split(":", 1)[1].strip() for l in cpuinfo.split("\n")
                                  if l.startswith("isa")})
    info["cpuinfo_model"] = sorted({l.split(":", 1)[1].strip() for l in cpuinfo.split("\n")
                                    if l.startswith(("model name", "uarch"))})
    return info


def read_csv(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


# --------------------------------------------------- accuracy campaign
def acc_A0(c):
    info = machine_info()
    info["code_files"] = code_manifest(c.meta / "code_sha256.txt")
    rc = c.run(["make", "-s", "all", "s9-host"], "A0_build")
    info["build_rc"] = rc
    write_atomic(c.meta / "preflight.json", json.dumps(info, indent=1))
    return ("DONE" if rc == 0 else "FAIL"), f"build rc={rc}, {info['code_files']} code files hashed"


def acc_A1(c):
    rows, ok = [], True
    for t in ("test_harness", "test_inputs", "test_reference", "test_oz2", "test_oz2_crosscheck"):
        out = c.raw / f"a1_{t}.txt"
        rc = c.run([f"build/host/{t}"], "A1_gate", stdout_path=out)
        rows.append({"check": t, "status": "pass" if rc == 0 else "fail", "detail": f"rc={rc}"})
        ok &= rc == 0
    out = c.raw / "a1_oz2_gate.txt"
    rc = c.run(["build/host/oz2_gate", "--backend", "ref", "--stages", "scalar"], "A1_gate", stdout_path=out)
    same = rc == 0 and out.read_text() == (ROOT / "reference_digests/oz2_digest.txt").read_text()
    rows.append({"check": "oz2_gate ref/scalar vs reference_digests", "status": "pass" if same else "fail",
                 "detail": f"rc={rc}"})
    ok &= same
    with open(c.raw / "a1_gate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "status", "detail"])
        w.writeheader()
        w.writerows(rows)
    c.state["gate_failed"] = not ok
    c.save()
    return ("DONE" if ok else "FAIL"), f"{sum(r['status'] == 'pass' for r in rows)}/{len(rows)} checks pass"


def acc_A2(c):
    if c.state.get("gate_failed"):
        return "SKIPPED", "A1 exactness gate failed: campaign stopped"
    o = c.opt
    rc = c.run(["build/host/oz2_accuracy", "--sizes", o["sizes"], "--seeds", str(o["seeds"]),
                "--moduli", o["moduli"], "--classes", o["classes"],
                "--out", c.raw / "a2_accuracy.csv", "--resume", "--meta", c.meta / "a2_environment.jsonl"],
               "A2_accuracy")
    rows = read_csv(c.raw / "a2_accuracy.csv")
    return ("DONE" if rc == 0 else "FAIL"), f"rc={rc}, {len(rows)} rows"


def acc_A3(c):
    if c.state.get("gate_failed"):
        return "SKIPPED", "A1 exactness gate failed: campaign stopped"
    rows = read_csv(c.raw / "a2_accuracy.csv")
    if not rows:
        return "FAIL", "no A2 data"
    n_sum, n_sel = summaries.accuracy_summary(rows, c.clean)
    manifest(c, ["fig02_accuracy_vs_products", "fig05_accuracy_vs_time_pareto", "fig08_validation_summary"])
    summary_md(c)
    return "DONE", f"{n_sum} summary rows, {n_sel} selected settings"


# ------------------------------------------------ performance campaign
class Prog:
    """Paths of the RISC-V programs: native on the K1, or the cross build under QEMU."""
    def __init__(self, qemu):
        vdir, self.rvv_kernel, self.ime_kernel = make_vars()
        b = "build/rvv" if qemu else "build/k1"
        self.prefix = QEMU if qemu else []
        self.gate = self.prefix + [f"{b}/{vdir}/oz2_gate"]
        self.time = self.prefix + [f"{b}/{vdir}/oz2_time"]
        self.test_s6 = self.prefix + [f"{b}/{vdir}/test_s6"]
        self.s5 = self.prefix + [f"{b}/s5/s5_sweep"]
        self.test_rvv = self.prefix + [f"{b}/test_oz2_rvv"]
        self.test_s8 = self.prefix + [f"{b}/{vdir}/test_s8"]
        # heterogeneous options: on the K1 4 IME + 4 RVV workers, pinned; under QEMU a
        # scheduling dry run (1 + 1 workers, "IME" workers use RVV, no pinning)
        self.hetero = (["--ime-workers", "1", "--rvv-workers", "1", "--ime-as-rvv"] if qemu
                       else ["--ime-workers", "4", "--rvv-workers", "4"])


def perf_P0(c):
    info = machine_info()
    info["code_files"] = code_manifest(c.meta / "code_sha256.txt")
    if c.opt["qemu"]:
        targets = ["rvv", "s5-rvv", "s6-rvv", "s8-rvv", "s9-rvv"]
    else:
        targets = ["s9-k1", "s8-k1"]
    rc = c.run(["make", "-s"] + targets, "P0_build")
    info["build_rc"], info["make_targets"] = rc, targets
    info["qemu_dry_run"] = c.opt["qemu"]
    info["s6_kernels"] = make_vars()[1:]
    write_atomic(c.meta / "preflight.json", json.dumps(info, indent=1))
    govs = sorted({v["governor"] for v in info["cpus"].values() if v["governor"]})
    return ("DONE" if rc == 0 else "FAIL"), f"build rc={rc}; governors {govs or 'unknown'}"


def perf_P1(c):
    p = Prog(c.opt["qemu"])
    ref = (ROOT / "reference_digests/oz2_digest.txt").read_text()
    rows, excluded = [], []
    for backend in ("ref", "rvv", "ime", "hetero"):
        ok_any = False
        for stages in ("scalar", "rvv"):
            out = c.raw / f"p1_gate_{backend}_{stages}.txt"
            extra = p.hetero if backend == "hetero" else []
            rc = c.run(p.gate + ["--backend", backend, "--stages", stages] + extra, "P1_gate", stdout_path=out)
            status = ("identical" if rc == 0 and out.read_text() == ref
                      else "unavailable" if rc == 3 else "different")
            rows.append({"check": f"oz2_gate {backend}/{stages}", "status": status, "detail": f"rc={rc}"})
            ok_any |= status == "identical" and stages == "rvv"
        if backend != "ref" and not ok_any:
            excluded.append(backend)
    out = c.raw / "p1_gate_hetero_dynamic.txt"
    rc = c.run(p.gate + ["--backend", "hetero", "--stages", "rvv", "--dynamic"] + p.hetero, "P1_gate", stdout_path=out)
    st = "identical" if rc == 0 and out.read_text() == ref else "unavailable" if rc == 3 else "different"
    rows.append({"check": "oz2_gate hetero/rvv dynamic", "status": st, "detail": f"rc={rc}"})
    if st != "identical" and "hetero" not in excluded:
        excluded.append("hetero")
    for name, cmd in (("test_s6", p.test_s6), ("test_s8", p.test_s8), ("test_oz2_rvv", p.test_rvv),
                      ("s5_sweep --check", p.s5 + ["--check"])):
        out = c.raw / f"p1_{name.split()[0]}.txt"
        rc = c.run(cmd, "P1_gate", stdout_path=out)
        rows.append({"check": name, "status": "pass" if rc == 0 else "fail", "detail": f"rc={rc}"})
    failed_native = [l.split()[1] for l in read_text(c.raw / "p1_s5_sweep.txt").split("\n") if l.startswith("FAIL ")]
    with open(c.raw / "p1_gate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "status", "detail"])
        w.writeheader()
        w.writerows(rows)
    c.state["excluded_backends"] = excluded
    c.state["excluded_native"] = failed_native
    c.save()
    return "DONE", (f"excluded back-ends: {excluded or 'none'}; native kernels failing --check: "
                    f"{failed_native or 'none'}")


def perf_P2(c):
    p, o = Prog(c.opt["qemu"]), c.opt
    tune = c.raw / "p2_tuning.csv"
    rc1 = c.run(p.s5 + ["--time", "--sizes", str(o["tune_size"]), "--threads", "1", "--packing", "both",
                        "--warmup", str(o["warmup"]), "--reps", str(o["reps"]), "--out", tune, "--resume",
                        "--meta", c.meta / "p2_environment.jsonl"], "P2_native")
    best = summaries.select_native(read_csv(tune), set(c.state.get("excluded_native", [])))
    write_atomic(c.clean / "p2_selected.json", json.dumps(best, indent=1))
    rcs = [rc1]
    for prec, sel in best.items():
        for threads in sorted({1, o["threads"]}):
            rcs.append(c.run(p.s5 + ["--time", "--prec", prec, "--filter", sel["kernel"], "--sizes", o["sizes"],
                                     "--threads", str(threads), "--packing", sel["packing"],
                                     "--warmup", str(o["warmup"]), "--reps", str(o["reps"]),
                                     "--out", c.raw / "p2_native.csv", "--resume"], "P2_native"))
    ok = all(r == 0 for r in rcs) and len(best) == 2
    return ("DONE" if ok else "FAIL"), f"selected {', '.join(f'{k}: {v['kernel']} ({v['packing']})' for k, v in best.items())}"


def p3_args(o, backend):
    a = ["--backend", backend, "--stages", "rvv", "--warmup", str(o["warmup"]), "--reps", str(o["reps"]),
         "--moduli", o["moduli"]]
    if o["mem_mb"]:
        a += ["--mem-mb", str(o["mem_mb"])]
    if backend == "rvv":
        a += ["--cpu", str(o["cpu_rvv"])]
    if backend == "hetero":
        a[1] = "hetero"
    return a


def perf_P3(c):
    p, o = Prog(c.opt["qemu"]), c.opt
    backends = [b for b in ("rvv", "ime") if b not in c.state.get("excluded_backends", [])]
    if not backends:
        return "FAIL", "no back-end passed P1"
    sizes = [int(s) for s in o["sizes"].split(",")]
    mid = sizes[len(sizes) // 2]
    out = c.raw / "p3_timing.csv"
    rcs = []
    for b in backends:   # step 1: all classes at the mid size
        rcs.append(c.run(p.time + p3_args(o, b) + ["--sizes", str(mid), "--classes", "all", "--out", out, "--resume",
                                                   "--meta", c.meta / "p3_environment.jsonl"], "P3_timing"))
    agree = summaries.classes_agree(read_csv(out), mid)
    c.state["p3_classes_agree"] = agree
    c.save()
    rest = ",".join(str(s) for s in sizes if s != mid)
    if rest:
        for b in backends:   # step 2: the other sizes
            classes = "uniform" if agree.get(b, False) else "all"
            rcs.append(c.run(p.time + p3_args(o, b) + ["--sizes", rest, "--classes", classes, "--out", out,
                                                       "--resume"], "P3_timing"))
    return ("DONE" if all(r == 0 for r in rcs) else "FAIL"), f"back-ends {backends}; classes agree at n={mid}: {agree}"


SHARES = ["0", "0.125", "0.25", "0.375", "0.5", "0.625", "0.75", "0.875", "1", "dynamic"]


def perf_P4(c):
    p, o = Prog(c.opt["qemu"]), c.opt
    if "hetero" in c.state.get("excluded_backends", []):
        return "SKIPPED", "the heterogeneous back-end did not pass P1"
    sizes = [int(x) for x in o["sizes"].split(",")]
    mods = o["final_moduli"] or "15"
    rcs = []
    for sh in SHARES:   # 0 = RVV workers only, 1 = IME workers only
        split = ["--dynamic"] if sh == "dynamic" else ["--ime-share", sh]
        a = p3_args(o, "hetero") + p.hetero + split
        a[a.index("--moduli") + 1] = mods
        rcs.append(c.run(p.time + a + ["--sizes", o["sizes"], "--classes", "uniform",
                                       "--out", c.raw / "p4_split.csv", "--resume"], "P4_split"))
    best = summaries.best_split(read_csv(c.raw / "p4_split.csv"), sizes[len(sizes) // 2])
    c.state["best_split"] = best
    c.save()
    return ("DONE" if all(r == 0 for r in rcs) else "FAIL"), f"moduli {mods}; best split at the mid size: {best}"


def perf_P5(c):
    p, o = Prog(c.opt["qemu"]), c.opt
    sel_path = Path(o["accuracy_campaign"] or "") / "clean" / "settings_selected.csv" if o["accuracy_campaign"] else None
    if not sel_path or not sel_path.exists():
        return "SKIPPED", "no accuracy campaign given (--accuracy-campaign <host campaign folder>)"
    chosen = summaries.chosen_settings(read_csv(sel_path))     # {class: {"fp32": n, "fp64": n}}
    if not chosen:
        return "FAIL", "no setting reaches a target in the accuracy campaign"
    write_atomic(c.clean / "p5_chosen_settings.json", json.dumps(chosen, indent=1))
    backends = [b for b in ("rvv", "ime") if b not in c.state.get("excluded_backends", [])]
    rcs = []
    for cls, t in chosen.items():
        mods = ",".join(str(m) for m in sorted({v for v in t.values() if v}))
        for b in backends:
            a = p3_args(o, b)
            a[a.index("--moduli") + 1] = mods
            rcs.append(c.run(p.time + a + ["--sizes", o["sizes"], "--classes", cls, "--out", c.raw / "p5_final.csv",
                                           "--resume"], "P5_final"))
        best = c.state.get("best_split")
        if best and "hetero" not in c.state.get("excluded_backends", []):
            a = p3_args(o, "hetero") + p.hetero + (["--dynamic"] if best == "dynamic" else ["--ime-share", best])
            a[a.index("--moduli") + 1] = mods
            rcs.append(c.run(p.time + a + ["--sizes", o["sizes"], "--classes", cls, "--out", c.raw / "p5_final.csv",
                                           "--resume"], "P5_final"))
    return ("DONE" if all(r == 0 for r in rcs) else "FAIL"), f"{len(chosen)} classes, back-ends {backends}"


def perf_P6(c):
    detail = summaries.performance_summary(c.raw, c.clean, c.state)
    manifest(c, ["fig03_native_baselines", "fig04_time_breakdown", "fig05_accuracy_vs_time_pareto",
                 "fig06_size_breakeven_model", "fig07_heterogeneous_split", "fig08_validation_summary"])
    summary_md(c)
    return "DONE", detail


# ------------------------------------------------------------ outputs
def manifest(c, figures):
    """Appends one row per figure to <datasets>/MANIFEST.csv (rows are never rewritten;
    a figure already listed for this campaign is not added again)."""
    path = c.dir.parent.parent / "MANIFEST.csv"
    rel = c.dir.relative_to(c.dir.parent.parent).as_posix()
    rows = []
    for fig in figures:
        kind, stages = FIGURES[fig]
        rows.append({"figure": fig, "dataset_folder": rel,
                     "status": "dry_run" if c.opt.get("qemu") or c.opt.get("quick") else "collected",
                     "clean_exports": ";".join(sorted(p.name for p in c.clean.iterdir() if p.is_file())),
                     "raw_exports": ";".join(sorted(p.name for p in c.raw.iterdir() if p.is_file())),
                     "metadata_exports": ";".join(sorted(p.name for p in c.meta.iterdir() if p.is_file())),
                     "notes": f"stages {stages}; campaign {c.dir.name}"})
    new = not path.exists() or path.stat().st_size == 0
    have = {(r["figure"], r["dataset_folder"]) for r in read_csv(path)} if not new else set()
    rows = [r for r in rows if (r["figure"], r["dataset_folder"]) not in have]   # never twice
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        if new:
            w.writeheader()
        w.writerows(rows)


def summary_md(c):
    lines = [f"# Campaign {c.dir.name} ({c.kind})", "",
             f"Created {c.state['created_utc']}; options: `{json.dumps(c.opt)}`", "",
             "| Stage | Name | Status | Detail |", "|---|---|---|---|"]
    for sid, st in sorted(c.state["stages"].items()):
        lines.append(f"| {sid} | {st['name']} | {st['status']} | {st['detail']} |")
    if c.opt.get("qemu"):
        lines += ["", "**QEMU dry run: the timings are not results.**"]
    write_atomic(c.dir / "campaign_summary.md", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", choices=["host", "k1"])
    ap.add_argument("--resume", help="campaign folder to continue")
    ap.add_argument("--datasets", default=str(ROOT.parent / "results"))
    ap.add_argument("--qemu", action="store_true", help="K1 campaign under QEMU (development host)")
    ap.add_argument("--quick", action="store_true", help="small sizes and few runs (dry run)")
    ap.add_argument("--sizes", help="matrix sizes n (m = k = n)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--moduli", default=DEFAULT_MODULI)
    ap.add_argument("--classes", default="all")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="native baselines: T threads")
    ap.add_argument("--tune-size", type=int, default=512)
    ap.add_argument("--cpu-rvv", type=int, default=4, help="CPU for the RVV back-end (K1: 4-7 have no IME)")
    ap.add_argument("--mem-mb", type=int, default=0, help="work-memory limit for Scheme II (row panels)")
    ap.add_argument("--accuracy-campaign", help="host campaign folder (P5 uses its chosen settings)")
    ap.add_argument("--final-moduli", default="", help="moduli for P4 (default: 15)")
    ap.add_argument("--only", help="comma-separated stage ids to run (others untouched)")
    args = ap.parse_args()

    if args.resume:
        folder = Path(args.resume).resolve()
        kind = json.loads((folder / "metadata/stages.json").read_text())["kind"]
    else:
        if not args.machine:
            ap.error("--machine or --resume is required")
        if args.quick:
            args.sizes = args.sizes or "32,48,64"
            args.seeds, args.warmup, args.reps, args.tune_size = min(args.seeds, 2), 1, 2, 32
            args.moduli = "8,14,16"
        if args.machine == "host":
            args.sizes = args.sizes or "64,128,256,512"
            kind, sub = "accuracy", "accuracy_host"
        else:
            args.sizes = args.sizes or "256,512,1024,2048"
            kind, sub = "performance", ("performance_qemu_dryrun" if args.qemu else "performance_k1")
        if args.quick and kind == "accuracy":
            sub = "accuracy_host_dryrun"
        cid = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{os.getpid()}"
        folder = Path(args.datasets).resolve() / sub / cid
        if folder.exists():
            sys.exit(f"{folder} exists; a campaign folder is never reused")
    c = Campaign(folder, args, kind)
    print(f"campaign folder: {c.dir}", flush=True)
    only = set(args.only.split(",")) if args.only else None
    stages = ACC_STAGES if kind == "accuracy" else PERF_STAGES
    fns = {"A0": acc_A0, "A1": acc_A1, "A2": acc_A2, "A3": acc_A3, "P0": perf_P0, "P1": perf_P1,
           "P2": perf_P2, "P3": perf_P3, "P4": perf_P4, "P5": perf_P5, "P6": perf_P6}
    for sid, name in stages:
        if only and sid not in only:
            continue
        if only and sid in only:
            c.state["stages"].pop(sid, None)       # --only repeats the stage
        c.stage(sid, name, lambda f=fns[sid]: f(c))
    summary_md(c)
    failed = [s for s, st in c.state["stages"].items() if st["status"] == "FAIL"]
    print(f"done: {len(failed)} failed stage(s){': ' + ', '.join(failed) if failed else ''}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
