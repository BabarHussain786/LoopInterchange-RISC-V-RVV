# campaign_tools

Run stages of Section 4; cleaning, statistics, performance model, all figures (roadmap steps R7 and R10).

## Programs (`programs/`, C)

| Program | Stage | What it does |
|---|---|---|
| `oz2_gate` | A1, P1 | The 105 Scheme II results of S4's `oz2_digest`, computed with any back-end (`ref`, `rvv`, `ime`, `hetero`), stage set (`scalar`, `rvv`) and panel size, with every INT8 product checked against INT64. Output identical to `reference_digests/oz2_digest.txt` means bit-identical results. |
| `oz2_time` | R7: P3, P4, P5 | Scheme II timing with a stage breakdown. See the details below. |
| `oz2_accuracy` | A2 | Error against MPFR for every class, size, seed and number of moduli, plus the native FP64 and FP32 errors on the same inputs. Resumable. |

**`oz2_time` timing:**

* **Stages timed:** shifts, conversion, INT8 products (for the RQ2 back-ends also split into layout, pack and
  kernel), reduction, CRT reconstruction.
* **Runs:** 2 warm-ups and 7 timed runs by default. Each run is one CSV row, written immediately.
* **Bit-identity check:** each row carries a digest of C, so runs and back-ends can be checked for bit-identity.
* **Robustness:** each configuration runs in a child process, so a crash is recorded and the sweep goes on.
* **Memory:** `--mem-mb` limits the work memory. C is then computed in row panels; the bits are the same for
  every panel size (S4 test T7).
* **Heterogeneous runs:** with `--backend hetero` it also writes the busy time and the number of products per
  worker group.

## Campaign runner and analysis (Python)

| File | Content |
|---|---|
| `run_campaign.py` | One command per machine. Host: A0 preflight, A1 exactness gate, A2 accuracy sweep, A3 summary. K1: P0 preflight, P1 bit-equality gate, P2 native baselines, P3 single-back-end timing, P4 heterogeneous split sweep, P5 final comparison, P6 summary. Each stage is recorded, a failed stage does not stop the others (a failed A1 does stop the accuracy campaign), `--resume` continues a campaign, and a campaign folder is never reused. |
| `summaries.py` | The clean tables (details below). Standard library only. |
| `perf_model.py` | Performance model (needs numpy). Each stage time is fitted to its operation count, for example N·n³ for the products and N²·n² for Garner. The fit is least squares on the relative error. It writes `model_fit.json` and `model_predictions.csv`. |
| `make_figures.py` | Figures 2–8 from the clean files only, either from given campaign folders or the newest "collected" campaigns in `MANIFEST.csv`. Dry runs carry a "NOT VALID" banner. Figure 1 is a design figure, not data. |
| `tests/test_summaries.py` | Unit tests: the targets, the setting selection, the class-agreement test, the best split, the native selection, and recovery of an exact synthetic model. |

What `summaries.py` produces:

* **A3:** error tables, and the smallest number of moduli from which every larger tested setting also reaches the
  target, per class and size and over all sizes.
* **P2:** selection of the native baselines.
* **P3:** the rule "the classes agree within run-to-run noise".
* **P4:** the best split.
* **P6:** stage medians, bit-identity across back-ends and runs, the failure list, and the model fit.

The accuracy targets are those of `docs/plan/numerical_requirements.md` §2, and they are still **proposed**:

* **FP64 level:** max scaled error ≤ γ_n(2⁻⁵³), and normwise error at most that of native FP64 on the same inputs.
* **FP32 level:** max scaled error ≤ γ_{n+2}(2⁻²⁴).

## Commands

```
make s9-host                                   # host programs
python3 campaign_tools/run_campaign.py --machine host            # accuracy campaign (A0-A3)
make s9-k1                                     # on the K1 (also S5, S6, S8 programs)
python3 campaign_tools/run_campaign.py --machine k1 --accuracy-campaign <host campaign folder>
python3 campaign_tools/make_figures.py --from-manifest ../results --out ../figures
```

For a dry run of the whole chain on a development host:

```
python3 campaign_tools/run_campaign.py --machine host --quick --datasets /tmp/ds
python3 campaign_tools/run_campaign.py --machine k1 --qemu --quick --threads 2 --cpu-rvv 0 \
        --datasets /tmp/ds --accuracy-campaign /tmp/ds/accuracy_host_dryrun/<id>
```

These write to `accuracy_host_dryrun/` and `performance_qemu_dryrun/`, never to the result folders, and their
MANIFEST status is `dry_run`.

**Choices to confirm before the full campaigns:**

* **Sizes:** host 64–512; K1 256–2048.
* **Moduli settings:** 6, 8, 10, 12–16, 18, 20.
* **Tuning size:** 512.
* **RVV back-end CPU:** 4.

All of them can be set with options.
