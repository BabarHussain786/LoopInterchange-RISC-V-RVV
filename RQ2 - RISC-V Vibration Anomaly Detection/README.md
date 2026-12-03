# Deadline-Aware Vector and Matrix Dispatch for Multi-Stream Vibration Anomaly Detection on RISC-V

This repository trains a three-axis vibration GRU autoencoder on healthy recordings, compares its reconstruction score with RMS, exports an INT8 model and replays timed detector windows through scalar, immediate RVV, fixed-batch RVV, fixed-batch IME and deadline-aware RVV/IME execution.

The [experiment plan](docs/experiment_plan.md) defines eight experiments, six figures and three tables. Raw waveforms, generated checkpoints, binaries and results are kept in local ignored directories. The scripts accept a dataset stored outside the code folder.

## Layout

| Path | Purpose |
| --- | --- |
| prepare_dataset.py | Download Jinan V2, verify release checksums and waveform shapes, and list the shared profiles. |
| train_reference.py | Freeze profile- or bearing-disjoint splits, train FP32 GRU on healthy windows and calibrate GRU and RMS. |
| export_int8.py | Generate INT8 projections, evaluate both alarm thresholds and export the board replay inputs. |
| src/ and tests/ | C inference, native kernels, dispatch, replay and arithmetic or alert correctness checks. |
| run_campaign.py | Calibrate service costs, run the board correctness gate and time the agreed stream counts. |
| analyze_results.py | Generate six PDF figures and three paper tables with supporting CSV data. |

## PC training and export

Use Python 3.11 or later on the PC and the boards. On a PC without a GPU, use the CPU build of PyTorch. The board campaign script uses the Python standard library. Build the C detector with GNU Make and an RVV-capable compiler such as GCC 14 or newer. The campaign uses taskset from util-linux to pin each run to the assigned core.

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_dataset.py --download
~~~

If Jinan is already verified, point JINAN to that dataset folder. This uses the existing raw and prepared directories.

~~~sh
JINAN="$PWD/datasets/jinan_v2"
python train_reference.py --dataset-dir "$JINAN" --out artifacts/jinan-fp32
python export_int8.py --dataset-dir "$JINAN" --reference artifacts/jinan-fp32 \
    --out artifacts/jinan-int8 --quality-replay
~~~

The starting configuration uses 64 GRU steps. Each step is a mean over 16 adjacent samples. The hop is 32 GRU steps. At 20 kHz the window covers 51.2 ms and the hop is 25.6 ms. Use --samples-per-step 1 for raw sample steps. Freeze window, hop and training settings before using held-out scores. The --validation-only option screens settings using healthy validation scores and keeps the held-out recordings unread. The exported replay contains normalized input windows. Measured latency starts when a window is ready.

Use new output folder names for separate experiments. A small laptop functional test can use --epochs 1 --steps 8 --stride 4 --widths 8 4 4 8 --max-train-windows 4 --eval-limit 3. These settings are for checking the pipeline.

The 0.95 threshold quantile is a pilot setting. It flags about 5% of healthy calibration windows when scores have few ties. State the validation operating point before reporting held-out results. Distinguish flagged windows from alarm events.

For E9, first score the saved pilot checkpoint on the validation profiles. Then train each candidate with --validation-study and the single setting under test. Keep the seed fixed so the profile assignments match. A saved reference is scored using its recorded settings and split.

~~~sh
python train_reference.py --dataset-dir "$JINAN" --validation-study \
    --score-reference artifacts/jinan-fp32 --out artifacts/e9-validation/baseline
python train_reference.py --dataset-dir "$JINAN" --validation-study --epochs 16 \
    --out artifacts/e9-validation/epochs-16
~~~

## Build and validate on K1 and K3

Copy the code and the generated INT8 artifact folder to each board. On K1 use an IME-capable cluster 0 core. On K3 select a core where the 256-bit IME1 arithmetic probe passes.

~~~sh
make ISA=ime1
taskset -c 0 build/ime1/test_backends artifacts/jinan-int8/model_int8.bin \
    artifacts/jinan-int8/golden.bin artifacts/jinan-int8/golden_scores.txt --native
~~~

The portable check is make ISA=host check. The RVV build is make ISA=rvv. A native campaign runs an IME arithmetic probe on the assigned core and stops if RVV or IME is unavailable. The matrix backend targets IME1 4×4×8 on VLEN 256.

## Run the campaigns

Use the same model, trace, deadline, wait and offered loads on K1 and K3. The defaults are one hop for the deadline, one quarter hop for the maximum grouping wait, and loads of 1, 4, 8, 16, 32 and 64 streams. The default batch cap is eight for both RVV and IME. Use --max-batch to test larger caps in separate runs. Freeze these settings before the benchmark.

On K1 and K3, scalar is timed at one stream only. Both RVV modes, fixed-batch IME and dispatch run at every requested stream count. The campaign manifest records the loads for each mode.

The default 64 windows per stream are for a pilot. For full-duration timing, repeat the INT8 export with --trace-windows 0 and a new output directory. This uses the shortest selected recording to set a common trace duration across the distinct replay streams. It reuses the saved FP32 model and split.

~~~sh
python3 run_campaign.py --board k1 --cpu 0 --exe-dir build/ime1 \
    --artifact artifacts/jinan-int8 --out results/k1-jinan
python3 run_campaign.py --board k1 --cpu 0 --exe-dir build/ime1 \
    --artifact artifacts/jinan-int8 --out results/k1-jinan-quality --quality-only
~~~

On K3, use --board k3, a verified CPU number and a distinct --out path. The default load staggers window releases across streams. An aligned release can be run separately as a sensitivity check. All requested windows are processed and checked for missing or duplicated records. A late window counts as a missed deadline.

Fixed-batch RVV and IME use the same grouping rule. Dispatch compares both calibrated service costs at each batch size. The detector-specific RVV kernel reuses each weight vector across four activation rows. IME packs its fixed weights once at model load. The CSV records matrix time inside inference and idle wake-up delay inside queue time. Keep both in end-to-end latency and use the component times to explain differences.

## Paderborn validation and final analysis

Extract the official MAT files under a local Paderborn folder. Keep the original Nxx_Mxx_Fxx_Kxx_n file names. The loader uses vibration and two phase currents and groups all runs of a physical bearing together. The model and threshold are trained and calibrated separately on this dataset.

~~~sh
python train_reference.py --dataset paderborn --dataset-dir datasets/paderborn \
    --out artifacts/paderborn-fp32
python export_int8.py --dataset-dir datasets/paderborn --reference artifacts/paderborn-fp32 \
    --out artifacts/paderborn-int8 --quality-replay
python3 run_campaign.py --board k1 --cpu 0 --exe-dir build/ime1 \
    --artifact artifacts/paderborn-int8 --out results/k1-paderborn-quality --quality-only
~~~

Bring the two completed Jinan timing directories back to the PC, then run:

~~~sh
python analyze_results.py --reference artifacts/jinan-fp32 --int8 artifacts/jinan-int8 \
    --campaign results/k1-jinan results/k3-jinan \
    --paderborn-reference artifacts/paderborn-fp32 --paderborn-int8 artifacts/paderborn-int8 \
    --out results/paper
~~~

An explicit --host-smoke switch allows local scalar runs to exercise the plotting code. Use the native K1 and K3 campaigns for research figures.

## Sources

- [University of Jinan gearbox data, V2, CC BY 4.0](https://data.mendeley.com/datasets/gwdwjyyk39/2)
- [Paderborn Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download)
- [SpacemiT IME instruction specification](https://github.com/spacemit-com/riscv-ime-extension-spec)
