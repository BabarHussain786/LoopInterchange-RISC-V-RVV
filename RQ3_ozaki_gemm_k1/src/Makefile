# Ozaki-II GEMM kernel code: build and tests.
#
#   make            host build of all programs (build/host/)
#   make test       run every host test (R1, R2, R3)
#   make rvv        RISC-V cross build of the portable parts (build/rvv/)
#   make test-rvv   run the RISC-V programs under QEMU and compare with the host;
#                   R6: RVV stages (S7) vs scalar, VLEN = 128..1024
#   make k1         native build on the K1 (build/k1/; needs no MPFR/GMP)
#   make test-k1    on the K1: harness, RVV stages vs scalar, and the digests;
#                   compare build/k1/*.txt with build/host/*.txt from the host
#
# Every floating-point stage is compiled with -ffp-contract=off (no FMA
# contraction), on the host and on the K1, so that results are bit-identical
# (src/README.md). The shift computation of Scheme II also needs
# -frounding-math (it uses upward rounding).

SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
CC      ?= gcc
RVCC    ?= riscv64-linux-gnu-gcc-14
QEMU    ?= qemu-riscv64
VLENS   ?= 128 256 512 1024
STD      = -std=c11 -D_GNU_SOURCE
WARN     = -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion -Wno-missing-field-initializers
FPFLAGS  = -ffp-contract=off -frounding-math
OPT     ?= -O2
# -fopenmp: the O(n^2) stages can run threaded (oz2_options.threads); without
# OpenMP they run serially with the same results.
# -fno-optimize-sibling-calls: GCC 14.2 (riscv64, -O2, RVV) miscompiles a tail
# call from a function with a vector stack frame: the epilogue reuses t0 for
# vlenb and jumps to it (found 2026-12-03: oz2.c residues_t_generic jumped to
# 0x20 under QEMU). Code generation only; the results are the same bits.
# Applies to this project's sources only, not to the RQ2 kernels (S6_KFLAGS).
NOSIB    = -fno-optimize-sibling-calls
CFLAGS_ALL = $(STD) $(WARN) $(OPT) $(NOSIB) $(FPFLAGS) -fopenmp -DOZ_CFLAGS='"$(OPT) $(NOSIB) $(FPFLAGS)"'
RVARCH   = -march=rv64gcv -mabi=lp64d
MPLIBS   = -lmpfr -lgmp -lm

H   = build/host
R   = build/rvv
INC = -Iharness -Iinput_generators -Impfr_reference -Iozaki_scheme2/src

S0  = harness/harness.c
S1  = input_generators/inputs.c
S2  = mpfr_reference/mpfr_reference.c
S4  = ozaki_scheme2/src/oz2.c ozaki_scheme2/src/oz2_crt.c

HOST_PROGS = $(H)/test_harness $(H)/test_inputs $(H)/gen_checksum $(H)/test_reference \
             $(H)/test_oz2 $(H)/test_oz2_crosscheck $(H)/oz2_digest
S7  = rvv_conversion/oz2_rvv.c rvv_conversion/oz2_rvv_v1.c
RVV_PROGS  = $(R)/gen_checksum $(R)/oz2_digest $(R)/oz2_digest_rvv $(R)/test_oz2_rvv

.PHONY: all test rvv test-rvv k1 test-k1 s5-rvv test-s5-rvv s5-k1 s8-rvv test-s8-rvv s8-k1 s9-host s9-rvv s9-k1 s6-rvv test-s6-rvv s6-k1 test-s6-k1 test-s6-rvv-all clean
all: $(HOST_PROGS)

$(H) $(R):
	mkdir -p $@

$(H)/test_harness: harness/test_harness.c $(S0) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $^ -o $@ -lm
$(H)/test_inputs: input_generators/test_inputs.c $(S1) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $^ -o $@ $(MPLIBS)
$(H)/gen_checksum: input_generators/gen_checksum.c $(S1) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $^ -o $@ -lm
$(H)/test_reference: mpfr_reference/test_reference.c $(S2) $(S1) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $^ -o $@ $(MPLIBS)
$(H)/test_oz2: ozaki_scheme2/tests/test_oz2.c $(S4) $(S2) $(S1) $(S0) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $^ -o $@ $(MPLIBS)
$(H)/test_oz2_crosscheck: ozaki_scheme2/tests/test_oz2_crosscheck.c $(S4) $(S2) $(S1) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $^ -o $@ $(MPLIBS)
$(H)/oz2_digest: ozaki_scheme2/tests/oz2_digest.c $(S4) $(S1) | $(H)
	$(CC) $(CFLAGS_ALL) $(INC) $^ -o $@ -lm

$(R)/gen_checksum: input_generators/gen_checksum.c $(S1) | $(R)
	$(RVCC) $(CFLAGS_ALL) $(RVARCH) -static $(INC) $^ -o $@ -lm
$(R)/oz2_digest: ozaki_scheme2/tests/oz2_digest.c $(S4) $(S1) | $(R)
	$(RVCC) $(CFLAGS_ALL) $(RVARCH) -static $(INC) $^ -o $@ -lm

$(R)/oz2_digest_rvv: ozaki_scheme2/tests/oz2_digest.c $(S7) $(S4) $(S1) | $(R)
	$(RVCC) $(CFLAGS_ALL) $(RVARCH) -static -DOZ2_DIGEST_RVV $(INC) $^ -o $@ -lm
$(R)/test_oz2_rvv: rvv_conversion/test_oz2_rvv.c $(S7) $(S4) $(S1) | $(R)
	$(RVCC) $(CFLAGS_ALL) $(RVARCH) -static $(INC) $^ -o $@ -lm

test: all
	@set -e; for t in test_harness test_inputs test_reference test_oz2 test_oz2_crosscheck; do \
	  echo "== $$t"; $(H)/$$t; done

rvv: $(RVV_PROGS)

# Bit-identity host vs RISC-V (QEMU): inputs, and Scheme II results.
test-rvv: rvv $(H)/gen_checksum $(H)/oz2_digest
	@$(H)/gen_checksum > $(H)/gen_checksum.txt
	@$(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=256 $(R)/gen_checksum > $(R)/gen_checksum.txt
	@cmp $(H)/gen_checksum.txt $(R)/gen_checksum.txt && echo "PASS inputs bit-identical (x86-64 vs RISC-V)"
	@$(H)/oz2_digest > $(H)/oz2_digest.txt
	@$(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=256 $(R)/oz2_digest > $(R)/oz2_digest.txt
	@cmp $(H)/oz2_digest.txt $(R)/oz2_digest.txt && echo "PASS Scheme II results bit-identical (x86-64 vs RISC-V)"
	@set -e; for v in $(VLENS); do \
	  $(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=$$v $(R)/oz2_digest_rvv > $(R)/oz2_digest_rvv_$$v.txt; \
	  cmp $(H)/oz2_digest.txt $(R)/oz2_digest_rvv_$$v.txt; \
	  echo "PASS Scheme II with the RVV stages (VLEN $$v) bit-identical to x86-64 scalar"; done
	@set -e; for v in $(VLENS); do echo "== test_oz2_rvv VLEN $$v"; \
	  $(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=$$v $(R)/test_oz2_rvv | tail -1; done

# ---- native on the K1 (GCC >= 14 or Clang >= 17 for the RVV intrinsics v1.0)
K = build/k1
K1_PROGS = $(K)/test_harness $(K)/gen_checksum $(K)/oz2_digest $(K)/oz2_digest_rvv $(K)/test_oz2_rvv
k1: $(K1_PROGS)
$(K):
	mkdir -p $@
$(K)/test_harness: harness/test_harness.c $(S0) | $(K)
	$(CC) $(CFLAGS_ALL) $(RVARCH) $(INC) $^ -o $@ -lm
$(K)/gen_checksum: input_generators/gen_checksum.c $(S1) | $(K)
	$(CC) $(CFLAGS_ALL) $(RVARCH) $(INC) $^ -o $@ -lm
$(K)/oz2_digest: ozaki_scheme2/tests/oz2_digest.c $(S4) $(S1) | $(K)
	$(CC) $(CFLAGS_ALL) $(RVARCH) $(INC) $^ -o $@ -lm
$(K)/oz2_digest_rvv: ozaki_scheme2/tests/oz2_digest.c $(S7) $(S4) $(S1) | $(K)
	$(CC) $(CFLAGS_ALL) $(RVARCH) -DOZ2_DIGEST_RVV $(INC) $^ -o $@ -lm
$(K)/test_oz2_rvv: rvv_conversion/test_oz2_rvv.c $(S7) $(S4) $(S1) | $(K)
	$(CC) $(CFLAGS_ALL) $(RVARCH) $(INC) $^ -o $@ -lm
test-k1: k1
	@$(K)/test_harness | tail -1
	@$(K)/test_oz2_rvv | tail -1
	@$(K)/gen_checksum > $(K)/gen_checksum.txt
	@$(K)/oz2_digest > $(K)/oz2_digest.txt
	@$(K)/oz2_digest_rvv > $(K)/oz2_digest_rvv.txt
	@cmp $(K)/oz2_digest.txt $(K)/oz2_digest_rvv.txt && echo "PASS K1: Scheme II with RVV stages = scalar"
	@if [ -f reference_digests/oz2_digest.txt ]; then \
	  cmp reference_digests/gen_checksum.txt $(K)/gen_checksum.txt && echo "PASS K1 inputs = host"; \
	  cmp reference_digests/oz2_digest.txt $(K)/oz2_digest.txt && echo "PASS K1 Scheme II = host"; fi

# host digests, shipped with the code for the K1 comparison
digests: $(H)/gen_checksum $(H)/oz2_digest
	mkdir -p reference_digests
	$(H)/gen_checksum > reference_digests/gen_checksum.txt
	$(H)/oz2_digest > reference_digests/oz2_digest.txt

# ---- S5: native FP32/FP64 baselines (R4)
include native_fp_baselines/s5.mk
# Cross build: the RQ2 FP kernels are compiled with GCC 13. With GCC 14.2 at
# -O3 (RQ2's flag), four FP64 8x8 variants crash under QEMU in the scalar
# edge path for a 2-column block with M mod 4 != 0 (e.g. M = 1 or 2, N = 2)
# when the loop vectorizer is on; GCC 13, Clang 18, GCC 14 -O2 and GCC 14 -O3
# -fno-tree-loop-vectorize are fine (verification_logs). On the K1 the
# native compiler is used and s5_sweep --check is the gate.
RVKCC ?= riscv64-linux-gnu-gcc-13
$(eval $(call S5_RULES,$(R),$(RVCC),-static,$(RVKCC)))
$(eval $(call S5_RULES,$(K),$(CC),,$(CC)))
s5-rvv: $(R)/s5/s5_sweep
test-s5-rvv: s5-rvv
	$(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=256 $(R)/s5/s5_sweep --check --threads 3
	$(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=256 $(R)/s5/s5_sweep --time --sizes 24 --filter lmul2_unroll1 --threads 2 --warmup 1 --reps 2 --out $(R)/s5/dryrun.csv
	@echo "dry-run rows: $$(($$(wc -l < $(R)/s5/dryrun.csv) - 1)) (timings under QEMU are not meaningful)"
s5-k1: $(K)/s5/s5_sweep

# ---- S6: RQ2 INT8 kernels as Scheme II back-ends (R5)
include int8_backends/s6.mk
$(eval $(call S6_RULES,$(R),$(RVCC),-static))
$(eval $(call S6_RULES,$(K),$(CC),))
s6-rvv: $(R)/$(S6_VDIR)/test_s6
test-s6-rvv: s6-rvv
	$(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=256 $(R)/$(S6_VDIR)/test_s6
s6-k1: $(K)/$(S6_VDIR)/test_s6
test-s6-k1: s6-k1
	$(K)/$(S6_VDIR)/test_s6
# ---- S8: heterogeneous driver (R9)
include heterogeneous_split/s8.mk
$(eval $(call S8_RULES,$(R),$(RVCC),-static))
$(eval $(call S8_RULES,$(K),$(CC),))
s8-rvv: $(R)/$(S6_VDIR)/test_s8
test-s8-rvv: s8-rvv
	$(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=256 $(R)/$(S6_VDIR)/test_s8
s8-k1: $(K)/$(S6_VDIR)/test_s8

# ---- S9 programs: gate (A1/P1), timing (R7: P3/P5), accuracy (A2)
include campaign_tools/s9.mk
$(eval $(call S9_RULES,$(R),$(RVCC),-static))
$(eval $(call S9_RULES,$(K),$(CC),))
s9-host: $(H)/oz2_gate $(H)/oz2_time $(H)/oz2_accuracy
s9-rvv: $(R)/$(S6_VDIR)/oz2_gate $(R)/$(S6_VDIR)/oz2_time
s9-k1: $(K)/$(S6_VDIR)/oz2_gate $(K)/$(S6_VDIR)/oz2_time $(K)/s5/s5_sweep $(K)/$(S6_VDIR)/test_s6 k1

# all RQ2 RVV INT8 variants (36) under QEMU, with the default IME kernel
S6_ALL_RVV ?= $(sort $(notdir $(wildcard ../kernels/int8_gemm_rvv_ime/GEMM_RVV_FP32_INT8_8x*_Baseline/RVV_IGEMM_INT8_I8I32_8x*/igemm_kernel_*)))
test-s6-rvv-all:
	@set -e; for v in $(S6_ALL_RVV); do \
	  $(MAKE) -s s6-rvv S6_RVV_KERNEL=$$v >/dev/null; \
	  printf '%-46s ' $$v; $(QEMU) -cpu rv64,v=true,vext_spec=v1.0,vlen=256 $(R)/s6/$$v"__"$(S6_IME_KERNEL)/test_s6 | tail -1; done

clean:
	rm -rf build
