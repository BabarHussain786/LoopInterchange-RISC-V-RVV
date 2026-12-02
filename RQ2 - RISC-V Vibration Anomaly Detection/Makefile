CC ?= cc
ISA ?= host
BUILD := build/$(ISA)
CFLAGS ?= -O3 -Wall -Wextra -Wpedantic
CPPFLAGS += -Isrc -D_POSIX_C_SOURCE=200809L
FPFLAGS := -ffp-contract=off -fno-tree-vectorize

ifeq ($(ISA),rvv)
ARCH := -march=rv64gcv -mabi=lp64d
else ifeq ($(ISA),ime1)
ARCH := -march=rv64gcv -mabi=lp64d
CPPFLAGS += -DENABLE_IME1
else ifneq ($(ISA),host)
$(error ISA must be host, rvv or ime1)
endif

COMMON := src/gru_inference.c src/matmul_rvv.c src/matmul_ime.c src/dispatch.c

.PHONY: all check
all: $(BUILD)/detector $(BUILD)/test_backends

$(BUILD):
	mkdir -p "$@"

$(BUILD)/detector: $(COMMON) src/replay_main.c src/detector.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FPFLAGS) $(ARCH) $(filter %.c,$^) -o "$@" -lm

$(BUILD)/test_backends: $(COMMON) tests/test_backends.c src/detector.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FPFLAGS) $(ARCH) $(filter %.c,$^) -o "$@" -lm

check: $(BUILD)/test_backends
	"$(BUILD)/test_backends"
