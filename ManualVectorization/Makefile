# Makefile — Build RVV kernels from ../Manual/ and ../Manual2/
CC ?= gcc
CFLAGS ?= -O2 -march=rv64gcv -mabi=lp64d -std=c11 -Wall -Wextra

# Source files from parent directories
SRCS_MANUAL   := $(wildcard ../Manual/*.c)
SRCS_MANUAL2  := $(wildcard ../Manual2/*.c)
ALL_SRCS      := $(SRCS_MANUAL) $(SRCS_MANUAL2)

# Executable names (strip path and .c)
EXES_MANUAL   := $(notdir $(SRCS_MANUAL:.c=))
EXES_MANUAL2  := $(notdir $(SRCS_MANUAL2:.c=))
ALL_EXES      := $(EXES_MANUAL) $(EXES_MANUAL2)

.PHONY: all clean

all: $(ALL_EXES)

# Build from ../Manual/
%: ../Manual/%.c
	$(CC) $(CFLAGS) $< -o $@

# Build from ../Manual2/
%: ../Manual2/%.c
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -f $(ALL_EXES)
