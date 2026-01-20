# Makefile — build all GEMM loop variants
CC = gcc
CFLAGS = -O3 -march=rv64gcv -mabi=lp64d -ftree-vectorize -funroll-loops -std=c11 -Wall -Wextra

SRC = $(wildcard *.c)
BIN = $(SRC:.c=)

all: $(BIN)

%: %.c
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -f $(BIN)

