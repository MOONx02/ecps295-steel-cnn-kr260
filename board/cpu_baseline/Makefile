CC = gcc
EXPORT_DIR ?= artifacts/export
CPPFLAGS += -I$(EXPORT_DIR)
CFLAGS ?= -O2 -std=c99 -Wall -Wextra
# Tuned multi-core / NEON build (A53 has ASIMD/"NEON")
CFLAGS_MT ?= -O3 -std=c99 -Wall -Wextra -fopenmp -march=armv8-a+simd -mtune=cortex-a53
LDLIBS += -lm

.PHONY: all check clean test_ref_mt
all: test_ref

test_ref: cnn_ref.c cnn_ref.h test_ref.c $(EXPORT_DIR)/weights.c $(EXPORT_DIR)/weights.h
	$(CC) $(CPPFLAGS) $(CFLAGS) cnn_ref.c test_ref.c $(EXPORT_DIR)/weights.c -o $@ $(LDLIBS)

# 4-core (+ NEON codegen) wall-clock ms/image via OpenMP over independent inferences.
# On-board: OMP_PROC_BIND=close OMP_PLACES=cores ./test_ref_mt artifacts/export 400
# Cross from Windows (if no libgomp on board): ship toolchain libgomp.so.1 + LD_LIBRARY_PATH=.
test_ref_mt: cnn_ref.c cnn_ref.h test_ref_mt.c $(EXPORT_DIR)/weights.c $(EXPORT_DIR)/weights.h
	$(CC) $(CPPFLAGS) $(CFLAGS_MT) cnn_ref.c test_ref_mt.c $(EXPORT_DIR)/weights.c -o $@ $(LDLIBS) -fopenmp

check: test_ref
	./test_ref $(EXPORT_DIR)

clean:
	rm -f test_ref test_ref_mt
