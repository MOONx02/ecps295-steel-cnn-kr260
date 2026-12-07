CC = gcc
EXPORT_DIR ?= artifacts/export
CPPFLAGS += -I$(EXPORT_DIR)
CFLAGS ?= -O2 -std=c99 -Wall -Wextra
LDLIBS += -lm

.PHONY: all check clean
all: test_ref

test_ref: cnn_ref.c cnn_ref.h test_ref.c $(EXPORT_DIR)/weights.c $(EXPORT_DIR)/weights.h
	$(CC) $(CPPFLAGS) $(CFLAGS) cnn_ref.c test_ref.c $(EXPORT_DIR)/weights.c -o $@ $(LDLIBS)

check: test_ref
	./test_ref $(EXPORT_DIR)

clean:
	rm -f test_ref
