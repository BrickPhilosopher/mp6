CC ?= gcc
CFLAGS ?= -O3 -fopenmp -shared -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-unused-function
ifdef MP6_MARCH_NATIVE
CFLAGS += -march=native
endif
LDFLAGS ?= -lm

.PHONY: all test bench clean

all: libmp6_core.so

libmp6_core.so: mp6_core.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

test: libmp6_core.so
	pytest -q tests/

bench: libmp6_core.so
	python3 generate_clips_v1.py
	python3 bench_v1.py

clean:
	rm -f libmp6_core.so
	rm -rf __pycache__ tests/__pycache__ .pytest_cache
