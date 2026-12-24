DATA_DIR ?= data
VENV_DIR := .venv

PYTHON := $(VENV_DIR)/bin/python

MNIST_URL ?= https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

CFLAGS := -Wall -Werror -Wno-unused-function -Wno-unused-parameter -Wno-unused-variable


.PHONY: data venv inspect run-torch clean

mnist: mnist.c ../../addli.h
	gcc $(CFLAGS) -O3 -march=native -ffp-contract=off $< -o $@ -lm

data: $(DATA_DIR)/mnist.npz

venv: $(PYTHON)

inspect: $(DATA_DIR)/mnist.npz $(PYTHON)
	@$(PYTHON) -c 'import numpy as np; d = np.load("$<"); print("\n".join(f"{k:8s} | shape={str(d[k].shape):15s} | dtype={str(d[k].dtype):6s} | min={d[k].min()} max={d[k].max()}" for k in d.files))'

run-torch: $(PYTHON) $(DATA_DIR)/mnist.npz
	@$(PYTHON) mnist.py

$(PYTHON):
	python3 -m venv $(VENV_DIR)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install numpy
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu

$(DATA_DIR)/mnist.npz:
	mkdir -p $(DATA_DIR)
	curl -fSL --retry 3 -o $@.part $(MNIST_URL)
	mv $@.part $@
	unzip $@ -d $(DATA_DIR)

clean:
	rm -rf $(DATA_DIR)
	rm -rf mnist
