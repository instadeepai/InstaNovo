# This Makefile provides shortcut commands to facilitate local development.

# Common variables
PACKAGE_NAME = instanovo

# LAST_COMMIT returns the current HEAD commit
LAST_COMMIT = $(shell git rev-parse --short HEAD)

# VERSION represents a clear statement of which tag based version of the repository you're actually running.
# If you run a tag based version, it returns the according HEAD tag, otherwise it returns:
# * `LAST_COMMIT-staging` if no tags exist
# * `BASED_TAG-SHORT_SHA_COMMIT-staging` if a previous tag exist
VERSION := $(shell git describe --always --exact-match --abbrev=0 --tags $(LAST_COMMIT) 2> /dev/null)
ifndef VERSION
	BASED_VERSION := $(shell git describe --always --abbrev=3 --tags $(git rev-list --tags --max-count=1))
	ifndef BASED_VERSION
	VERSION = $(LAST_COMMIT)-staging
	else
	VERSION = $(BASED_VERSION)-staging
	endif
endif

# Docker variables
DOCKER_HOME_DIRECTORY = "/app"
DOCKER_RUNS_DIRECTORY = "/runs"

DOCKERFILE_CI := Dockerfile.ci

# The public namespace is the default so this file is correct wherever it is checked
# out. Makefile.internal, which is not published, points it at the internal registry.
DOCKER_IMAGE_NAME ?= ghcr.io/instadeepai/instanovo
DOCKER_IMAGE_TAG = $(VERSION)
DOCKER_IMAGE = $(DOCKER_IMAGE_NAME):$(DOCKER_IMAGE_TAG)
DOCKER_IMAGE_CI = $(DOCKER_IMAGE_NAME):$(DOCKER_IMAGE_TAG)

DOCKER_RUN_FLAGS = --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size='1gb'
DOCKER_RUN_FLAGS_VOLUME_MOUNT_HOME = $(DOCKER_RUN_FLAGS) --volume $(PWD):$(DOCKER_HOME_DIRECTORY)
DOCKER_RUN_FLAGS_VOLUME_MOUNT_RUNS = $(DOCKER_RUN_FLAGS) --volume $(PWD)/runs:$(DOCKER_RUNS_DIRECTORY)
DOCKER_RUN = docker run $(DOCKER_RUN_FLAGS) $(IMAGE_NAME)

# PyTorch build for uv: cu126 (drivers 525+, GPUs up to Hopper), cu130 (drivers 580+, Turing to Blackwell) or cpu.
TORCH_EXTRA ?= cu126

PYTEST = uv run --extra $(TORCH_EXTRA) --group dev -m pytest --alluredir=allure_results --cov-report=html --cov --random-order --verbose .

COVERAGE = uv run -m coverage report -m

#################################################################################
## Docker build commands														#
#################################################################################

.PHONY: build-ci

define docker_build_ci_template
	docker build --progress=plain . -f $(1) -t $(2) \
		--build-arg LAST_COMMIT=$(LAST_COMMIT) --build-arg VERSION=$(VERSION)
endef

## Build continuous integration Docker image for InstaNovo
build-ci:
	$(call docker_build_ci_template,$(DOCKERFILE_CI),$(DOCKER_IMAGE_CI))
	docker tag $(DOCKER_IMAGE_CI) $(DOCKER_IMAGE)

#################################################################################
## Docker push commands															#
#################################################################################

.PHONY: push-ci

## Push default and continuous integration Docker images for InstaNovo to GitLab registry
push-ci:
	docker push $(DOCKER_IMAGE)
	docker push $(DOCKER_IMAGE_CI)

#################################################################################
## Install packages commands													#
#################################################################################

PHONY: install install-all install-cpu upgrade

## Install required and development packages
install:
	uv sync --extra $(TORCH_EXTRA)
	uv run pre-commit install

## Install required, development and documentation packages
install-all:
	uv sync --extra $(TORCH_EXTRA) --all-groups

## Install required, development and documentation packages on CPU
install-cpu:
	uv sync --extra cpu --group docs --group dev

# Upgrade all packages
upgrade:
	uv lock --upgrade
	uv sync --extra $(TORCH_EXTRA)
	pre-commit autoupdate --freeze

#################################################################################
## Development commands															#
#################################################################################

.PHONY: tests tests-gpu coverage bash bash-ci docs screenshots

## Run all tests
tests:
	uv run instanovo/scripts/get_zenodo_record.py
	uv sync --active --extra $(TORCH_EXTRA) --group dev
	$(PYTEST)

## Run all tests without coverage, as the GPU CI job does: the CPU jobs measure coverage
tests-gpu:
	uv run instanovo/scripts/get_zenodo_record.py
	uv sync --active --extra $(TORCH_EXTRA) --group dev
	uv run --extra $(TORCH_EXTRA) --group dev -m pytest --random-order --verbose .

## Calculate the code coverage
coverage:
	$(COVERAGE)

## Open a bash shell in the default Docker image
bash:
	docker run -it $(DOCKER_RUN_FLAGS) $(DOCKER_IMAGE) /bin/bash

## Open a bash shell in the continuous integration Docker image
bash-ci:
	docker run -it $(DOCKER_RUN_FLAGS) $(DOCKER_IMAGE_CI) /bin/bash

## Serve the documentation site locally
docs:
	uv sync --extra $(TORCH_EXTRA) --group docs
	git config --global --add safe.directory "$(dirname "$(pwd)")"
	rm -rf docs/API
	python ./docs/gen_ref_nav.py
	mkdocs build --strict --verbose --site-dir docs_public
	mkdocs serve

## Generate screenshots
screenshots:
	uv sync --extra $(TORCH_EXTRA) --group dev
	INSTANOVO_DISABLE_CLI_PLUGINS=1 uv run rich-codex --search-include "docs/**/*.md" --timeout 30 --terminal-theme MONOKAI --terminal-width 160 --use-pty --no-confirm --min-pct-diff 10
	uv run pre-commit run trailing-whitespace --all-files || true

## Clean folders locally
clean:
	rm -rf .ruff_cache
	rm -rf .venv
	rm -rf allure_results
	rm -rf build
	rm -rf docs/coverage
	rm -rf docs/allure-report
	rm -rf dist
	rm -rf docs_public
	rm -rf logs
	rm -rf outputs
	rm -rf tests/__pycache__
	rm  .coverage*

# Site-specific settings and targets, not published. Absent in a public checkout,
# where the defaults above are the right ones.
-include Makefile.internal

#################################################################################
## Train commands																#
#################################################################################

.PHONY: train_instanovo train_instanovoplus train_instanovo_v1.2.0 train_instanovo_v1.3.0 \
	train_instanovo_v1.3.0_seed train_instanovoplus_v1.2.0 train_instanovoplus_v1.3.0

# Training command, e.g. INSTANOVO="accelerate launch --config_file <file> instanovo/cli.py" for several GPUs
INSTANOVO ?= instanovo
# Extra Hydra overrides passed to every training stage, e.g. ARGS="num_workers=4 mlflow_enabled=False"
ARGS ?=
# Where the versioned InstaNovo+ targets keep the checkpoints of both stages
CHECKPOINT_DIR ?= checkpoints
# Held-out spectra a v1.3.0 checkpoint's suppressed residues are derived from, and the per-residue
# recall below which a residue is suppressed (scripts/derive_suppressed_residues.py). The spectra are the
# published v1.3.0 validation sets, which `download_v1.3.0_data` puts under INSTANOVO_DATA_DIR.
SUPPRESSION_EVAL_DATA ?= $(INSTANOVO_DATA_DIR)/instanovo_v1.3.0/validation/*.parquet
SUPPRESSION_THRESHOLD ?= 0.10
PYTHON ?= python
SUPPRESSION_DIR = instanovo/configs/inference/suppression

# Where `download_v1.3.0_data` puts the published training data, and where dataset=v1.3.0_public reads it
export INSTANOVO_DATA_DIR ?= data
# The commit of InstaDeepAI/InstaNovo-data behind the tag instanovo-v1.3.0. The download reads this commit even if the
# tag is ever moved.
V130_DATA_COMMIT ?= c0f12a4305fed80c3052a76a5c47e35ef6f40091

## Download the v1.3.0 training and validation data from Hugging Face (about 260 GB), for dataset=v1.3.0_public
# Prints the space it needs first, and stops without downloading when the disk lacks it (plus 20 GB kept free).
download_v1.3.0_data:
	uv run python -m scripts.download_training_data --revision instanovo-v1.3.0 --commit $(V130_DATA_COMMIT) \
		--include 'train/*' 'validation/*' --local-dir $(INSTANOVO_DATA_DIR)/instanovo_v1.3.0

## Train InstaNovo
train_instanovo:
	$(INSTANOVO) transformer train $(ARGS)

## Train InstaNovo+
train_instanovoplus:
	$(INSTANOVO) diffusion train --config-name instanovoplus $(ARGS)

## Train the InstaNovo v1.2.0 transformer recipe
train_instanovo_v1.2.0:
	$(INSTANOVO) transformer train --config-name instanovo_v1.2.0 $(ARGS)

# Seeds of the v1.3.0 transformer runs. The runs differ only in their seed, each is one member of the ensemble.
SEEDS ?= 101 102 103
# The run that ships as the default model, chosen on validation after training, and so the one the suppressed
# residues are derived from. Seed 102, with its final weights.
V130_DEFAULT_SEED ?= 102

## Train the InstaNovo v1.3.0 transformer recipe once per seed in SEEDS, then re-derive the residues inference suppresses
train_instanovo_v1.3.0:
	for seed in $(SEEDS); do $(MAKE) train_instanovo_v1.3.0_seed SEED=$$seed || exit 1; done
	$(MAKE) suppression_instanovo_v1.3.0

## Train the InstaNovo v1.3.0 transformer recipe with one seed (SEED=...) into CHECKPOINT_DIR/instanovo-v1.3.0-seed<SEED>
train_instanovo_v1.3.0_seed:
	$(if $(SEED),,$(error Set SEED, one run per seed, e.g. SEED=101))
	$(INSTANOVO) transformer train --config-name instanovo_v1.3.0 seed=$(SEED) run_name=instanovo_v1.3.0_seed$(SEED) \
		model_save_folder_path=$(CHECKPOINT_DIR)/instanovo-v1.3.0-seed$(SEED) $(ARGS)

# Predicts with nothing suppressed, since a suppressed residue can't be predicted and so can't show its recall.
# Reads the run's final weights, model_latest.ckpt, which training writes at its last step.
## Re-derive suppression/low_recall.yaml from a v1.3.0 transformer checkpoint (CHECKPOINT=...)
suppression_instanovo_v1.3.0: CHECKPOINT ?= $(CHECKPOINT_DIR)/instanovo-v1.3.0-seed$(V130_DEFAULT_SEED)/model_latest.ckpt
suppression_instanovo_v1.3.0:
	$(if $(wildcard $(CHECKPOINT)),,$(error No checkpoint at $(CHECKPOINT). Set CHECKPOINT to the weights to use))
	$(INSTANOVO) predict --evaluation --no-refinement --data-path '$(SUPPRESSION_EVAL_DATA)' \
		--output-path $(dir $(CHECKPOINT))suppression_eval.csv instanovo_model=$(CHECKPOINT) suppression=none
	$(PYTHON) scripts/derive_suppressed_residues.py --predictions $(dir $(CHECKPOINT))suppression_eval.csv \
		--checkpoint $(CHECKPOINT) --residues instanovo/configs/residues/v1.3.0.yaml \
		--dataset-config instanovo/configs/dataset/v1.3.0.yaml --threshold $(SUPPRESSION_THRESHOLD) \
		--current $(SUPPRESSION_DIR)/low_recall.yaml --output $(SUPPRESSION_DIR)/low_recall.yaml

# Stage 1 trains InstaNovo+ on 200 diffusion steps, stage 2 distils its best checkpoint to 20.
define train_instanovoplus_version
	$(INSTANOVO) diffusion train --config-name instanovoplus_$(1) \
		model_save_folder_path=$(CHECKPOINT_DIR)/instanovoplus-$(1)-200-steps $(ARGS)
	$(INSTANOVO) diffusion train --config-name instanovoplus_distill_$(1) \
		model_save_folder_path=$(CHECKPOINT_DIR)/instanovoplus-$(1) \
		resume_checkpoint_path=$(CHECKPOINT_DIR)/instanovoplus-$(1)-200-steps/model_best.ckpt $(ARGS)
endef

## Train InstaNovo+ of release 1.2.x on 200 diffusion steps, then distil it to 20
train_instanovoplus_v1.2.0:
	$(call train_instanovoplus_version,v1.2.0)

## Train InstaNovo+ v1.3.0 on 200 diffusion steps, distil it to 20, then re-derive its suppressed residues
train_instanovoplus_v1.3.0:
	$(call train_instanovoplus_version,v1.3.0)
	$(MAKE) suppression_instanovoplus_v1.3.0

# InstaNovo+ gets its own option, low_recall_instanovoplus.yaml, since it can score residues differently from
# the transformer. Until that file exists, residues without enough evidence keep their setting in low_recall.yaml.
## Re-derive suppression/low_recall_instanovoplus.yaml from a distilled InstaNovo+ v1.3.0 checkpoint (CHECKPOINT=...)
suppression_instanovoplus_v1.3.0: CHECKPOINT ?= $(CHECKPOINT_DIR)/instanovoplus-v1.3.0/model_best.ckpt
suppression_instanovoplus_v1.3.0:
	$(INSTANOVO) diffusion predict --evaluation --no-refinement --data-path '$(SUPPRESSION_EVAL_DATA)' \
		--output-path $(dir $(CHECKPOINT))suppression_eval.csv instanovo_plus_model=$(CHECKPOINT) suppression=none
	$(PYTHON) scripts/derive_suppressed_residues.py --predictions $(dir $(CHECKPOINT))suppression_eval.csv \
		--checkpoint $(CHECKPOINT) --residues instanovo/configs/residues/v1.3.0.yaml \
		--dataset-config instanovo/configs/dataset/v1.3.0.yaml --threshold $(SUPPRESSION_THRESHOLD) \
		--current $(firstword $(wildcard $(SUPPRESSION_DIR)/low_recall_instanovoplus.yaml) $(SUPPRESSION_DIR)/low_recall.yaml) \
		--output $(SUPPRESSION_DIR)/low_recall_instanovoplus.yaml

#################################################################################
## Evaluation data																#
#################################################################################

.PHONY: download_nine_species_v2

## Download ProteoBench's nine-species v2 MGF (2.6 GB, unpacked to 6.4 GB) for inference=nine_species_v2
# The work is in the module, so it also runs where there is no make: python -m instanovo.scripts.download_nine_species_v2
download_nine_species_v2:
	uv run python -m instanovo.scripts.download_nine_species_v2 --data-dir $(INSTANOVO_DATA_DIR)

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

# `make help` lists every target with a `## ` description on the lines just above it. Lines starting with a single
# `#` may sit between the description and the target. A `## ` line between two rows of `#` is a section title.
define HELP_AWK
function add(name, text) {
	n++
	names[n] = name
	texts[n] = text
	if (length(name) > width) width = length(name)
}
FNR == 1 { doc = ""; if (NR > 1) add("", FILENAME) }
/^## / { doc = doc (doc == "" ? "" : " ") substr($$0, 4); next }
/^###/ {
	if (doc != "") { sub(/[ \t#]+$$/, "", doc); add("", doc) }
	doc = ""
	next
}
/^#/ || /^\.PHONY:/ { next }
/^[A-Za-z0-9_][A-Za-z0-9_.%-]*:([^=]|$$)/ {
	if (doc != "") { name = $$0; sub(/:.*/, "", name); add(name, doc) }
	doc = ""
	next
}
{ doc = "" }
END {
	printf "%sAvailable rules:%s\n", bold, off
	indent = width + 2
	pad = sprintf("%" indent "s", "")
	room = ncol - indent
	if (room < 30) room = 30
	for (i = 1; i <= n; i++) {
		if (names[i] == "") { printf "\n%s%s%s\n", bold, texts[i], off; continue }
		printf "%s%s%s%s", cyan, names[i], off, substr(pad, 1, indent - length(names[i]))
		words = split(texts[i], word, " ")
		used = 0
		for (j = 1; j <= words; j++) {
			if (used > 0 && used + 1 + length(word[j]) > room) { printf "\n%s", pad; used = 0 }
			if (used > 0) { printf " "; used++ }
			printf "%s", word[j]
			used += length(word[j])
		}
		printf "\n"
	}
}
endef
export HELP_AWK

.PHONY: help
help:
	@awk -v ncol="$$(tput cols 2>/dev/null || echo 80)" -v bold="$$(tput bold 2>/dev/null)" \
		-v cyan="$$(tput setaf 6 2>/dev/null)" -v off="$$(tput sgr0 2>/dev/null)" "$$HELP_AWK" $(MAKEFILE_LIST) \
	| more $(shell test $(shell uname) = Darwin && echo '--no-init --raw-control-chars')
