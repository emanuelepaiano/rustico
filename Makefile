# Scorciatoie per compilare, provare e confezionare rustico. `make help` elenca i comandi.
# Le variabili di build (CUDA_ARCHS, NVCC, CUDA_PATH, RUSTICO_NVRTC) sono quelle di AGENTS.md.

.DEFAULT_GOAL := help
.PHONY: help check build cpu nvrtc install test test-cpu lint fmt docker run-docker

help:    ## questo elenco
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/^([a-z-]+): *.*## (.*)/  make \1|\2/' | column -t -s '|'

check:   ## controlla i prerequisiti (cargo, nvcc, GPU, RAM) senza compilare
	scripts/build.sh --check

build:   ## compila in release (rileva GPU e architettura da solo)
	scripts/build.sh

cpu:     ## compila solo per CPU, senza CUDA
	scripts/build.sh --cpu

nvrtc:   ## compila CUDA senza nvcc (kernel compilati all'avvio)
	scripts/build.sh --nvrtc

install: ## compila e copia il binario in ~/.local/bin
	scripts/build.sh --install

test:    ## test del workspace (con GPU se presente)
	cargo test --workspace --release

test-cpu: ## test senza CUDA (come la CI)
	cargo test --workspace --release --no-default-features

lint:    ## controllo di formattazione e clippy -D warnings
	cargo fmt --all --check
	cargo clippy --workspace --all-targets -- -D warnings

fmt:     ## formatta il codice
	cargo fmt --all

docker:  ## costruisce l'immagine rustico:latest (serve il gruppo docker)
	docker build -f docker/Dockerfile -t rustico .

run-docker: ## avvia il container: make run-docker MODELS=/cartella/reale MODEL=file-00001-of-00002.gguf [SPLIT=/models/x.gguf] [PROFILE=coding]
	@test -n "$(MODELS)" -a -n "$(MODEL)" || { echo "uso: make run-docker MODELS=/cartella/reale MODEL=file.gguf [SPLIT=/models/altro.gguf]"; exit 2; }
	docker run --rm --gpus all -p 8080:8080 -v "$(MODELS)":/models:ro -v rustico-cache:/cache \
	  rustico serve --model /models/$(MODEL) $(if $(SPLIT),--split $(SPLIT)) --host 0.0.0.0 --profile $(or $(PROFILE),coding)
