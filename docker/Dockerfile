# syntax=docker/dockerfile:1.7
# rustico: devel (nvcc, cargo) -> runtime (CUDA runtime libs, solo il binario).
#
#   docker build -f docker/Dockerfile -t rustico .
#   docker build -f docker/Dockerfile --build-arg CUDA_ARCHS=86,89 -t rustico .
#
# CUDA_ARCHS: architetture dei kernel (lista separata da virgole, default 86 = RTX 30xx).
# Il driver NVIDIA arriva dall'host (NVIDIA Container Toolkit); l'immagine contiene solo le
# librerie CUDA runtime (cudarc le carica a runtime con dynamic-loading).

ARG CUDA_VERSION=12.8.1
ARG UBUNTU=ubuntu24.04

# ---- chef: cargo + cargo-chef sopra l'immagine devel ----
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS chef
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config cmake ninja-build git python3 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable \
    && cargo install cargo-chef --locked
WORKDIR /src

# ---- planner: lista delle dipendenze (cambia solo quando cambiano i Cargo.toml) ----
FROM chef AS planner
COPY . .
RUN cargo chef prepare --recipe-path recipe.json

# ---- builder: dipendenze in cache, poi il codice ----
FROM chef AS builder
ARG CUDA_ARCHS=86
ENV CUDA_ARCHS=${CUDA_ARCHS}
COPY --from=planner /src/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json \
    -p rustico-cli --no-default-features --features "zstd cuda"
COPY . .
RUN cargo build --release --locked -p rustico-cli --no-default-features --features "zstd cuda" \
    && strip target/release/rustico

# ---- runtime ----
FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU} AS runtime
# L'immagine runtime di NVIDIA contiene già cuBLAS e NVRTC (pacchetti "held": reinstallarli fa fallire apt).
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
# Utente non root; /models (GGUF, sola lettura) e /cache (KV su disco, statistiche, n-gram).
RUN useradd --system --uid 10001 --home-dir /cache --shell /usr/sbin/nologin rustico \
    && mkdir -p /models /cache && chown rustico /cache
COPY --from=builder /src/target/release/rustico /usr/local/bin/rustico
USER rustico
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    RUSTICO_MODELS=/models \
    RUSTICO_CPU_SPIN_US=0
VOLUME ["/models", "/cache"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["rustico"]
# Il modello va indicato: docker run … rustico serve --model /models/x.gguf --host 0.0.0.0
CMD ["--help"]
