# One image definition, two roles (build arg ROLE):
#   ROLE=db      installs the LanceDB engine and the HTTP wrapper (the database container)
#   ROLE=client  installs only the benchmark client libraries (no database engine)
#
# LANCEDB_FROM_SOURCE=1 builds LanceDB from source for a generic x86-64 CPU (SSE4.2 only). The wheels on PyPI are built with
# AVX2/FMA/F16C (see .cargo/config.toml in the LanceDB repository) and crash with SIGILL ("Illegal instruction") on older CPUs,
# like the Xeon E5-2609 v2 of the course server. The build takes long (compiling all of LanceDB in Rust); on a normal CPU leave it at 0.
ARG ROLE=client
ARG LANCEDB_FROM_SOURCE=0

FROM python:3.12-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/
WORKDIR /workspace
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# --- LanceDB wheel: either nothing (use the wheel from PyPI) or built from source -------------------------------------------
FROM base AS wheel-0
RUN mkdir /wheels

FROM base AS wheel-1
ARG LANCEDB_VERSION=0.40.0
ARG CARGO_BUILD_JOBS=4
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev protobuf-compiler git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/root/.cargo/bin:$PATH"
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
RUN pip install --no-cache-dir maturin
RUN git clone --depth 1 --branch "v${LANCEDB_VERSION}" https://github.com/lancedb/lancedb.git /src
WORKDIR /src/python
# RUSTFLAGS from the environment replace the target-cpu=haswell flags of .cargo/config.toml. The toolchain version is
# pinned by /src/rust-toolchain.toml and installed by rustup on the first cargo call.
ENV RUSTFLAGS="-C target-cpu=x86-64-v2"
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS}
RUN maturin build --release --compatibility off --out /wheels \
    && ls -l /wheels

FROM wheel-${LANCEDB_FROM_SOURCE} AS wheels

# --- roles ---------------------------------------------------------------------------------------------------------------
FROM base AS role-client
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

FROM base AS role-db
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra db
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra db
# The self-built wheel (if any) replaces the LanceDB wheel from PyPI; then check that the engine loads on this CPU.
COPY --from=wheels /wheels /wheels
RUN if ls /wheels/*.whl > /dev/null 2>&1; then \
        uv pip install --python /workspace/.venv/bin/python --reinstall --no-deps /wheels/*.whl; \
    fi \
    && /workspace/.venv/bin/python -c "import lancedb; print('lancedb', lancedb.__version__, 'loads on this CPU')"

FROM role-${ROLE}
ENV PATH="/workspace/.venv/bin:$PATH"
ENV DATA_DIR=/data
ENV DB_URI=/db
ENV RESULTS_DIR=/results
