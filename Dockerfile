FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/

WORKDIR /workspace

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Set to 1 to also install FastAPI/uvicorn/httpx for the HTTP side experiment
ARG WITH_SERVER=0

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project $( [ "$WITH_SERVER" = "1" ] && echo --extra server )

# Copy source code and install the project (registers the 'db' CLI script)
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev $( [ "$WITH_SERVER" = "1" ] && echo --extra server )

ENV PATH="/workspace/.venv/bin:$PATH"

# One thread per numeric library so the engine's own thread pool is the only parallelism
ENV OMP_NUM_THREADS=1
ENV DATA_DIR=/data
ENV DB_URI=/db
ENV RESULTS_DIR=/results
