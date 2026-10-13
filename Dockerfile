# CorrBound (SIGMOD 2026) reproducibility image: Python 3.11 + pinned deps + HiGHS 1.7.2 + C/C++ builds.
#
#   docker compose build                               # or: docker build -t corrbound .
#   docker compose run --rm corrbound ./reproduce.sh --figures-only | --quick | --core | --full
#
# IMPORTANT: the C++ LP timing runner (src/corrbound/cpp_solver/corrbound_parallel), the native
# pipeline (src/corrbound/native) and, with WITH_SKETCHES=1, kwisehash are compiled with -march=native
# while the image is BUILT (HiGHS and LpFlow use generic flags). Build the image on the machine that
# runs it; an image built on another CPU may crash with "Illegal instruction". The native k-way kernels
# need x86-64 with AVX2: on other CPUs (e.g. ARM / Apple Silicon) the image is built WITHOUT
# libcorrnative.so, so only --figures-only is expected to work there (untested; see docs/DOCKER.md).
#
# Data: the STATS, DBLP and MCV CSVs are part of the repository (copied into the image). The IMDB CSVs
# (JOBlight, 3.7 GB) are downloaded on the first run by scripts/setup_data.sh into the volume mounted at
# /data/imdb, or bind-mounted from an existing copy (CORRBOUND_IMDB_DIR, see docker-compose.yml).
# The DuckDB databases, pickles, results, figures and tables live in volumes (docker-compose.yml).
# Full instructions, disk/RAM needs: docs/DOCKER.md.
FROM python:3.11-bookworm

# 1 = also install the optional CorrBound-s dependencies (CPU torch 2.5.1 + kwisehash, cloned from
# GitHub at a pinned commit; non-commercial license, see docs/SKETCHES.md). Needed for --with-sketches
# and --full; without it, scripts/setup_sketches.sh reinstalls them inside the container on every
# --with-sketches run (the container is removed after each run).
ARG WITH_SKETCHES=0
# HiGHS tag cloned by scripts/build_cpp.sh (the paper used 1.7.2)
ARG HIGHS_TAG=v1.7.2

# Build tools (git/g++/make/curl are already in python:3.11-bookworm; listed for clarity).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates cmake curl g++ gcc git make procps \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Python dependencies first (cached layer): a venv at the path every script defaults to (.venv).
COPY requirements.txt /workspace/requirements.txt
RUN python -m venv /workspace/.venv \
 && /workspace/.venv/bin/pip install --no-cache-dir --upgrade pip \
 && /workspace/.venv/bin/pip install --no-cache-dir -r /workspace/requirements.txt

# The repository (see .dockerignore: no .venv, data/duckdb, IMDB, pickles, build outputs, results).
COPY . /workspace
RUN chmod 0755 reproduce.sh scripts/*.sh src/corrbound/native/build.sh \
 && /workspace/.venv/bin/pip install --no-cache-dir --no-deps -e /workspace

# HiGHS (clone + build) + nlohmann/json + C++ LP runner + LpFlow, then the native pipeline (-march=native).
# Without AVX2 the native build exits with code 3 and the image is built without it (see above); any
# other failure of the native build fails the image build.
RUN HIGHS_TAG="${HIGHS_TAG}" scripts/build_cpp.sh \
 && { bash src/corrbound/native/build.sh || { rc=$?; if [ "$rc" -eq 3 ]; then \
        echo "WARNING: native pipeline not built (no AVX2: build.sh exit code 3)"; else exit "$rc"; fi; }; }

# Optional: CorrBound-s dependencies (torch CPU + kwisehash).
RUN if [ "${WITH_SKETCHES}" = "1" ]; then scripts/setup_sketches.sh; fi

# commit of the checkout (.git is not in the build context): reproduce.sh prints it in every log header.
# docker-compose.yml passes ${GIT_COMMIT:-unknown}; set it with GIT_COMMIT=$(git rev-parse --short HEAD).
# Declared here, after the RUN layers, so that a new commit does not invalidate their build cache.
ARG GIT_COMMIT=unknown
# reproduce.sh: Docker mode (no setup_env; IMDB CSVs in /data/imdb), headless plots, unbuffered logs.
ENV PATH=/workspace/.venv/bin:${PATH} \
    CORRBOUND_GIT_COMMIT=${GIT_COMMIT} \
    CORRBOUND_DOCKER=1 \
    CORRBOUND_IMDB_CACHE=/data/imdb \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# `docker run IMAGE --quick` runs ./reproduce.sh --quick; `docker run IMAGE ./reproduce.sh --quick` and
# `docker run -it IMAGE bash` run the given command; no arguments = ./reproduce.sh --core.
ENTRYPOINT ["/workspace/scripts/docker_entrypoint.sh"]
CMD ["--core"]
