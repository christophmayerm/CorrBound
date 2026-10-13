# PostgreSQL 13 + pg_hint_plan for CorrBound's end-to-end evaluation (paper Fig. 5, Table 3).
#
# The paper used PostgreSQL 13.14 with pg_hint_plan (PG13 branch) and the memory settings in
# postgresql.paper.conf. Build context = this directory (small); the IMDB CSVs and the SQL
# scripts are bind-mounted at run time (see docs/POSTGRES.md):
#
#   docker build -t corrbound-pg13 docker/postgres
#   docker run -d --name corrbound-pg13 --shm-size=8g -p 127.0.0.1:5433:5432 \
#     -e POSTGRES_PASSWORD=corrbound \
#     -v "$(readlink -f data/datasets/imdb)":/data/imdb:ro \
#     -v "$PWD/data/sql_scripts/postgres":/opt/corrbound/sql:ro \
#     -v corrbound-pg13-data:/var/lib/postgresql/data \
#     corrbound-pg13
#
# Base image: Debian bookworm, PostgreSQL 13.23 (last 13.x) from apt.postgresql.org; PG_MAJOR and
# PG_VERSION are set by the base image. For the paper's exact minor version use
#   docker build --build-arg PG_IMAGE=postgres:13.14-bookworm -t corrbound-pg13 docker/postgres
ARG PG_IMAGE=postgres:13-bookworm
FROM ${PG_IMAGE}

# Tag (or branch, e.g. PG13 = the moving PG13 branch) of https://github.com/ossc-db/pg_hint_plan.
# REL13_1_3_11 = the latest pg_hint_plan release for PostgreSQL 13, the current head of the PG13 branch
# (pinned so that rebuilds are repeatable).
ARG PG_HINT_PLAN_REF=REL13_1_3_11

# Build pg_hint_plan with PGXS. pg_config + PGXS come with postgresql-client-13 (already in the
# image); postgresql-server-dev-13 adds the server headers, pinned to the server's exact version
# ($PG_VERSION, set by the base image). Versions no longer in apt.postgresql.org (e.g. 13.14) are
# taken from apt-archive.postgresql.org. with_llvm=no: no JIT bitcode (not needed).
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates git make gcc libc6-dev; \
    if ! apt-get install -y --no-install-recommends "postgresql-server-dev-${PG_MAJOR}=${PG_VERSION}"; then \
        . /etc/os-release; \
        echo "deb [ signed-by=/usr/local/share/keyrings/postgres.gpg.asc ] https://apt-archive.postgresql.org/pub/repos/apt ${VERSION_CODENAME}-pgdg-archive main" \
            > /etc/apt/sources.list.d/pgdg-archive.list; \
        apt-get update; \
        apt-get install -y --no-install-recommends "postgresql-server-dev-${PG_MAJOR}=${PG_VERSION}"; \
    fi; \
    git clone --depth 1 --branch "${PG_HINT_PLAN_REF}" https://github.com/ossc-db/pg_hint_plan.git /tmp/pg_hint_plan; \
    make -C /tmp/pg_hint_plan PG_CONFIG="/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config" with_llvm=no; \
    make -C /tmp/pg_hint_plan PG_CONFIG="/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config" with_llvm=no install; \
    test -f "$(/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config --pkglibdir)/pg_hint_plan.so"; \
    rm -rf /tmp/pg_hint_plan /etc/apt/sources.list.d/pgdg-archive.list; \
    apt-get purge -y --auto-remove git make gcc libc6-dev "postgresql-server-dev-${PG_MAJOR}"; \
    rm -rf /var/lib/apt/lists/*

# Paper settings + pg_hint_plan preload, appended to the sample that initdb copies into the
# new data directory (the official image keeps it at this path).
COPY postgresql.paper.conf /tmp/postgresql.paper.conf
RUN set -eux; \
    cat /tmp/postgresql.paper.conf >> /usr/share/postgresql/postgresql.conf.sample; \
    rm /tmp/postgresql.paper.conf; \
    grep -q "^session_preload_libraries = 'pg_hint_plan'" /usr/share/postgresql/postgresql.conf.sample

# First start with an empty data directory: create + load imdb (and imdblight) from /data/imdb.
COPY initdb/10-corrbound-imdb.sh /docker-entrypoint-initdb.d/10-corrbound-imdb.sh
RUN chmod 0755 /docker-entrypoint-initdb.d/10-corrbound-imdb.sh

ENV IMDB_DIR=/data/imdb \
    CORRBOUND_SQL_DIR=/opt/corrbound/sql \
    CORRBOUND_CREATE_IMDBLIGHT=1
