#!/usr/bin/env bash
# Entrypoint of the CorrBound Docker image (Dockerfile).
#   docker run IMAGE                      -> ./reproduce.sh (all experiments)
#   docker run IMAGE --quick [...]        -> ./reproduce.sh --quick [...]
#   docker run IMAGE ./reproduce.sh ...   -> runs the given command (as docker compose run does)
#   docker run -it IMAGE bash             -> a shell in /workspace
set -e
cd /workspace
if [ $# -eq 0 ]; then
  exec ./reproduce.sh
fi
case "$1" in
  -*) exec ./reproduce.sh "$@" ;;
  *) exec "$@" ;;
esac
