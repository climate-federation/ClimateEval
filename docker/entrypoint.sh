#!/bin/bash
# Run a command in the ClimateEval environment of the container.
set -e

# With Apptainer or `docker run --user`, the user is unknown when the image is
# built: there may be no (writable) home directory for caches and downloads.
if [[ ! -d "${HOME:-}" || ! -w "${HOME}" ]]; then
    HOME="$(mktemp -d)"
    export HOME
    echo "No writable home directory, using ${HOME}" >&2
fi

# Python packages of the host user must not leak into the container
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME

# shellcheck source=/dev/null
source /opt/climateeval/activate.sh

exec "$@"
