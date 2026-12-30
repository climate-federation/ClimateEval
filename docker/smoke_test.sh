#!/bin/bash
# Smoke test of the container image: docker/smoke_test.sh IMAGE
set -euo pipefail

image="$1"
repo="$(cd "$(dirname "$0")/.." && pwd)"

# Like Apptainer: read-only image and a user ID that the image does not know
run=(docker run --rm --read-only --tmpfs /tmp --user 12345:12345)

"${run[@]}" "${image}" --help
"${run[@]}" "${image}" suites list

# The tests are not part of the image; ClimateEval is imported from the image
"${run[@]}" --volume "${repo}:/repo:ro" --workdir /repo \
    --entrypoint climateeval-entrypoint "${image}" \
    python -m pytest -o addopts="" -p no:cacheprovider -q \
    tests/unit/test__cli.py \
    tests/unit/test__loader.py \
    tests/unit/test__utils.py \
    tests/unit/test__variable.py \
    tests/unit/diags/test__physics.py
