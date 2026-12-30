# Container image of ClimateEval, see docs/installation.md#containers
#
#   docker build --build-arg GIT_COMMIT="$(git rev-parse HEAD)" -t climateeval .

FROM ghcr.io/prefix-dev/pixi:0.87.0-noble@sha256:956c5b3640095935cec2f98e61decd53d2609dadda284e02b8d298e4ab53d4ab AS build

# The environment is not relocatable and ClimateEval is installed in editable
# mode, so this directory has to be the same in the final image.
WORKDIR /opt/climateeval
COPY pyproject.toml pixi.lock README.md LICENSE ./
COPY src ./src

# test-py313: ESMValTool release and test tools (used by the smoke test),
# without the development tools of the default environment.
#
# The image can be read-only, so compile the bytecode now. Some packages ship
# files that are not valid Python 3 (e.g. templates), hence the `|| true`.
RUN pixi install --frozen --environment test-py313 \
    && pixi shell-hook --frozen --environment test-py313 --shell bash > activate.sh \
    && (.pixi/envs/test-py313/bin/python -m compileall -q -j 0 \
        .pixi/envs/test-py313/lib/python3.13/site-packages src > /dev/null || true) \
    && chmod -R a+rX /opt/climateeval


FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979

COPY --from=build /opt/climateeval /opt/climateeval
COPY docker/entrypoint.sh /usr/local/bin/climateeval-entrypoint

RUN chmod 0755 /usr/local/bin/climateeval-entrypoint \
    && useradd --create-home --uid 1000 climateeval \
    && install --directory --owner climateeval /work

# Recorded in the provenance of the results (there is no git checkout here)
ARG GIT_COMMIT=""
ENV CLIMATEEVAL_GIT_COMMIT=${GIT_COMMIT} \
    PYTHONDONTWRITEBYTECODE=1
LABEL org.opencontainers.image.title="ClimateEval" \
      org.opencontainers.image.source="https://github.com/climate-federation/ClimateEval" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.revision="${GIT_COMMIT}"

USER climateeval
WORKDIR /work
ENTRYPOINT ["climateeval-entrypoint", "climateeval"]
CMD ["--help"]
