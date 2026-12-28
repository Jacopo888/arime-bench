# Standard Harbor build context is `environment/`:
#   docker build environment/ -t spire-team-wsp
FROM rust:1.86-slim-bookworm AS builder

WORKDIR /build/engine
COPY engine/Cargo.toml ./
COPY engine/src ./src

RUN cargo build --release --bins

FROM python:3.11-slim-bookworm

COPY --from=builder /build/engine/target/release/spire-team /usr/local/bin/spire-team
COPY --from=builder /build/engine/target/release/spire-team-eval /usr/local/libexec/spire-team-eval
RUN chmod +x /usr/local/bin/spire-team /usr/local/libexec/spire-team-eval && mkdir -p /workspace

WORKDIR /workspace
CMD ["bash"]
