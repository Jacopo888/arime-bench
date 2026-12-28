# Standard Harbor build context is `environment/`:
#   docker build environment/ -t spire5-wsp
FROM rust:1.86-slim-bookworm AS builder

WORKDIR /build/engine
COPY engine/Cargo.toml ./
COPY engine/src ./src

RUN cargo build --release --bins

FROM python:3.11-slim-bookworm

COPY --from=builder /build/engine/target/release/spire5 /usr/local/bin/spire5
COPY --from=builder /build/engine/target/release/spire5-eval /usr/local/libexec/spire5-eval
RUN chmod +x /usr/local/bin/spire5 /usr/local/libexec/spire5-eval && mkdir -p /workspace

WORKDIR /workspace
CMD ["bash"]
