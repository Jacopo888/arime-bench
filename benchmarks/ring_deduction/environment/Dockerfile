# Standard Harbor build context is `environment/`:
#   docker build environment/ -t ring-deduction
FROM rust:1.86-slim-bookworm AS builder

WORKDIR /build/engine
COPY engine/Cargo.toml ./
COPY engine/src ./src

RUN cargo build --release --bins

FROM python:3.11-slim-bookworm

COPY --from=builder /build/engine/target/release/ring-deduct /usr/local/bin/ring-deduct
COPY --from=builder /build/engine/target/release/ring-deduct-eval /usr/local/libexec/ring-deduct-eval
# The model works as the unprivileged user `agent` (see task.toml); only root can read the verifier.
RUN chmod 755 /usr/local/bin/ring-deduct \
    && chmod 700 /usr/local/libexec/ring-deduct-eval \
    && useradd --create-home agent \
    && install -d -o agent -g agent /workspace

WORKDIR /workspace
CMD ["bash"]
