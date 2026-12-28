# Standard Harbor build context is `environment/`:
#   docker build environment/ -t ring-deduction-turns
FROM rust:1.86-slim-bookworm AS builder

WORKDIR /build/engine
COPY engine/Cargo.toml engine/Cargo.lock ./
COPY engine/src ./src

RUN cargo build --release --bins

FROM python:3.11-slim-bookworm

COPY --from=builder /build/engine/target/release/play /usr/local/bin/play
COPY --from=builder /build/engine/target/release/play-report /usr/local/libexec/play-report
COPY hidden_seed /var/lib/play/seed
# The model works as the unprivileged user `agent` (see task.toml). `play` is setuid root and not
# readable: it is the only way to the puzzles, and every move it accepts is written to a log.
RUN touch /var/lib/play/moves.log \
    && chmod 700 /var/lib/play /usr/local/libexec/play-report \
    && chmod 600 /var/lib/play/seed /var/lib/play/moves.log \
    && chmod 4711 /usr/local/bin/play \
    && useradd --create-home agent \
    && install -d -o agent -g agent /workspace

WORKDIR /workspace
CMD ["bash"]
