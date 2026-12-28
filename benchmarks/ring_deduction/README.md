# Arime Ring Deduction (`benchmarks/ring_deduction/`)

Clean-room, zero-dependency Rust Harbor 1.0 benchmark testing constrained logical deduction and active information gathering on a **10-sector cyclic ring** (`1,180` valid configurations, `5` object classes: `relay`, `node`, `fault`, `phantom`, `empty`).

- **Agent binary (`ring-deduct`):** exposes `rules`, `practice` (capped at 30 games), and `interactive` stdio JSONL mode (supports direct turn-by-turn LLM play). Both accept only seeds `0..=99999`; the hidden puzzles lie outside that range.
- **Verifier binary (`ring-deduct-eval`):** installed under `/usr/local/libexec/` and readable only by root, runs `/workspace/agent.py` over stdio JSONL on 50 hidden puzzles, emitting standard Harbor `/logs/verifier/reward.txt` and `reward.json`.
- **Separation:** the model works as the unprivileged user `agent`. The hidden seed is written only in `tests/test.sh`, which Harbor uploads after the model has finished, and `agent.py` runs without the rights to read it.
- **Reference oracle (`solution/csp_agent.py`):** exact CSP belief tracker with expected information-gain-per-time-unit planning (pure Python stdlib, `100%` solve rate on hidden suite).
