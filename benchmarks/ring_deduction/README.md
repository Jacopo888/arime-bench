# Arime Ring Deduction (`benchmarks/ring_deduction/`)

Clean-room, zero-dependency Rust Harbor 1.0 benchmark testing constrained logical deduction and active information gathering on an **original 10-sector cyclic ring** (`1,180` valid configurations, `5` object classes: `relay`, `node`, `fault`, `phantom`, `empty`).

- **Agent binary (`ring-deduct`):** exposes `rules`, `practice` (capped at 30 games), and `interactive` stdio JSONL mode (supports direct turn-by-turn LLM play).
- **Verifier binary (`ring-deduct-eval`):** installed only under `/usr/local/libexec/`, runs `/workspace/agent.py` over stdio JSONL across 50 unseen hidden puzzles (`seed = 920001`), emitting standard Harbor `/logs/verifier/reward.txt` and `reward.json`.
- **Reference oracle (`solution/csp_agent.py`):** exact CSP belief tracker with expected information-gain-per-time-unit planning (pure Python stdlib, `100%` solve rate on hidden suite).
