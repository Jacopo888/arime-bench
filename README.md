# Arime Bench — Public Preview & Harbor Benchmarks

**Live provisional results & methodology:** [https://arime-labs.pages.dev](https://arime-labs.pages.dev)  
**Contact:** `jacopodabundo@gmail.com`

**Arime Bench** is an independent, deterministic, anti-contamination evaluation suite built in pure Rust and packaged in the [Harbor](https://harborframework.com/) container format. It measures frontier agentic capabilities where static evaluations saturate quickly:

1. **Parametric Long-Horizon Strategy & Interactive Rule Discovery** — deterministic Rust referees (no legal-move list provided) varying theme, economy, and hidden mechanics independently.
2. **Multi-Agent Partial-Information Cooperation & Adversarial Dynamics** — split-information cooperative play under strict message caps plus 2v2 cooperative-adversarial play.
3. **Zero-Gradient Weight-Space Programming (WSP) & Multi-Agent WSP** — frontier models analytically compile the static `f32` weights of frozen 1-ply neural networks directly from the rules (zero gradient descent, zero RL rollouts, zero tree search in inference), scored on calibrated Elo vs. parameter count and LZMA compressed size with static purity and Gaussian perturbation audits.

> **Split Hygiene Notice:** This repository contains **only the open public preview split** (our three standalone clean-room Harbor tasks—1v1 WSP, 2v2 Multi-Agent WSP, and 10-sector Ring Deduction—reference analytical oracles, deterministic verifiers, and aggregated public preview results). All private holdout splits—unseen seeds, parameter families, and unpublished themes planned for Kaggle Benchmarks—remain strictly sealed and are not included in this repository.

---

## Included Harbor Benchmarks

| Benchmark | Path | Task Type | Verifier Suite | Reference Oracle |
|---|---|---|---|---|
| **1v1 Spire WSP** | [`benchmarks/spire5_wsp/`](benchmarks/spire5_wsp/) | Single-agent zero-gradient neural compilation (`<=50k` params) | 500 swapped games (`random` → `minimax3`) + perturbation audit | `solution/solve.sh` (`1733 Elo`, `400 B`) |
| **2v2 Parametric Spire WSP** | [`benchmarks/spire_team_wsp/`](benchmarks/spire_team_wsp/) | Paired 1-Agent Solo vs. 2-Agent Coordinated neural compilation (`<=50k` params/seat) | 120 swapped games (`random` → `tactical2`) + 200-game H2H + perturbation audit | `solution/solve.sh` (`1208` / `1298 Elo`) |
| **10-Sector Ring Deduction** | [`benchmarks/ring_deduction/`](benchmarks/ring_deduction/) | Interactive / programmatic partial-information cyclic CSP deduction (`1,180` valid rings, 5 classes) | 50 hidden puzzles, kept out of the agent's practice range, budget `18` time units (`0/50` random & probe+guess baselines) | `solution/solve.sh` (`50/50`, `reward=0.810`, `11.60` avg time; `100/100` OOS) |

All three benchmarks ship **zero-dependency Rust engines** compiled into two strictly separated binaries:
- Agent-visible CLI (`spire5` / `spire-team` / `ring-deduct`): `inspect` or `rules`, bounded `practice`, and `match` or `interactive` stdio play.
- Verifier-only binary (`/usr/local/libexec/spire5-eval` / `spire-team-eval` / `ring-deduct-eval`): hidden evaluation suites/ladders, perturbation audits, and Harbor `/logs/verifier/reward.txt` + `reward.json` emission.

The model works as the unprivileged user `agent` and practises only on seeds `0..=99999`. It cannot read the verifier binary, and `tests/`, which holds the hidden seed, is uploaded after it has finished.

---

## Headline 3-Lab High-Effort Results (`benchmarks/spire_team_wsp/`)

All models evaluated at `effort = high` on the exact same game and exact same 120 hidden games (`seed = 910001`, calibrated MLE Elo anchors `random=1000`, `greedy=1450`, `tactical1=1625`, `tactical2=1920`, Fisher 95% CI). Full mechanistic breakdown in [`docs/wsp_forensic_analysis.md`](docs/wsp_forensic_analysis.md) and raw tables in [`results/`](results/).

| Model / Pairing (`high`) | **1-Agent Solo** Elo (`t2`% · params) | **2-Agent Team** Elo (`t2`% · params) | 200g H2H Team vs. Own Solo |
|---|---:|---:|---:|
| **GPT-6.3 Astra** | **2215 ± 149** (`86.7%` · `23.5k`) | **2215 ± 149** (**`93.3%`** · `57.2k`) | `89–111` (**−38 Elo**, NS) |
| **Claude Opus 5.6** | 1878 ± 90 (`40.0%` · `32.5k`) | 1705 ± 82 (`13.3%` · `35.4k`) | `55–145` (**−167 Elo**) |
| **Gemini 4 Neon** | 1866 ± 89 (`46.7%` · `18.2k`) | 1715 ± 82 (`26.7%` · `40.6k`) | `58–142` (**−155 Elo**) |
| **Claude Opus 5.5** | 1787 ± 85 (`36.7%` · `14.6k`) | 1411 ± 84 (`0.0%` · `47.6k`) | `24–176` (**−343 Elo**) |
| **Co-op `Neon P0 + Opus 5.6 P1`** | *(Zero-shot Solo pair: **1985 ± 100** · `60.0%`)* | **1685 ± 81** (`26.7%` · `33.5k`) | `−159` vs. Neon / `−130` vs. O56h |
| **Zero-shot Solo Pair `Astra + Neon`** | — | **2109 ± 121** (`83.3%` · `41.7k`) | `129–71` vs. Neon / `75–125` vs. Astra |
| *Analytical reference oracle* | 1208 ± 95 (`3.3%` · `13.5k`) | 1298 ± 90 (`0.0%` · `27.0k`) | `98–102` (`−7 Elo`) |

**Key Finding — Semantic Contracts vs. Premature Formula Lock-In:**  
When two separate agents negotiate a text contract before compiling weights independently, locking premature channel schemas or unverified weight formulas causes a **−155 to −343 Elo decentralization tax** (and **−300 Elo** for co-coordinated `Neon + Opus 5.6` vs. pairing their uncoordinated Solo nets zero-shot!). GPT-6.3 Astra avoided this tax by locking only lexicographic tactical invariants, freeing both seats to invent stronger circuits (`93.3%` vs. 2-ply minimax).

---

## Quickstart (Build & Verify Locally)

### 1. Build & Test All Three Zero-Dependency Rust Engines
```bash
cargo test --manifest-path benchmarks/spire5_wsp/environment/engine/Cargo.toml
cargo test --manifest-path benchmarks/spire_team_wsp/environment/engine/Cargo.toml
cargo test --manifest-path benchmarks/ring_deduction/environment/engine/Cargo.toml
```

### 2. Run Reference Oracles + Harbor Verifiers Locally
```bash
# 2v2 Spire WSP
cargo build --release --bins --manifest-path benchmarks/spire_team_wsp/environment/engine/Cargo.toml
OUT_DIR=/tmp/wsp_demo bash benchmarks/spire_team_wsp/solution/solve.sh
WORKSPACE=/tmp/wsp_demo VERIFIER_OUT=/tmp/wsp_logs \
  SPIRE_TEAM_EVAL_BIN=benchmarks/spire_team_wsp/environment/engine/target/release/spire-team-eval \
  EVAL_PAIRS=5 bash benchmarks/spire_team_wsp/tests/test.sh

# 10-Sector Ring Deduction (50 hidden puzzles)
cargo build --release --bins --manifest-path benchmarks/ring_deduction/environment/engine/Cargo.toml
AGENT_PATH=/tmp/ring_agent.py bash benchmarks/ring_deduction/solution/solve.sh
AGENT_PATH=/tmp/ring_agent.py VERIFIER_OUT=/tmp/ring_logs \
  RING_DEDUCT_EVAL_BIN=benchmarks/ring_deduction/environment/engine/target/release/ring-deduct-eval \
  bash benchmarks/ring_deduction/tests/test.sh
```

### 3. Build Harbor Docker Containers
```bash
docker build benchmarks/spire5_wsp/environment/ -t arime-spire5-wsp
docker build benchmarks/spire_team_wsp/environment/ -t arime-spire-team-wsp
docker build benchmarks/ring_deduction/environment/ -t arime-ring-deduction
```

### 4. Run a Task End to End with Harbor
```bash
pip install harbor

# Reference solution
harbor run -p benchmarks/ring_deduction -a oracle -e docker

# A model through its provider's API
export ANTHROPIC_API_KEY=...
harbor run -p benchmarks/ring_deduction -a terminus-2 -m anthropic/claude-sonnet-5-6 -e docker
```
The container has network access only while Harbor installs the agent. While the model works, the container is offline.

Checked on 28 December 2026 with Harbor `0.31.0` and Docker `29.1.3`: the reference oracle scores `0.459` on `spire5_wsp`, `0.152` on `spire_team_wsp` (Solo) and `0.810` on `ring_deduction`.

---

## License

MIT License — see [`LICENSE`](LICENSE). The code and rule texts in this repository were written for this project and contain no third-party code or artwork.
