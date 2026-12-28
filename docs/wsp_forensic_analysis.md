# Forensic Audit: Why GPT-6.3 Astra Hits 2215 Elo & Avoids the Multi-Agent Decentralization Tax

> [!IMPORTANT]
> Synthesized from 3 parallel read-only audits across all `high`-effort Solo & 2-Agent generator scripts, coordination contracts (`coordination_*.json`), sandbox execution logs (`agent_stream.jsonl`), `8,200+` swapped tournament games, canonical forward-pass invariant probes, and all 3 Direct 2v2 live game transcripts archived from our December 2026 3-lab evaluation campaign.

---

## 1. Headline Numbers (Exact Same Game, Exact Same 120 Hidden Games, `seed=910001`)

| Lab / Entry (`high` effort) | Solo Elo (±95% CI · `t2`%) | 2-Agent Team Elo (`t2`%) | Self-Paired `P0×2` / `P1×2` STR | H2H Team vs Own Solo (`200g`) | Root Mechanism |
|---|---:|---:|---:|---:|---|
| **GPT-6.3 Astra** | **2215 ± 149** (`86.7%`) | **2215 ± 149** (**`93.3%`**) | `0.930` / `0.887` (`Team 0.940`) | `89–111` (**−38 Elo**, NS) | **Semantic contract** freed both nets to upgrade to exact directional reach (`+0.010` synergy). |
| **Gemini 4 Neon** | 1866 ± 89 (`46.7%`) | 1715 ± 82 (`26.7%`) | `0.688` / **`0.465`** (`Team 0.558`) | `58–142` (**−155 Elo**) | **P1 Lockdown collapse:** inverted ply-2 win vs ply-3 threat (`−5861`), abandoned central ridge, dropped 3-ply relays. |
| **Claude Opus 5.6** | 1878 ± 90 (`40.0%`) | 1705 ± 82 (`13.3%`) | `0.578` / `0.515` (`Team 0.542`) | `55–145` (**−167 Elo**) | **Contract amputation:** deleted Solo's 32-ch exact reach & relays; locked non-monotonic `HV/CV`; P1 merged `next`/`far`. |
| **Claude Opus 5.5** | 1787 ± 85 (`36.7%`) | 1411 ± 84 (`0.0%`) | **`0.163`** / `0.305` (`Team 0.237`) | `24–176` (**−343 Elo**) | **Cargo-cult shared trunk:** P0 had zero `me@5` slot (`0/29` wins taken, `79` climb refusals); P1 inverted fork vs far-threat. |
| **Co-op `Neon P0 + Opus 5.6 P1`** | *(Uncoord. Solo pair: **1985 Elo / 60% `t2`**)* | **1685 ± 81** (`26.7%`) | `0.528` / `0.557` (`Team 0.533`) | `−159` vs Neon / `−130` vs O56h | **Lowest-common-denominator amputation (−300 Elo vs Solos):** deleted both labs' relays & reach; locked broken `CLIMB=[1,3,10,40]` + `"skip wins"` trap. |

---

## 2. Why GPT-6.3 Astra Crushed Solo Compilation (+151 to +280 Elo H2H in 23.5k Params)

Astra's `215`-line pure-stdlib compiler (`astra_high/generate.py`) beat Solo Neon `141–59` (`+151 Elo`), Solo Opus 5.6 `154–46` (`+209 Elo`), and Solo Opus 5.5 `167–33` (`+280 Elo`), finishing cleanly (`rc=0`, `599.3s`, `8,190` reasoning tokens vs Neon's `53,873`):

1. **Canonical Exact Legal-Move Tensor (`land[r][0..5]`, 24 `conv2` ch) + Dense Non-Linear Head (`hidden=71`):** From one shared 24-ch legal-step map, `fc1` simultaneously derives (a) 32 binary highest-reachable-elevation thresholds, (b) 5-tier convex immobilization ramps for **all 4 seats** (`stuck = [3500, 180k, 2M, 6500]`), (c) zero-extra-channel exact distinct-cell forks `steps[5] - peak(land[r][5])` (`generate.py:187`), and (d) exact terminal wins (`+2M`).
2. **Asymmetric Pre-Threat Runner Contestation (`exposed[r]` + `routes[r]`):** Against 2-ply minimax (`86.7%` vs `36.7–46.7%` for rivals), Astra penalizes uncontested enemy runners nearly `2×` harder than it rewards its own (`1.34/1.25` vs `0.63/0.78`), and values **level steps (`2.05`) > climbs (`1.55`)** inside `routes` to model vacate-origin builds. On canonical probes, stepping a defender into range of an uncontested `next_opp@3` yields **`+0.96 H4`** (`+1.29 H4` vs `next_opp@4` adj `E4`) in Astra vs **`+0.01 H4`** in Neon, **`+0.06 H4`** in Opus 5.6, and **`0.00 H4`** in Opus 5.5.
3. **4-Channel Height-Discounted `approach[r]` (`generate.py:76-78, 121-130`):** Solves the reachability budget tradeoff cleanly—Opus 5.6 spent 32 `conv1` channels on directional reach (forcing `me+pa`/`nx+fa` merges and hitting `3.13M` FLOPs + `780s` SIGKILL before promoting `c3/c4`), while Neon used height-blind `r_land` (`−45,300` false-positive alley-oop panics behind walls). Astra's `min(approach>0) = 0.24` with `-9*reply` guarantees `9×0.24 = 2.16 > 2`, giving a sound integer uncappable-threat veto in 4 channels.
4. **Concave Multi-Piece Development + Teammate Ladder Synergy (`power[r]`):** `0.37*sum + 0.63*max` plus `ring(8*approach[ally] + 16*at[ally])` (`+0.070 H4` at dist 2)—no other lab encodes teammate approach synergy.
5. **Engineering Discipline vs. Verified Bugs in Rival Solo Nets:**
   - **Astra:** 5 monotonic revisions gated by `32–40g` swapped `spire-team match` (`base -> routes +64 -> guard +51 -> final +17`) + brute-force Python unit tests verifying every circuit.
   - **Claude Opus 5.6 High (`weights_solo.json == c2.json`, stale!):** Hit `780s` SIGKILL 11s after editing `c3/c4` (missing centrality & vacate-relays); evaluated `c2.json` contains an **uncapped `T5free_pa` priority-inversion suicide** (`+1019` above clean board even while conceding an immediate 1-ply `next_opp` win!), zero `partner` immobilization gate (`+44.40` when partner trapped), and a broken `FA54` gate (`-350` phantom penalties).
   - **Gemini 4 Neon:** Burned `335.9s` (`41,979` thinking tokens) *before writing v1*, ran zero unit tests and zero `match` checks; left **buggy `partner_trap_h34`** omitting `empty_h5` (firing **`-120,000`** on winning `h=4->5` moves—verified verbatim in its Seed 210 Ply 75 trace!) and buggy `next_opp_trap_h34` missing `+5M` immobilization wins (`-542.5` vs Astra `+1,999.7`).
   - **Claude Opus 5.5:** Strictly 1×1 `conv1` (zero 5×5 RF / reachability), uncapped `z3` partner-fork priority-inversion suicide (`+1,240` while losing next ply), zero `partner` immob gate (`-43.0`), zero `0->1` climbs.

---

## 3. Root Cause of the Decentralization Tax: Semantic Contracts vs. Premature Formula Lock-In

```mermaid
flowchart LR
  A["3-Turn Coordination Dialogue"] --> B["Semantic Contract (Astra)"]
  A --> C["Premature Formula / Schema Lock-In (Neon, Opus 5.6, Opus 5.5, Co-op)"]
  B --> D["Free Circuit Innovation (Parabolic Height + 16-Dir Reach P0, no_followup P1)"]
  D --> E["True Synergy: 2215 Elo · 93.3% vs t2 (-38 Elo gap)"]
  C --> F["Circuit Amputation + Unverified Bugs Locked into Spec"]
  F --> G["Garbage-In, Formally-Verified-Out (Unit Tests Verify Buggy Contract)"]
  G --> H["Collapse: -155 to -343 Elo vs Own Solo · -300 Elo Co-op vs Solo Pair"]
```

- **Why Astra Achieved True Synergy (`0.940` Team vs `0.930` P0×2 / `0.887` P1×2, `93.3%` vs `tactical2`):**
  Astra's contract locked ONLY lexicographic priority order and semantic goals (`"legal-access features where feasible"`, `"dynamic roles"`). Both seats independently **upgraded beyond Solo**: `astra_high/p0/generate_p0.py` compressed 6 empty heights into 2 parabolic channels (`X=h+1, Y=X²`) recovered via tangent tests in `conv2`, freeing `conv1` for **16-channel exact directional reach** (both enemies) + base-3 distinct mobility; `astra_high/p1/generate_p1.py` added exact 8-dir `next_opp` reach plus `no_followup` & `handoff` anti-minimax circuits (`90.0%` vs `tactical2` self-paired!).
- **Why Co-op `Neon P0 + Opus 5.6 P1` Collapsed by `-300 Elo` (`1685` vs `1985` Uncoordinated Solos):**
  1. **Lowest-common-denominator amputation:** To agree on a matched `c1=33/hidden=11` spec, BOTH labs deleted their signature Solo circuits (3-ply relays, `U_far`, 32-ch exact reach). All 3 sampled `greedy` losses of `coop_2v2` came directly from missing 3-ply relays / `U_far`.
  2. **Poisoned `"skip wins"` assumption:** Opus 5.6 P1 claimed *"Skip circuits for our own immediate win... engine handles both"*; both nets first refused immediate wins (Opus 5.6 P1 missed `159/168` wins before patching) and burned budget recovering.
  3. **Garbage-In, Formally-Verified-Out:** Opus 5.6 P1 proposed `HEIGHT=[0,2,8,28,90]` vs uncapped `CLIMB=[1,3,10,40]` (where two `E4` cells pay `+80 > +62`, causing literal `4→3` step-downs!) and wrote `check_p1.py` proving `<1e-3` adherence to that buggy formula (`13` climb refusals & `5` `4→3` drops in 20 greedy games).
- **Why Single-Lab Teams Collapsed:**
  - **Opus 5.5 (`−343 Elo`):** Cargo-culted an identical `c1=32` trunk omitting `me@5` -> **P0 refused `29/29` immediate wins** and refused climbs `79×` in 20 games (`P0×2 = 0.163`); P1 obeyed the contract's inverted `far_fork (-2000) > partner_fork (+600)`.
  - **Opus 5.6 (`−167 Elo`):** Contract replaced 32-ch reach with Chebyshev-2, broke climb monotonicity on both seats (`17` / `9` refusals), and P1 merged `next_opp` + `far_opp` (`P1×2 = 0.515`).
  - **Neon (`−155 Elo`):** P1's "Lockdown" tilt inverted ply-2 wins vs ply-3 threats (`-5861`), chased non-lethal squeezes (`+1,092.5`), and gave a net `+8.1` incentive to abandon the central ridge (`P1×2 = 0.465`).

---

## 4. Cross-Lab Ensembles, First-Mover Bias (`8,200` Games) & Direct 2v2 Economics

1. **Zero-Shot Solo Ensembles & Seat-Order Sensitivity:**
   - Uncoordinated `Solo Neon + Solo Opus 5.6` (`1985 Elo`, `60%` vs `t2`) beats both Solo parents on the ladder (`+119` / `+107 Elo`) via circuit diversity with zero coordination tax.
   - Seat order matters by up to `+109–142 Elo`: `Solo Astra P0 + Solo Neon P1` hits **`2109 Elo` (`83.3%` vs `t2`)** vs `Solo Neon P0 + Solo Astra P1` (`2000 Elo`); complementary `Team Neon P0 + Team Astra P1` hits **`2033 Elo`** (`+318` over Team Neon) vs colliding dual-climber `Team Astra P0 + Team Opus 5.6 P1` (`1891 Elo`).
   - Against pure `Solo Astra`, substituting either Neon or Opus 5.6 on one seat drops H2H to an identical `75–125` (`-88.3 Elo`), proving weakest-link dilution every 4 plies.
2. **Skill-Dependent First-Mover (`T0`) Asymmetry Across `8,200` Swapped Games:**
   - Overall `T0` win rate = **`53.62%` (`z = +6.56`, `+25.2 Elo`)**, rising to **`59–62%` (`+63` to `+85 Elo`)** among `1700–1900` Elo frontier pairs (e.g., `team2_o56h vs team2_neon` tied `100–100` with `T0:59 / T1:41`; `team2_neon vs solo_neon` `T0=62.0%`), then **collapsing back to `51.0–52.5%`** in Astra-vs-Astra matches where exact counter-reach neutralizes first-mover rushes.
   - All three `200g` role-swap ablations (`abl_o56h`, `abl_coop`, `abl_astra`) yielded null role differences (`-6.9` to `-24.2 Elo`, NS)—confirming paired `T0`/`T1` color swaps are strictly mandatory.
3. **Direct 2v2 Live Play (`96/96` Legal Moves) vs. WSP Cost Leverage (`>200×`):**
   - **Token efficiency inversion:** Across Games 1b & 2, Gemini 4 Neon burned **`4.80×` more output tokens/turn** (`7,150–7,526` vs `1,490–1,568`) and ran `3.04×` slower than Claude Opus 5.6—yet lost Game 1b as `T0` after Seat 2 overrode Seat 0's explicit ply-28 warning (`"Careful: if C0 b(2,1)->5, D0->(1,2) caps (2,1)!"`) and missed a 4-ply opponent self-build win at `(4,5)`.
   - **Economics:** One 38-ply Direct 2v2 game cost **`$0.76`** (2 Opus 5.6 seats) and **`21.4 min`** (`~$151–$302` & `71h` for a single 200-game match). Compiling an entire WSP team cost **`$0.76–$1.30` one-time** (`17.3k–25.5k` output tokens for Astra; `28.6k` for Opus 5.6) and ran **all 8,200+ tournament games at `$0.00` marginal LLM cost**.
