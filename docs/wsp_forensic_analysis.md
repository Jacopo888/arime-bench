# 2v2 Weight-Space Programming: what the networks and the plans show

We read the scripts, the plans, the session logs and the networks of the `high`-effort runs of December 2026: four models, each once alone (Solo) and once as two agents with a written plan (Team), plus one mixed team. This note says what we found in them, and which parts are only our reading.

## Read this first

1. **Our task text had an error.** It said: "the engine first checks for any immediate winning move". The engine never did this for the networks. All these sessions worked from that text. Some models found the error in their practice games and wrote it down; others left the winning move out of their networks, or found out late. An earlier version of this note counted such omissions as mistakes of the models. They were caused by our text. The instructions are now corrected and the examples are gone from this note.
2. **How much it matters.** We replayed the hidden games with an engine that takes immediate wins, as the text promised. Astra, Opus 5.6 and Neon keep their results. Opus 5.5 Team against its own Solo moves from −343 to −224 Elo. "Team weaker than Solo" holds for Neon, Opus 5.6 and Opus 5.5 in both cases.
3. **One run per model and condition.** Another run of the same model could give another network. The causes below are what we read in the files, not the result of an experiment.
4. **Different conditions.** Each lab's model ran in that lab's command-line program; Opus 5.5 ran Solo in one program and as a Team in another. The time limit was 12 to 13 minutes. All Astra runs ended by themselves (its Solo run is a second start: the first stopped after 91 seconds on a usage limit, with no file written). Of the other 11 runs, 10 were cut at the limit and their last saved file was scored.

## Results

120 hidden games per entry (`seed = 910001`). STR is the weighted win rate used as reward (10% `random`, 20% `greedy`, 35% `tactical1`, 35% `tactical2`).

| Model (`high`) | Solo Elo | Team Elo | STR: seat 1 network twice / seat 2 network twice / the team | Team against own Solo, 200 games |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | 2215 ± 149 | 2215 ± 149 | 0.930 / 0.887 / 0.940 | 89–111 (−38, not significant) |
| Gemini 4 Neon | 1866 ± 89 | 1715 ± 82 | 0.688 / 0.465 / 0.558 | 58–142 (−155) |
| Claude Opus 5.6 | 1878 ± 90 | 1705 ± 82 | 0.578 / 0.515 / 0.542 | 55–145 (−167) |
| Claude Opus 5.5 | 1787 ± 85 | 1411 ± 84 | 0.163 / 0.305 / 0.237 | 24–176 (−343) |
| Neon + Opus 5.6 | — | 1685 ± 81 | 0.528 / 0.557 / 0.533 | — |

The opponents' Elo values come from the 1v1 game and were not measured again for this one. Astra is above the strongest opponent (1920), so its rating is an extrapolation.

Solo against Solo, 200 games each: Astra beats Neon 141–59, Opus 5.6 154–46 and Opus 5.5 167–33. Neon beats Opus 5.6 116–84.

## Why Astra's single network is stronger

What its script contains and the others lack, or have only in part:

- **An exact map of legal steps.** 24 channels mark which cells each player's units can really reach at each height. One hidden layer of 71 units uses this map for reachable heights, blocked units, double threats and wins.
- **Defence before the threat exists.** It penalises an enemy unit that is climbing without anyone near it more than it rewards the same climb of its own. On the boards that we tried, the other three networks give little or no value to stepping in front of such a unit.
- **Threats that depend on height.** Its reach channels lose value with height differences. Neon's version ignores height and reacts to units that a wall keeps away.
- **Checks along the way.** It compared three revisions in 32 to 40 games each (none of the differences is significant by itself) and tested its map of legal steps completely.

Problems that we found in the other Solo networks:

- **Opus 5.6:** the bonus for a teammate's double threat has no upper limit, so it can outweigh "the next opponent wins at once". The run was stopped seconds after it wrote two newer candidates; the scored file is an older one.
- **Opus 5.6 and Opus 5.5:** neither network notices that its own teammate is blocked.
- **Neon:** it thought for 336 seconds before its first version and ran no head-to-head comparison. One check of a blocked teammate forgets the winning step and gives a large penalty to a winning move (harmless if the engine took wins by itself, as our text said).

## Why three of four teams are weaker

Our reading of the plans: teams that fixed the shape of the network and the numbers in the plan, before any test, had to give up the best parts of their Solo networks and kept the plan's mistakes.

- **Astra** agreed on an order of priorities and on what each seat should be good at. Its plan also has a height scale, but both agents remained free to build their own detectors, and both went further than in Solo. The team is level with its Solo network: 93.3% against 86.7% versus the strongest bot is 28 wins against 26 out of 30.
- **Neon + Opus 5.6** agreed on a small common shape (33 channels, 11 hidden units) and both dropped detectors that they use in Solo. The plan's values for standing on a height (`0, 2, 8, 28, 90`) and for being able to climb (`1, 3, 10, 40`, not limited) do not fit together: two climbable cells at height 4 are worth more than standing there, so units step down. The agent checked that its network followed the plan exactly, and it did.
- **Opus 5.6** replaced exact reach with plain distance and merged the two opponents, who move at different times, into one group in the second seat.
- **Opus 5.5** put the threat of the opponent who moves later above the teammate's double threat, as the plan said, and used the same first layer in both seats.
- **Neon**'s second seat was meant to block. It ranks a win in two moves and a threat in three moves in the wrong order and leaves the central ridge.

Two Solo networks paired without any plan (Neon and Opus 5.6, 1985 ± 100) are stronger on the ladder than the team that the same two models planned together (1685 ± 81). Head to head the pair is level with its two parents: 93–107 and 108–92.

## First-move advantage

Over the 31 matches of 200 games between `high`-effort networks (6,200 games), the team that moves first wins 54.4%. In single matches the share goes from 48% to 62%. This is why every opening is played twice with the teams swapped.

## Live games

In three games four models played directly, one move at a time, at `medium` effort (96 moves, all legal; one earlier start was discarded because our program could not read a reply). Neon wrote 4.8 times more output per move than Opus 5.6. One game took 21 minutes, and its two Opus 5.6 seats cost $0.76; at that price a 200-game match costs at least $150. A network costs money once: the only `high` seat with a recorded cost was $0.76.
