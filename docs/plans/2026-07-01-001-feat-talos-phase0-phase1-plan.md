---
title: "feat: TALOS Phase 0 (RL fundamentals) + Phase 1 (CartPole-PPO)"
type: feat
status: active
date: 2026-07-01
origin:
  - docs/PRD_TALOS.md
  - docs/TRD_TALOS.md
  - 2026-06-20-rl-from-scratch-study-plan.md
depth: deep
scope: Phase 0 + Phase 1 only (Phases 2-5 roadmap-level, out of scope)
---

# feat: TALOS Phase 0 (RL fundamentals from scratch) + Phase 1 (CartPole-PPO, robot-framed)

## Summary

Convert the existing 6-week RL curriculum ([`2026-06-20-rl-from-scratch-study-plan.md`](../../2026-06-20-rl-from-scratch-study-plan.md)) and the TALOS TRD Phase 0/1 spec into a concrete, dependency-ordered set of **build/learning units**. Each unit produces a runnable code artifact plus a written-understanding deliverable, and each is gated before the next begins. The plan is sim-only and greenfield: a full-time learner new to Python and RL math builds, from an empty repo, the tabular → function-approximation → deep-RL ladder, ending in a portfolio capstone and a line-by-line understanding of PPO on CartPole.

The governing pedagogy (PRD §3, TRD §5): **tabular before deep** (R2), **code every concept the day it is learned** (R1), and **learning-curve-as-primary-debugger** (R9). "Tests" here are mostly *does-the-agent-actually-learn* checks (convergence to a known optimum or a documented solved-threshold) plus small correctness asserts on the hand-written pieces — not a conventional feature suite.

**Scope boundary:** this plan covers **Phase 0 and Phase 1 only**. The hand-built locomotion environment (Phase 2), automation study (Phase 3), and everything hardware/physical-AI (Phases 4–5) are explicitly out of scope and remain roadmap-level in the PRD/TRD.

---

## Problem Frame

The learner must reach genuine RL understanding starting from **no Python and no math**, without letting libraries do the understanding for them. The risk is not "can't produce a working agent" — libraries make that easy — it's producing a working agent while understanding nothing. The curriculum defends against that by forcing a hand-built, tabular-first path where each concept is coded and broken before the next is introduced.

Two failure modes this plan must prevent:
1. **Skipping to deep RL / libraries too early** — a half-understood DQN with no tabular foundation. Mitigated by hard unit gates and the priority-protect order (R2; PRD §9).
2. **Math becoming a wall** — mitigated by just-in-time math and the ability to stop at a tabular capstone (a genuinely strong outcome) if deep RL overruns.

---

## Requirements Traceability

Requirement IDs reference [PRD §8](../PRD_TALOS.md); success-criteria IDs (S1–S3) reference [PRD §6](../PRD_TALOS.md).

| ID | Requirement | Units advancing it |
|---|---|---|
| R1 | Code every concept the day it is learned | U2–U8 (all learning units) |
| R2 | Tabular form before deep form | U2–U4 (tabular) precede U5–U6 (deep); gated |
| R7 | Deterministic, seeded, reproducible runs | U1 (seeding convention), all units |
| R9 | Log + plot reward-per-episode every run | U2–U8 (shared plotting util from U1) |
| R10 | Each unit produces a documented artifact before the next begins | Every unit's gate |
| S1 | Can explain core RL concepts (exploration, Bellman, off-policy, DQN stabilisers) | U2, U3, U4, U6 written deliverables |
| S2 | Reusable tabular Q-learning agent solving Taxi/FrozenLake + curves | U4 |
| S3 | DQN solves LunarLander; REINFORCE on CartPole | U6 |

Phase 1 (U8) advances PRD understanding goal G1 ("explain *why* PPO works") and R1 (break-the-reward experiment).

---

## Key Technical Decisions

**KTD1 — One Conda env (`rl`), pinned, from Day 1 (U1).** Per TRD §3/§8. Avoids the single most common beginner failure: Gymnasium/SB3/PyTorch version drift. Library versions are pinned once and mirrored anywhere training runs. Actual pins are an execution-time detail (resolve against current releases when U1 runs), not fixed here.

**KTD2 — Per-week directory layout doubles as the portfolio.** The study plan states "the repo *is* your portfolio." Each week is a self-contained module with its own README, code, and plots. This also gives each unit a clean, isolated artifact for its gate (R10).

**KTD3 — A tiny shared `common/` from U1: an `Agent` base + a `plot_returns()` util + a `set_seed()` helper.** `set_seed()` and `plot_returns()` are reused by every unit (R7, R9). The `Agent` base is shared only by the **value-based** agents (U4 tabular Q-learning, U5/U6 neural Q) — U2 bandits (stateless), U3 DP (planning, not an experience loop), and U8 PPO (Stable-Baselines3-owned) do **not** subclass it. Kept deliberately minimal — no framework, just what units actually share. (Ponytail-appropriate: the smallest shared surface that prevents copy-paste.)

**KTD4 — Test oracle is the environment's own definition of "solved" wherever one exists.** Gymnasium documents reward thresholds / optimal returns for the classic envs; tabular methods have a computable ground truth (value iteration gives the exact optimal for a known MDP). Self-grading ("it ran green") is never the correctness signal for whether learning worked. See per-unit Test oracle fields.

**KTD5 — Delegate the gradient math, hand-write the RL logic.** NumPy tabular methods (bandits, DP, TD/Q-learning) are written from scratch (R1/R2). PyTorch owns autograd (U5+); PPO's internals are delegated to Stable-Baselines3 (U8) — the goal in U8 is *understanding* PPO by reading + probing it, not re-implementing it (PRD NG3).

**KTD6 — Contingency posture baked into gates.** If deep RL (U5–U6) overruns, the plan is still a success at U4 + a tabular capstone (PRD §9). U7's capstone default (LunarLander DQN) can downgrade to a tabular capstone without invalidating earlier units.

---

## High-Level Technical Design

The units form the tabular-before-deep ladder. Each rung must hold (gate) before climbing:

```mermaid
flowchart TD
    U1[U1 · Setup + shared common/<br/>env, seeding, plotting] --> U2
    U2[U2 · Wk1 · Python/NumPy + Bandits<br/>exploration vs exploitation] --> U3
    U3[U3 · Wk2 · MDPs + Dynamic Programming<br/>Bellman, value/policy iteration] --> U4
    U4[U4 · Wk3 · Model-free tabular control<br/>MC, TD, SARSA, Q-learning · S2] --> U5
    U5[U5 · Wk4 · Function approx + PyTorch<br/>tables break, neural Q-net] --> U6
    U6[U6 · Wk5 · Deep RL<br/>DQN LunarLander + REINFORCE · S3] --> U7
    U7[U7 · Wk6 · Capstone + consolidation] --> U8
    U8[U8 · Phase 1 · CartPole-PPO robot-framed<br/>break-the-reward, understand PPO]

    subgraph tab [TABULAR — hand-written NumPy, R2]
        U2
        U3
        U4
    end
    subgraph deep [DEEP — PyTorch / SB3]
        U5
        U6
        U8
    end

    U4 -.->|contingency: stop here +<br/>tabular capstone still succeeds| U7
```

The dashed edge encodes KTD6: U4 is the protected foundation; deep RL is valuable but sacrificeable under time pressure.

---

## Output Structure

Greenfield layout created across the units (per-week portfolio modules + a small shared core):

```
TALOS/
├── environment.yml               # U1 — pinned conda env `rl`
├── common/                       # U1 — shared, minimal
│   ├── agent.py                  #   Agent base class
│   ├── plotting.py               #   plot_returns() — the R9 debugger
│   └── seeding.py                #   set_seed() — R7
├── week1_bandits/                # U2
│   ├── bandits.py                #   e-greedy, optimistic init, UCB
│   ├── run.py
│   ├── plots/
│   └── README.md
├── week2_mdp/                    # U3 — GridWorld + FrozenLake solver
│   ├── gridworld.py
│   ├── dynamic_programming.py    #   policy eval/iteration, value iteration
│   ├── run.py
│   ├── plots/
│   └── README.md
├── week3_control/                # U4 — reusable tabular Q-learning (S2)
│   ├── tabular_agent.py          #   MC, SARSA, Q-learning
│   ├── run.py
│   ├── plots/
│   └── README.md
├── week4_funcapprox/             # U5 — PyTorch + neural Q-net on CartPole
│   ├── torch_intro.py
│   ├── linear_vf.py
│   ├── neural_qnet.py
│   ├── run.py
│   ├── plots/                    #   fit-loss + (unstable) CartPole curves
│   └── README.md
├── week5_deeprl/                 # U6 — DQN (LunarLander) + REINFORCE (S3)
│   ├── dqn.py                    #   replay buffer + target net
│   ├── reinforce.py
│   ├── run.py
│   ├── plots/
│   ├── demo.gif
│   └── README.md
├── week6_capstone/               # U7
│   ├── (chosen env + algorithm)
│   ├── results.md
│   ├── demo.gif
│   └── README.md
├── phase1_ppo/                   # U8 — CartPole-PPO, robot-framed
│   ├── cartpole_ppo.py
│   ├── reward_experiments.md     #   break-the-reward log
│   └── README.md
└── tests/                        # per-unit correctness asserts
    ├── test_common.py
    ├── test_bandits.py
    ├── test_dp.py
    └── test_tabular_agent.py
```

The tree is a scope declaration, not a constraint — an implementer may adjust as modules reveal a better shape.

---

## Implementation Units

> Each unit's **Verification** is its gate (R10): the artifact must exist and the understanding-deliverable must be written before the next unit starts. Time boxes mirror the study plan and are guidance, not commitments.

### U1. Project setup + shared `common/` core

**Goal:** Stand up the reproducible Python/RL toolchain and the three shared helpers every later unit reuses. Achieve the "Day-1 win": a random agent renders CartPole.

**Requirements:** R7 (seeding), R9 (plotting), R10; TRD §3/§8 stack.

**Dependencies:** none.

**Files:** `environment.yml`, `common/agent.py`, `common/seeding.py`, `common/plotting.py`, `tests/test_common.py`, top-level `README.md`.

**Approach:**
- Miniconda env named `rl`, Python 3.11+, packages: NumPy, Gymnasium (`[classic-control, toy-text]`), Matplotlib, PyTorch (CPU is fine), plus Stable-Baselines3 (used from U8). Pin versions once here (KTD1); resolve exact pins at execution time against current releases and record them in `environment.yml`. **Pin a mutually-compatible SB3 + Gymnasium pair** (SB3 gained Gymnasium 1.0 support only from v2.4.0) — not merely the newest of each.
- **Box2D is deferred to U6** (it is the only dependency needing a C++/SWIG build and is unused before LunarLander). Install it at U6 via conda-forge (`conda install -c conda-forge box2d-py swig`) rather than the pip `[box2d]` extra, which is a notorious Windows build failure. Keeping it out of U1 means the Day-1 gate depends only on `classic-control` + `toy-text`, which cover the CartPole/FrozenLake win.
- `common/seeding.py::set_seed(seed)` — seeds Python `random`, NumPy, and PyTorch, so any run is reproducible (R7). **Gymnasium env randomness is seeded via `env.reset(seed=...)`, not a global call** — thread the seed through `reset()`, or the determinism gate can pass for NumPy/torch while env rollouts still diverge.
- `common/plotting.py::plot_returns(returns, window)` — reward-per-episode plot with a moving-average overlay. This is the primary debugging surface (R9); every later unit calls it.
- `common/agent.py::Agent` — a tiny base (`act(obs)`, `update(...)`) so week modules share one shape.
- Day-1 win: a `RandomAgent(Agent)` renders `CartPole-v1` and `FrozenLake` to prove the whole stack works.

**Patterns to follow:** none yet (greenfield); this unit *establishes* the patterns the rest follow.

**Test scenarios** (`tests/test_common.py`):
- `set_seed` determinism: two runs of the same random-agent rollout with the same seed produce identical action/observation sequences; different seeds differ.
- `plot_returns` produces a figure/file without error given a synthetic returns list, including the empty-list and single-element edge cases.
- `Agent` base: subclass must implement `act`; `RandomAgent.act` returns an action within the env's action space for 100 sampled observations.

**Test oracle:** r3 — independent review. No external authority for scaffolding; a fresh reviewer confirms seed-determinism and action-space membership are asserted correctly. `Test oracle: r3 -- independent review of the seeding/space asserts`.

**Verification (gate):** `conda env create` succeeds from `environment.yml`; the random agent renders CartPole; `tests/test_common.py` passes; top-level README explains the env setup. **R7 seed-determinism is proven, not assumed.**

---

### U2. Week 1 — Python/NumPy fluency + multi-armed bandits

**Goal:** Be dangerous in NumPy and solve the simplest RL problem (no states, pure exploration vs exploitation), internalising expectation/sample-average and the exploration/exploitation trade-off.

**Requirements:** R1, R9; S1 (exploration vs exploitation).

**Dependencies:** U1.

**Files:** `week1_bandits/bandits.py`, `week1_bandits/run.py`, `week1_bandits/plots/`, `week1_bandits/README.md`, `tests/test_bandits.py`.

**Approach:**
- Hand-write (R1) three strategies over a k-armed bandit: ε-greedy, optimistic initial values, UCB.
- The bandit's true arm means are known → the optimal action and expected regret are computable (this is the oracle).
- `run.py` plots average-reward-vs-steps and %-optimal-action-vs-steps for all three strategies (R9), written to `plots/`.
- README explains ε-greedy in the learner's own words (S1 deliverable).

**Patterns to follow:** `common/` from U1 (`Agent` base, `plot_returns`, `set_seed`).

**Test scenarios** (`tests/test_bandits.py`):
- Happy path: over N steps on a fixed seeded bandit, each strategy's average reward trends upward and ε-greedy with ε=0 is pure greedy (never explores after init).
- Edge: ε=1 is pure random (action distribution ≈ uniform across arms within tolerance); optimistic init drives early exploration (all arms tried before exploitation dominates).
- Correctness: over many seeds, mean estimated arm values converge toward the known true means (sample-average correctness).

**Test oracle:** r5 — live reference: the bandit's own known true arm means define the optimal action and the value estimates the agent must converge to. `Test oracle: r5 -- known bandit arm means (ground-truth optimum)`.

**Verification (gate):** all three strategies implemented and plotted; convergence-to-known-means test passes; README explains exploration vs exploitation clearly enough that a non-expert follows it (S1).

---

### U3. Week 2 — MDPs + dynamic programming (exact solutions)

**Goal:** Formalise sequential decisions as MDPs and solve small ones *exactly* — the ground truth every later, sampled method approximates. Understand the Bellman equation.

**Requirements:** R1; S1 (Bellman); R2 (this is the tabular keystone).

**Dependencies:** U2.

**Files:** `week2_mdp/gridworld.py`, `week2_mdp/dynamic_programming.py`, `week2_mdp/run.py`, `week2_mdp/plots/`, `week2_mdp/README.md`, `tests/test_dp.py`.

**Approach:**
- Build a small GridWorld MDP by hand (known transitions + rewards). **Mirror Gymnasium's modern 5-tuple `step()` → `(obs, reward, terminated, truncated, info)`** (not the legacy 4-tuple), so the sampled methods in U4 can reuse this env without adaptation.
- Implement policy evaluation, policy iteration, and value iteration from scratch (R1).
- Solve `FrozenLake-v1` with known dynamics; render the optimal policy as a grid of arrows.
- README writes out the Bellman equation and explains each term (S1); compares policy vs value iteration (speed, convergence).

**Patterns to follow:** `common/` helpers; GridWorld mirrors the Gymnasium env interface (`reset`/`step`) so later sampled methods reuse it.

**Test scenarios** (`tests/test_dp.py`):
- Happy path: on the hand-built GridWorld, value iteration and policy iteration converge to the **same** optimal value function and policy (they must agree).
- Correctness: computed optimal values satisfy the Bellman optimality equation (residual below tolerance) — a self-consistency check independent of the algorithm.
- Edge: γ=0 makes the value function equal immediate reward only; a known tiny 3-state chain matches hand-computed values.
- FrozenLake: derived optimal policy achieves the environment's documented optimal success rate on the deterministic map.

**Test oracle:** r5 — live reference: value iteration on a known MDP yields the exact optimum; policy iteration must match it, and the Bellman residual must be ~0. FrozenLake's documented optimal defines the target. `Test oracle: r5 -- exact DP optimum + Bellman self-consistency`.

**Verification (gate):** both DP methods agree on the optimum; Bellman residual ~0; optimal FrozenLake policy rendered; README states the Bellman equation correctly (S1). **Contingency (KTD6/PRD §9): if math is heavy, slow down here — this is the conceptual keystone; borrow time from U7's buffer.**

---

### U4. Week 3 — Model-free tabular control (reusable Q-learning agent)

**Goal:** Drop the known-dynamics assumption. Learn purely from sampled experience (MC, TD, SARSA, Q-learning). Produce the reusable tabular Q-learning agent — the conceptual ancestor of DQN and the halfway milestone.

**Requirements:** R1, R2, R9; **S2** (reusable tabular Q-learning agent solving Taxi/FrozenLake + curves); S1 (off-policy vs on-policy).

**Dependencies:** U3.

**Files:** `week3_control/tabular_agent.py`, `week3_control/run.py`, `week3_control/plots/`, `week3_control/README.md`, `tests/test_tabular_agent.py`.

**Approach:**
- Implement Monte-Carlo control, TD(0), SARSA (on-policy), and Q-learning (off-policy) from scratch (R1).
- Package a **general** tabular Q-learning agent that works on any discrete Gymnasium env (S2), solving `Taxi-v3` and `FrozenLake-v1`.
- Reproduce the classic SARSA-vs-Q-learning CliffWalking contrast (safe vs optimal path); sweep learning rate and ε, plot the effect (R9).
- README explains why Q-learning is off-policy and SARSA is not (S1).

**Patterns to follow:** GridWorld/Gymnasium `reset`/`step` interface from U3; `common/` plotting + seeding.

**Test scenarios** (`tests/test_tabular_agent.py`):
- Happy path: Q-learning agent solves `Taxi-v3` to the environment's documented reward threshold within a bounded episode budget (seeded).
- Happy path: same agent, no code change, solves deterministic `FrozenLake-v1` — proving reusability across envs (S2).
- Behavioral: on CliffWalking, SARSA learns the safe path and Q-learning the optimal-but-risky path (the canonical, reproducible distinction).
- Edge: learning-rate = 0 → no learning (Q-table unchanged); ε high → more exploration, slower convergence.
- Integration: the *same* agent class instance drives two different envs without env-specific branching.

**Test oracle:** r5/r4 — live reference + mined behavior: Gymnasium's documented solved thresholds for Taxi/FrozenLake define success; the CliffWalking SARSA-vs-Q divergence is the textbook (Sutton & Barto) result the test reproduces. `Test oracle: r5 -- Gymnasium solved thresholds; r4 -- S&B CliffWalking result`.

**Verification (gate):** one agent class solves both Taxi and FrozenLake to threshold with learning curves; CliffWalking contrast reproduced; README nails off-policy vs on-policy (S1, S2). **Halfway milestone — real RL is now happening. This unit is the protected floor (KTD6).**

---

### U5. Week 4 — Function approximation + first neural networks (PyTorch)

**Goal:** Tables don't scale. Replace them with functions — linear then neural — and learn just-enough PyTorch. Get a neural Q-network *running* on CartPole (learning may be unstable — that instability is the motivation for U6).

**Requirements:** R1, R2 (this is the bridge from tabular to deep — must come after U4); R9.

**Dependencies:** U4.

**Files:** `week4_funcapprox/torch_intro.py`, `week4_funcapprox/linear_vf.py`, `week4_funcapprox/neural_qnet.py`, `week4_funcapprox/run.py`, `week4_funcapprox/plots/`, `week4_funcapprox/README.md`. (Plots here are the fit-loss curve and the deliberately-unstable CartPole run — R9 still applies; the *stable* learning curve is U6's bar.)

**Approach:**
- `torch_intro.py`: tensors, autograd, a simple `nn.Module`, a training loop that fits a known function — trust the mechanics before doing RL with them.
- `linear_vf.py`: linear function approximation of a value function with hand-chosen features on a simple env.
- `neural_qnet.py`: a neural Q-network on `CartPole-v1` — forward/backward loop running end-to-end. **Unstable learning here is expected and correct**; it sets up why DQN's tricks are needed.
- README: why a net can replace a Q-table, and the new problem that creates (instability).

**Patterns to follow:** `common/` seeding + plotting; the tabular Q-learning update from U4 (the neural version replaces the table with a net).

**Execution note:** Contingency (PRD §9) — if PyTorch overruns, lean on the Hugging Face course's guided notebooks to get it *working*; internals can wait for U6.

**Test scenarios:**
- Mechanics (`torch_intro`): the net fits a known function (e.g. a sine or quadratic) to below a target loss — proves autograd + training loop are correct.
- Linear VF: on a simple env with a known value function, linear approximation error decreases with training.
- Neural Q-net smoke: forward pass returns correctly-shaped Q-values for a batch; a training step runs without shape/gradient errors and changes the weights.
- (No stability assertion — instability is expected; U6 owns the "actually learns" bar.)

**Test oracle:** r3 — independent review: the fitted-function loss target and the "weights actually update" check are confirmed by a fresh reviewer; there is no external solved-threshold to hit yet because stable learning is deferred to U6. `Test oracle: r3 -- reviewer confirms mechanics asserts (fit loss, weight-update)`.

**Verification (gate):** `torch_intro` fits a known function below target loss; neural Q-net runs the full forward/backward loop on CartPole (learning need not be stable); README explains the table→net trade-off. Mechanics proven; stability explicitly deferred.

---

### U6. Week 5 — Deep RL: DQN (LunarLander) + policy gradients (REINFORCE)

**Goal:** Make deep RL actually *learn* by adding experience replay + a target network, then learn the other major family (policy gradients). The motivational payoff: watch LunarLander learn to land.

**Requirements:** R1, R9; **S3** (DQN solves LunarLander; REINFORCE on CartPole); S1 (why replay + target nets stabilise DQN).

**Dependencies:** U5.

**Files:** `week5_deeprl/dqn.py`, `week5_deeprl/reinforce.py`, `week5_deeprl/run.py`, `week5_deeprl/plots/`, `week5_deeprl/demo.gif`, `week5_deeprl/README.md`.

**Approach:**
- Install Box2D here (deferred from U1) via conda-forge: `conda install -c conda-forge box2d-py swig`.
- Add an experience-replay buffer and a target network to U5's unstable Q-net; train on `CartPole-v1` until solved, then scale to `LunarLander-v3` (S3). Plot, tune, debug (R9). **Confirm the current LunarLander env id at install time** — Gymnasium 1.0+ uses `-v3` (the older `-v2` was removed); the solved threshold (mean ≥200 over 100 eps) is unchanged.
- Implement REINFORCE (policy gradient) on CartPole — the other paradigm, optimising the policy directly (R1).
- Understand actor-critic *conceptually* (where A2C/PPO come from) via a guided notebook — no from-scratch PPO here (that's U8's SB3 study).
- Record a `demo.gif` of the trained LunarLander agent.
- README explains *why* replay + target networks stabilise DQN (S1).

**Patterns to follow:** U5's neural Q-net (DQN extends it); `common/` plotting/seeding.

**Test scenarios:**
- Happy path: DQN solves `CartPole-v1` (reaches the documented solved threshold, sustained) within a bounded budget, seeded.
- Happy path: DQN reaches `LunarLander-v3`'s documented solved threshold (mean reward ≥200 over 100 episodes) (S3).
- Ablation (behavioral): removing the target network **or** the replay buffer measurably degrades stability vs the full agent — evidence for the S1 claim, not just an assertion of it.
- REINFORCE: solves CartPole to threshold; returns trend upward over training (S3).
- Edge: empty replay buffer → no update until minimum fill; target-net sync interval respected.

**Test oracle:** r5 — live reference: Gymnasium's documented solved thresholds for CartPole (475/500) and `LunarLander-v3` (≥200 mean over 100 eps) define success externally. `Test oracle: r5 -- Gymnasium solved thresholds (CartPole, LunarLander-v3)`.

**Verification (gate):** DQN solves LunarLander to threshold with a demo gif + learning curves; REINFORCE solves CartPole; ablation demonstrates the stabiliser effect; README explains why (S1, S3). **Non-trivial deep-RL milestone reached.**

---

### U7. Week 6 — Capstone + consolidation

**Goal:** Independently take one environment from zero to a trained, documented agent — the portfolio centerpiece and proof the learner can do RL end-to-end.

**Requirements:** R9, R10; consolidates S1–S3.

**Dependencies:** U6 (or U4 under the contingency downgrade).

**Files:** `week6_capstone/` (chosen env + algorithm), `week6_capstone/results.md`, `week6_capstone/demo.gif`, `week6_capstone/README.md`.

**Approach:**
- Pick one capstone environment. **Default: `LunarLander-v3` with a polished, well-tuned DQN** (safe, high-success). Alternatives: `MountainCar-v0` (sparse-reward/exploration showcase), a modified CartPole (show adaptation), or an Atari CNN-DQN (ambitious — only if U5–U6 went smoothly).
- Baseline first: random-agent reward + plot. Then build, train, tune, and log experiments in a results table (R9).
- Evaluate final vs baseline; record a demo gif; clean the code.
- README: problem, approach, results, what you'd try next + a short cross-6-week retrospective.
- **Contingency (KTD6/PRD §9):** if deep RL overran, the capstone downgrades to a **tabular** capstone built on U4 — still a genuine success. The plan does not fail if U5–U6 are thin.

**Patterns to follow:** whichever unit supplies the chosen algorithm (U6 for DQN, U4 for tabular).

**Execution note:** Reproducibility is the acceptance bar — a third party must be able to clone and reproduce the result (self-assessment S-check "hand someone your repo").

**Test scenarios:**
- The trained capstone agent beats the random baseline by a clear, documented margin on the chosen env.
- If the env has a documented solved threshold, the agent reaches it; the result is reproducible from a fixed seed + committed config (R7).
- The results table records each experiment (hyperparameters → outcome) so the tuning story is legible.

**Test oracle:** r5 where a solved threshold exists (Gymnasium), else r3 — baseline-beating margin confirmed by independent review against the recorded random baseline. `Test oracle: r5 -- Gymnasium solved threshold (if applicable); else r3 -- reviewed vs random baseline`.

**Verification (gate):** public-quality repo module: trained agent, learning curves, demo gif, results table, README + retrospective; result reproducible by a third party. This is the Phase 0 exit gate.

---

### U8. Phase 1 — CartPole with PPO, robot-framed (break-the-reward + understand PPO)

**Goal:** Bridge from the self-built agents to the library workhorse. Run PPO (Stable-Baselines3) on CartPole, understood line-by-line; deliberately break the reward and watch behaviour change (R1); articulate what PPO does to the policy weights and how policy vs value differ. This is the conceptual on-ramp to the Phase 2 locomotion work.

**Requirements:** R1 (break-the-reward experiment), R9; PRD goal G1 ("explain *why* PPO works, not just run it"). PRD NG3: PPO internals are delegated to SB3 — understanding, not re-implementation.

**Dependencies:** U6 (the real prerequisite — PyTorch + deep-RL intuition). U7 is a parallel Phase 0 exit deliverable, **not** a blocker for U8. Note: if U7 took the KTD6 tabular-downgrade contingency (deep RL was cut), then U8/Phase 1 is **not attempted** — PPO needs the deep-RL foundation the downgrade skips.

**Files:** `phase1_ppo/cartpole_ppo.py`, `phase1_ppo/reward_experiments.md`, `phase1_ppo/README.md`.

**Approach:**
- Train PPO on `CartPole-v1` via Stable-Baselines3; read the training call and its key hyperparameters line-by-line.
- **Break-the-reward experiment (R1):** deliberately alter the reward (e.g. reward staying near centre, or invert/zero a term) and record how the learned behaviour changes in `reward_experiments.md`. This is the felt reward-shaping→behaviour lesson the whole project is built on (PRD §2/§3), rehearsed in a trivial env before the Phase 2 locomotion reward.
- Understand policy vs value function and, at an intuition level, what PPO's clipped objective does to the weights (guided by Spinning Up's PPO section).
- README: a plain-language explanation of *why* PPO works (G1) — the Phase 1 exit deliverable.

**Patterns to follow:** `common/` seeding + plotting (wrap SB3's logging into a `plot_returns` curve); the REINFORCE policy-gradient intuition from U6 (PPO is the stabilised, clipped descendant).

**Test scenarios:**
- Happy path: PPO solves `CartPole-v1` to the documented solved threshold, seeded and reproducible.
- Break-the-reward (behavioral): a documented reward modification produces a **different, predictable** learned behaviour vs the baseline — the change is observed and explained, not just run. (`Covers` the PRD R1 reward-shaping intent.)
- Reproducibility: same seed + config reproduces the training curve (R7).

**Test oracle:** r5 — live reference: Gymnasium's CartPole solved threshold defines "PPO worked"; the break-the-reward outcome is judged by independent review of the recorded behaviour change (r3 for that qualitative arm). `Test oracle: r5 -- CartPole solved threshold; r3 -- reviewed behaviour change for the reward experiment`.

**Verification (gate):** PPO solves CartPole reproducibly; `reward_experiments.md` documents at least one break-the-reward experiment with observed behaviour change; README explains *why* PPO works in plain language (G1). **Phase 1 exit gate — the on-ramp to Phase 2 is complete.**

---

## Scope Boundaries

**In scope:** Phase 0 (U1–U7) and Phase 1 (U8) — setup, tabular RL, function approximation, deep RL, capstone, and PPO-on-CartPole understanding, all in simulation, all as a portfolio repo.

**Out of scope (roadmap-level only in PRD/TRD):**
- Phase 2 — hand-built quadruped locomotion environment (URDF, hand-written reward, domain randomisation).
- Phase 3 — studying the automation (DrEureka, Isaac Lab).
- Phases 4–5 — hardware, deployment, perception, voice. **Removed entirely under PRD decision D1 (sim-only).**

### Deferred to Follow-Up Work
- Library version pinning specifics (resolved at execution time in U1 against current Gymnasium/SB3/PyTorch releases — a known compatibility surface, not fixed in the plan).
- Choice of Phase 2 production simulator (MuJoCo / Isaac Lab / Genesis) — deferred to when Phase 2 is planned (TRD §11).
- Whether to re-implement PPO from scratch — an explicit *post-project* stretch (PRD NG3), not part of U8.

---

## Risks & Dependencies

| Risk | Impact | Mitigation | Owner unit |
|---|---|---|---|
| "From scratch + full-time + deep RL" overruns | Half-understood DQN / burnout | Priority-protect order: U3–U4 (tabular) > U6 (DQN) > rest. U7 can downgrade to a tabular capstone (KTD6). | U4, U7 |
| Math wall at MDPs/DP | Stall at U3 | Just-in-time math; slow down at U3, borrow from U7 buffer; a tabular-only outcome is still strong (PRD §9). | U3 |
| PyTorch eats U5's time | Lost week | Fall back to HF course pre-built notebooks; get it *working* first (U5 execution note). | U5 |
| Library version drift (Gymnasium/SB3/PyTorch) | Cryptic breakage | Pin once in U1; mirror env everywhere; resolve pins against current releases at execution time. | U1 |
| Self-grading ("it ran green") masks non-learning | False sense of understanding | Test oracles keyed to environment solved-thresholds / DP ground truth (KTD4), not just green tests. | all |
| Deep RL run cost / compute | Minor at this scale | Phase 0/1 all run on CPU (TRD §3); no GPU rental until Phase 2. | U5, U6 |

**External dependencies:** Gymnasium (+ box2d for LunarLander), PyTorch, Stable-Baselines3, Matplotlib, Miniconda. Learning references (standing, not code deps): Hugging Face Deep RL Course, Sutton & Barto, David Silver's lectures, OpenAI Spinning Up, "Grokking Deep RL".

---

## Verification Strategy (plan-level)

Consistent with TRD §9 — learning-project-appropriate, no heavyweight framework:

1. **Learning worked** — the primary check per unit: convergence to a known optimum (tabular: DP ground truth; deep: Gymnasium solved thresholds). Keyed to an external oracle (KTD4), never self-graded.
2. **Correctness of hand-written pieces** — small `assert`-based unit tests under `tests/` for bandits, DP, and the tabular agent (the NumPy code the learner wrote by hand).
3. **Reproducibility (R7)** — seeded runs reproduce; asserted in U1 and relied on by every later gate.
4. **Understanding externalised (R10)** — each unit's README/write-up is part of its gate; the self-assessment checklist in the study plan ("explain X in 60 seconds", "hand someone your repo") is the human-facing bar.

---

## Sources & Research

- [`docs/PRD_TALOS.md`](../PRD_TALOS.md) — problem, solution, requirements R1–R10, success criteria S1–S6 (S6 removed under D1), phased roadmap, decisions D1–D4.
- [`docs/TRD_TALOS.md`](../TRD_TALOS.md) — architecture, stack, phased engineering plan (§5), testing strategy (§9), sim-only resolution (§11 D1).
- [`2026-06-20-rl-from-scratch-study-plan.md`](../../2026-06-20-rl-from-scratch-study-plan.md) — the 6-week curriculum this plan operationalises: weekly themes, deliverables, contingencies, and the self-assessment checklist.

No external research was run: the technology stack is fully settled in the TRD and the curriculum + resources are already specified in the study plan. Library-version specifics are the only external-facing unknown and are correctly deferred to execution time (U1).
