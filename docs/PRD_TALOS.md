# TALOS — Product Requirements Document

**Project:** TALOS — learning to walk through reinforcement learning
**Author:** Steve
**Type:** Personal learning project (not for commercialisation)
**Status:** Draft v1 · 2026-07-01
**Companion doc:** [Technical Requirements Document](./TRD_TALOS.md)

---

## 1. Summary

TALOS is a project to **master reinforcement learning, physical AI, and sim-to-real robotics from first principles** by building a quadruped robot that learns to walk entirely on its own inside a physics simulation. The robot is not the product — **the understanding is the product.** The deliverable is a developer who can explain, build, and debug the full RL-to-robot pipeline, evidenced by working agents, a hand-built locomotion environment, and (stretch) a physical robot that walks.

The through-line of the whole project is a single hard truth: **the simulation score lies.** A policy that walks perfectly in sim usually fails on its first real step. Everything TALOS teaches orbits around understanding *why* that gap exists and *what closes it*.

---

## 2. The problem

### 2.1 What the learner wants

The author wants to genuinely understand three overlapping fields — reinforcement learning, physical AI, and robotics — deeply enough to read cutting-edge papers and code (Eureka, DrEureka, Isaac Lab) and *get* them, not just run them.

### 2.2 Why it's hard

- **Two beginner gaps at once.** New to both Python *and* the underlying math (probability, gradients, expectations). Most RL material assumes one or both.
- **The tooling temptation.** Mature tools already automate almost the entire pipeline (Isaac Lab, DrEureka, RobotCAD, `urdf_from_step`). Reaching for them first produces a working demo and zero understanding.
- **The sim-to-real gap.** The single hardest, least-intuitive lesson in physical AI. A reward-maximising agent will happily exploit flaws in the simulator (e.g. "vibrating" in a way the physics engine misreads as forward motion) — scoring high in sim, failing totally in reality.
- **Motivation vs. honesty.** RL and physical AI *as concepts* can be learned in simulation alone. True *robotics* — the messy, physical, real-world part — eventually needs hardware. The project must be honest about which is being pursued at each stage.

### 2.3 The problem, stated

> Learn RL / physical AI / robotics to the level of true understanding — starting from no Python and no math — without letting automation tools rob the education, and while confronting the sim-to-real gap head-on rather than hiding from it.

---

## 3. The solution

A **staged, do-it-by-hand-then-study-the-automation curriculum**, structured so each phase produces both a working artifact and a durable piece of understanding.

The governing principle:

1. **Do the hard parts manually first** — write the environment, tune the reward, suffer the failures.
2. **Then use the real tools properly** — and appreciate exactly what they automate.
3. **Then study the automation** — read the source of the systems that replace the manual work.

> Skip to the tools → learn nothing. Only do it by hand → miss the state of the art. Do both, in order → that's where the education lives.

A second, non-negotiable design principle governs every training run from day one:

> **Don't train a policy that just walks. Train one that walks robustly across a thousand randomised physics models — even before any hardware exists.** It will look slightly *worse* in sim. That "worse" policy is the one with a real chance of transferring.

---

## 4. Users & context

| | |
|---|---|
| **Primary user** | The author — solo learner, ~6–7 hrs/day, 5–6 days/week, full-time for the core weeks. New to Python and RL math. |
| **Environment** | Windows 11 workstation for development; rented GPU (RunPod RTX 4090, ~$2–10/run) for heavy training; optional ~$80 3D-printed quadruped for hardware phase. |
| **Prior art / inspiration** | "Walnut" (核桃), a ~$100 RL-trained robot dog. Walnut's goal was a viral demo; TALOS's goal is mastery of the field underneath it. |
| **Not a user** | No external customers, no commercial deployment, no product SLA. Success is measured in understanding. |

---

## 5. Goals & non-goals

### 5.1 Goals

- **G1 — Understand RL end-to-end.** Explain *why* PPO works, not just run it; feel the reward-shaping → behaviour relationship through personal failure.
- **G2 — Build a locomotion environment by hand.** Author the observation space and reward function manually, and watch it fail informatively.
- **G3 — Internalise the sim-to-real gap.** Deeply understand domain randomisation, actuator modelling, and smoothness — the three things that close the gap.
- **G4 — Read the automation.** Run and understand DrEureka and Isaac Lab; recognise exactly which manual pain each component replaces.
- **G5 (stretch) — A physical robot that walks,** trained entirely in simulation.

### 5.2 Non-goals

- **NG1** — Not a novel research contribution. Integration and understanding, not invention.
- **NG2** — Not a product. No users, no uptime target, no monetisation.
- **NG3** — Not a from-scratch RL algorithm implementation of PPO for production use — PPO's gradient math is delegated to a library (Stable-Baselines3). (Re-implementing PPO from scratch is an explicit *post-project* stretch, not a core goal.)
- **NG4** — Not CAD/mechanical design from zero. Use existing open-source URDFs (RealAnt, Spot Micro) to skip the CAD pain.
- **NG5** — Hardware is optional and gated behind the sim work. No hardware purchase until a robust sim policy exists.

---

## 6. Success criteria

Because this is a learning project, success is **understanding, evidenced by artifacts** — not a shipped product.

| # | Success signal | Evidence |
|---|---|---|
| S1 | Can explain exploration vs. exploitation, the Bellman equation, why Q-learning is off-policy, why experience replay + target networks stabilise DQN | Written notes + a peer can follow them |
| S2 | A reusable tabular Q-learning agent solving Taxi / FrozenLake with learning curves | Repo + plots |
| S3 | A DQN that solves LunarLander; a REINFORCE agent on CartPole | Repo + demo gif |
| S4 | A **hand-written** locomotion environment where a quadruped learns to walk, with domain randomisation from day one | Repo + PyBullet GUI video |
| S5 | Can read DrEureka / Isaac Lab source and name which manual step each part replaces | Written walkthrough |
| S6 (stretch) | A physical quadruped takes real steps from a sim-trained policy | Video of real robot walking |

The honesty checkpoint (from `PROJECT_TALOS.md`): if the pull is RL and physical AI *as concepts*, S1–S5 in simulation are genuinely sufficient. S6 only matters if the pull is *robotics* — the embodied, real-world-is-messy part.

---

## 7. Scope — phased roadmap

The roadmap is deliberately phased so early phases have zero hardware dependency and each phase gates the next.

### Phase 0 — RL fundamentals from scratch *(≈6 weeks, full-time)*
Preceding the robot: Python + NumPy + the RL frame, then tabular methods, then deep RL. Governed by the detailed [6-week curriculum](../2026-06-20-rl-from-scratch-study-plan.md). Ends in a portfolio capstone (LunarLander DQN recommended). **Priority-protect order if time slips: MDPs + tabular control > DQN > everything else.**

### Phase 1 — RL fundamentals, robot-framed *(2–3 weeks)*
CartPole with PPO understood line-by-line; deliberately break the reward and watch behaviour change; understand policy vs. value, and what PPO does to the weights.

### Phase 2 — Build a locomotion environment by hand *(3–4 weeks)*
Load an open-source quadruped URDF; **write the observation space and reward function yourself**; watch it fail (fall forward, hop in place, walk in circles); **add domain randomisation from the start**; train a robust walking policy; visualise it in the PyBullet GUI.

### Phase 3 — Study the automation *(1–2 weeks)*
Read and run DrEureka (LLM-generated rewards + domain randomisation); map each component to the manual pain it replaces; explore Isaac Lab for GPU-parallel training.

### Phase 4 — Hardware & sim-to-real *(post-core / optional)*
Build a ~$80 quadruped; deploy the sim-trained policy; debug the sim-to-real gap firsthand; iterate: refine actuator model → adjust randomisation → retrain.

### Phase 5 — Physical AI features *(stretch)*
ESP32-CAM vision for environment states; Whisper + Claude voice command layer; wire perception → decision → locomotion into one loop.

See the TRD §5 for the technical detail and gating criteria of each phase.

---

## 8. Key product requirements

Requirements are tagged for traceability into the TRD.

| ID | Requirement | Rationale |
|---|---|---|
| **R1** | Every RL concept is coded the day it is learned | You learn an algorithm by watching your own broken version fail, then fixing it |
| **R2** | Tabular form before deep form for every idea (value, policy, exploration, bootstrapping) | A 4×4 grid is debuggable; a neural net is not |
| **R3** | The locomotion environment and reward are **written by hand** in Phase 2, not taken from a library | Manual pain is the curriculum |
| **R4** | Domain randomisation is present from the **first** locomotion training run | Robust-across-randomised-sim ≈ real; sim-perfect ≠ real |
| **R5** | Actuator latency and torque curves are modelled before any hardware transfer is attempted | Ignoring latency is the #1 cause of transfer failure |
| **R6** | Policies are penalised for jerky, high-torque motion (smoothness reward term) | Smooth gaits transfer; aggressive ones don't |
| **R7** | The physics + RL pipeline is deterministic and reproducible (seeded) | ~85–90% of the codebase must be reproducible; only ambiguity-resolution uses AI |
| **R8** | AI/LLM calls (voice, failure diagnosis) are thin, surgical, and isolated from the deterministic core | The physics and RL must not depend on a stochastic model to be correct |
| **R9** | Every training run logs reward-per-episode and is visualised | The learning curve is the #1 debugging tool |
| **R10** | Each phase produces a documented artifact (README + plots/video) before the next phase begins | Understanding must be externalised, and it gates the next phase |

---

## 9. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| "From scratch + full-time + deep RL" is an ambitious stretch | Burnout / half-understood DQN | Protect the tabular foundation first; a simpler, well-understood capstone beats a rushed DQN. Buffer built into the final week. |
| Math becomes a wall | Stall | Stay tabular longer — Weeks 1–3 material + a tabular capstone is already a genuinely strong RL understanding. Deep RL becomes a "Week 7+" follow-on. |
| PyTorch eats too much time | Lost weeks | Fall back to Hugging Face course's pre-built training code; goal is working agents, not framework mastery. |
| The sim score lies (reward hacking) | False sense of success | R4/R6 baked in from day one; evaluate on *randomised* sim, never a single fixed sim. |
| Hardware rabbit-hole | Never finishing the sim learning | Hardware is gated (Phase 4) behind a robust sim policy; it is explicitly optional. |
| Losing which field is actually being pursued | Effort misallocated | The honesty checkpoint (§6) — re-ask periodically whether the pull is RL/physical-AI (sim suffices) or robotics (hardware matters). |

---

## 10. Resolved decisions *(2026-07-01)*

| # | Decision | Consequence |
|---|---|---|
| D1 | **Simulation only — no physical robot.** | **Phase 4 (hardware) and Phase 5 (on-robot physical-AI) are out of scope.** Success target is **S5 (sim mastery)**; **S6 is removed.** The sim-to-real gap is studied *conceptually* and defended-against in training, but never physically crossed. |
| D2 | **URDF: RealAnt.** | Education-first, ships matching PyBullet/MuJoCo sims. Anchors the Phase 2 hand-built env. (No physical build — the URDF is used purely in simulation.) |
| D3 | **Phase 0 runs first, in full.** | The standalone 6-week fundamentals curriculum completes (tabular → DQN → capstone) before any robot work. "Tabular before deep" protected. |
| D4 | **Domain randomisation budget: moderate.** | Since transfer is never physically tested, DR width is tuned for *robustness-as-a-learning-exercise* and reward-hack resistance, not for a specific real robot. |

### Still open (deferred to when reached)
- Which simulator is the Phase 2+ target once PyBullet's teaching job is done — MuJoCo, Isaac Lab, or Genesis?
- Whether a **simulated** perception/voice layer (Phase 5, sim-side only) is pursued as a stretch, or dropped entirely.

> **Scope note:** with D1, TALOS is now a **pure RL-in-simulation learning project**. The robot is a simulated quadruped throughout. This sharpens the focus onto RL and physical-AI *concepts* (per the PRD honesty checkpoint, simulation is genuinely sufficient for these) and removes all hardware cost, procurement, and firmware risk.

---

*The falling is the point. TALOS begins fallen, with no vein at all, and learns — one stumble at a time — how to stand.*
