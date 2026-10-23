# TALOS — Technical Requirements Document

**Project:** TALOS — learning to walk through reinforcement learning
**Status:** Draft v1 · 2026-07-01
**Companion doc:** [Product Requirements Document](./PRD_TALOS.md)
**Traceability:** requirement IDs (R1–R10) refer to PRD §8.

---

## 1. Purpose & scope

This document specifies the technical architecture, stack, interfaces, and per-phase engineering plan to deliver the PRD goals. It covers the simulation + RL training system, the deployment path to hardware, and the thin AI layer — with explicit attention to the sim-to-real gap, which is the defining technical challenge.

Out of scope: mechanical/CAD design (uses existing URDFs), and any production/serving concern (this is a learning system, not a service).

---

## 2. Architecture overview

Four largely independent components, built and tested separately, wired together only at the end.

```
┌──────────────────────────────────────────────┐
│  [1] Simulation + RL Training                 │
│      → trains a policy, exports a tiny file   │
└───────────────────┬──────────────────────────┘
                    │ (neural-net weights: policy.onnx / .pt)
                    ▼
┌──────────────────────────────────────────────┐
│  [2] Policy Deployment                        │
│      → runs inference on robot (RPi / ESP32)  │
└───────────────────┬──────────────────────────┘
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
┌────────────────┐      ┌────────────────────┐
│ [3] Perception │      │ [4] LLM Voice Layer│
│  camera/vision │      │  speech → command  │
└────────────────┘      └────────────────────┘
```

### 2.1 The deterministic / probabilistic split (R7, R8)

A core architectural constraint: **~85–90% of the codebase is deterministic** — physics, URDF, training loop, deployment, inference. The AI/LLM calls are thin and surgical, used *only* where deterministic code hits genuine ambiguity:

- interpreting a natural-language voice command → a discrete command enum, and
- diagnosing *why* a training run failed → a human-readable hypothesis.

The deterministic core must never call into a stochastic model to be *correct*. LLM output is advisory or maps to a fixed command set; it is quarantined behind a typed interface (TRD §8). Every physics/RL run is seeded and reproducible.

---

## 3. Technology stack

| Layer | Tool | Role | Phase introduced |
|---|---|---|---|
| Language | Python 3.11+ via Miniconda (one env, `rl`) | Everything | 0 |
| Array math | NumPy | Backbone of all tabular methods | 0 |
| Environments | Gymnasium (Farama) | Standard RL env API | 0 |
| Plotting | Matplotlib | Reward-per-episode curves (R9) | 0 |
| Deep-learning | PyTorch | Neural nets for deep RL | 0 (wk 4) |
| Sim (beginner) | **PyBullet** | CPU-friendly, easy to learn/debug on | 1–2 |
| Sim (production) | Isaac Lab / MuJoCo / Genesis | GPU-parallel, thousands of envs | 3+ |
| RL algorithm | **PPO** via Stable-Baselines3 | Handles gradient math internally | 1 |
| Robot model | **URDF** (RealAnt or Spot Micro) | Geometry, mass, joints, limits | 2 |
| Training compute | RunPod (rented RTX 4090) | ~$2–10 / training run | 2+ |
| Policy export | ONNX or TorchScript | Tiny weights file → deployment | 2→4 |
| Deploy target | Raspberry Pi (primary) / ESP32 + PCA9685 + servos | Physical body | 4 |
| Voice (optional) | Whisper (STT) + Claude API (intent) | Speech → command enum | 5 |
| Vision (optional) | OpenCV + lightweight CV models | Environment/state detection | 5 |

**Stack decision principle (Ponytail / R-lazy):** use the library that owns the hard math (SB3 for PPO), a native/existing URDF over CAD, and CPU over GPU until a run measurably needs the GPU. Only climb to Isaac Lab/MuJoCo when PyBullet's teaching job is done.

---

## 4. Component specifications

### 4.1 [1] Simulation + RL training

The heart of the system. Splits into an **environment**, a **training loop**, and an **evaluation harness**.

**Environment (`env/`)** — a Gymnasium-compatible environment wrapping a PyBullet simulation of the quadruped.

- **Observation space (R3, hand-written):** joint angles + joint velocities, base orientation (roll/pitch, or quaternion), base angular velocity, and the previous action. (No global position — the policy must generalise across locations.)
- **Action space:** per-joint target positions (or position deltas) for the servos, continuous, clipped to joint limits from the URDF.
- **Reward function (R3, R6, hand-written):** a shaped sum, each term individually loggable —
  - `+` forward velocity along the target heading (the primary drive),
  - `−` energy / torque magnitude (smoothness, R6),
  - `−` action rate-of-change (jerk penalty, R6),
  - `−` deviation from upright / body height below threshold (fall penalty),
  - `−` termination penalty on fall.
  The reward is authored by hand in Phase 2, deliberately, and iterated by breaking it and observing behaviour (R1).
- **Termination:** body height below threshold, excessive tilt, or max-episode-length.
- **Reset:** re-randomise the physics (see below) and place the robot in a slightly perturbed neutral stance.

**Domain randomisation (`env/randomize.py`) — R4, present from the first run.** Every `reset()` samples a new physics world from a distribution:

| Parameter | Randomised because |
|---|---|
| Ground friction | Real surfaces vary; a friction-brittle gait fails on carpet vs. tile |
| Motor strength / torque scale | Real servos are weaker and vary unit-to-unit |
| **Actuator latency** (R5) | The #1 cause of transfer failure — the action lands milliseconds late |
| Link masses / inertia | The URDF mass is never exactly right |
| Sensor noise on observations | Real encoders/IMUs are noisy |
| External pushes (occasional) | Robustness to disturbance |

The policy learns to walk across a *distribution* of broken physics, so reality is one more variation it can handle. This directly implements the PRD's governing principle: train the robust policy, not the sim-perfect one.

**Training loop (`train/`)** — PPO via Stable-Baselines3. Responsibilities: instantiate N parallel envs, run PPO, checkpoint policies, and log every reward term + total reward per episode to Matplotlib/TensorBoard (R9). Seeded for reproducibility (R7).

**Evaluation harness (`eval/`)** — **evaluates on randomised sim, never a single fixed sim.** Reports mean/variance of episode return across randomised worlds; renders a PyBullet GUI video of the trained gait; flags reward-hacking signatures (e.g. high return with near-zero net displacement — the "vibrating in place" exploit).

**Output:** a tiny policy-weights file (`policy.onnx` / `policy.pt`) — the entire interface to deployment.

### 4.2 [2] Policy deployment

Runs inference of the exported policy on-robot.

- **Input:** live sensor readings assembled into the exact observation vector the policy was trained on (same order, same scaling — a mismatch here is a silent, total failure).
- **Compute:** policy forward-pass (ONNX Runtime on Raspberry Pi; or a quantised net on ESP32).
- **Output:** joint targets → servo driver (PCA9685 → PWM → servos).
- **Loop rate:** fixed control frequency matching the sim's control timestep — latency here must match what was modelled in randomisation (R5).
- **Safety:** software joint-limit clamp, a hard e-stop, and a torque/current ceiling.

### 4.3 [3] Perception (optional, Phase 5)

ESP32-CAM or Pi camera → OpenCV / lightweight CV model → discrete environment-state features fed into the decision loop. Deliberately lightweight; not part of the core locomotion learning.

### 4.4 [4] LLM voice layer (optional, Phase 5)

Whisper (speech → text) → Claude API (text → a **discrete command enum**: `walk_forward`, `stop`, `turn_left`, …). The LLM never emits joint commands; it only resolves ambiguous natural language to a fixed, validated command set that the deterministic controller understands (R8).

---

## 5. Phased engineering plan

Each phase gates the next. No phase begins until the prior phase's artifact (R10) exists.

### Phase 0 — RL fundamentals from scratch *(≈6 weeks)*
Per the [6-week curriculum](../2026-06-20-rl-from-scratch-study-plan.md). Tabular-before-deep (R2): bandits → MDPs/dynamic programming → MC/TD/SARSA/Q-learning → function approximation/PyTorch → DQN/REINFORCE → capstone. **Deliverables:** reusable tabular Q-learning agent (S2), DQN on LunarLander + REINFORCE on CartPole (S3). **Gate:** capstone repo with README + demo gif reproducible by a third party.

### Phase 1 — RL fundamentals, robot-framed *(2–3 weeks)*
CartPole with PPO (SB3), read line-by-line. Deliberately break the reward and observe behaviour change (R1). Understand policy vs. value function and what PPO does to the weights. **Gate:** written explanation of PPO's mechanism + a working CartPole PPO run.

### Phase 2 — Hand-built locomotion environment *(3–4 weeks)*
Load quadruped URDF into PyBullet. **Hand-write** observation space + reward (R3). Watch it fail informatively (fall forward, hop in place, walk in circles) — each failure is a logged lesson. **Add domain randomisation from the first training run (R4), including actuator latency (R5) and smoothness penalties (R6).** Train a robust policy; evaluate on randomised sim; render the gait. **Gate:** PyBullet GUI video of a robust walking gait + reward-term plots + a README naming which reward term produced which behaviour.

### Phase 3 — Study the automation *(1–2 weeks)*
Run DrEureka (LLM-generated rewards + DR) and read its source; map each component to the manual pain it replaced in Phase 2. Stand up Isaac Lab for GPU-parallel training and compare throughput. **Gate:** a written walkthrough mapping DrEureka/Isaac components → manual steps (S5).

### Phase 4 — Hardware & sim-to-real *(optional, gated)*
Only begins with a robust sim policy in hand. Build ~$80 quadruped; deploy exported policy; measure the real gap; iterate the loop: refine actuator model → adjust randomisation → retrain. **Gate:** real robot takes real steps (S6), or a documented account of exactly where and why transfer failed.

### Phase 5 — Physical AI features *(stretch)*
Perception + voice layers wired into one perception → decision → locomotion loop.

---

## 6. The sim-to-real gap — technical treatment

This is the defining engineering risk and gets first-class handling, not an afterthought.

**Failure model:** a reward-maximising agent exploits simulator inaccuracies. Classic signature — the policy "vibrates" in a way PyBullet misreads as forward motion: high sim return, zero real displacement. **The sim score lies.**

```
Sim success                          ≠  Real success
Robust-across-randomised-sim success ≈  Real success
```

**The three technical levers (from PRD, made concrete):**

1. **Domain randomisation (§4.1)** — train across a distribution of broken physics, from day one. The primary lever.
2. **Accurate actuator modelling (R5)** — model servo latency and torque curves explicitly; randomise around them. The single highest-leverage item for transfer.
3. **Smooth, conservative policies (R6)** — reward-penalise jerk and high torque; smooth gaits transfer, aggressive ones don't.

**Detection in the eval harness:** flag any policy whose high return coincides with near-zero net base displacement, or whose action signal is dominated by high-frequency content (a vibration/reward-hacking tell). A policy that looks slightly *worse* under randomised eval but smoother is the one to keep.

---

## 7. Data, interfaces & artifacts

| Artifact | Format | Produced by | Consumed by |
|---|---|---|---|
| Robot model | URDF (+ meshes) | External (RealAnt/Spot Micro) | Env, sim |
| Observation vector | fixed-order float array | Env / on-robot sensor assembly | Policy |
| Action vector | fixed-order float array (joint targets) | Policy | Sim / servo driver |
| Trained policy | ONNX / TorchScript weights | Training loop | Deployment |
| Training logs | TensorBoard / CSV + Matplotlib PNG | Training loop | Human, eval (R9) |
| Reward config | typed config (dataclass / YAML) | Human (hand-authored) | Env |
| Voice command | discrete enum | LLM layer | Controller (R8) |

**Interface contract that matters most:** the observation vector's order and scaling must be *byte-for-byte identical* between training and on-robot deployment. This is the most common silent sim-to-real failure and is asserted at both ends.

---

## 8. Cross-cutting technical requirements

- **Reproducibility (R7):** every physics + RL run is seeded; the same seed + config reproduces the run. No `Date.now()`/unseeded RNG in the deterministic path.
- **AI isolation (R8):** all LLM/Whisper calls sit behind a typed boundary (input: text; output: a validated enum or a human-readable string). The deterministic core has zero runtime dependency on model output for correctness.
- **Observability (R9):** reward-per-episode and each reward term are logged and plotted for every run — the primary debugging surface.
- **Env parity:** one Conda env (`rl`), pinned. Training compute (RunPod) mirrors the local env to avoid "works locally, breaks on the GPU" drift.
- **Version everything (portfolio-as-repo):** code, configs, plots, and READMEs are committed per phase; the repo *is* the portfolio and the evidence of the PRD success criteria.

---

## 9. Testing & verification strategy

Learning-project-appropriate — enough to catch real breakage, no heavyweight framework (Ponytail).

| Layer | What's verified | How |
|---|---|---|
| Env mechanics | `reset()`/`step()` return correctly shaped, in-bounds obs/reward/done | A small `test_env.py` self-check |
| Reward terms | Each term produces the expected sign for a hand-constructed state | Assert-based unit checks |
| Domain randomisation | Sampled params stay within configured ranges; each reset differs | Assertion over N resets |
| Determinism (R7) | Same seed + config → identical trajectory | Replay assertion |
| Reward hacking | Eval flags high-return / low-displacement policies | Eval-harness rule |
| Sim-to-real (Phase 4) | Observation vector parity sim vs. on-robot | Asserted at both ends |

Non-trivial logic (reward function, env step, randomisation) carries one runnable check; trivial glue does not.

---

## 10. Technical risks

| Risk | Mitigation |
|---|---|
| Reward hacking passes sim, fails real | DR from day one (R4) + eval-harness detection (§6) + smoothness penalty (R6) |
| Observation mismatch sim↔robot | Byte-for-byte parity contract, asserted both ends (§7) |
| Actuator latency ignored | Modelled and randomised explicitly (R5) — treated as the #1 transfer lever |
| GPU cost / time overrun | CPU (PyBullet) until a run measurably needs GPU; RunPod only for heavy Phase 2+ runs |
| PyTorch / SB3 learning curve | Lean on SB3 + HF pre-built code; delegate gradient math, don't re-derive it |
| Tooling replaces understanding | Phase order enforces hand-built (Phase 2) *before* automation (Phase 3) |

---

## 11. Resolved technical decisions *(2026-07-01)*

| # | Decision | Impact on this TRD |
|---|---|---|
| D1 | **Simulation only.** | **Component [2] deployment, Phase 4, and on-robot Phase 5 are out of scope.** The exported policy is consumed by the *sim* eval harness, not a robot. Deploy target, servo driver, e-stop, and observation-parity-on-robot (§7) no longer apply. Policy export (ONNX/TorchScript) is now optional — the policy stays in-process for sim eval. |
| D2 | **URDF: RealAnt** (matching PyBullet sim). | Anchors §4.1 env authoring in Phase 2. |
| D3 | **Phase 0 first, in full.** | §5 plan runs sequentially from Phase 0 Week 1. |
| D4 | **DR budget: moderate**, tuned for robustness-as-learning + reward-hack resistance (not a specific real robot). | §4.1 / §6 randomisation ranges are a teaching knob, not a transfer-critical spec. |

**Sim-to-real, restated under D1:** the gap is now a *conceptual and defensive* target, not a physical one. Domain randomisation, actuator-latency modelling, and smoothness penalties are still built (they are the lesson), and the eval harness still detects reward hacking on randomised sim — but no physical transfer is attempted. The observation-parity contract (§7) collapses to a single sim boundary.

### Still open (deferred to when reached)
- **Production simulator:** MuJoCo vs. Isaac Lab vs. Genesis once PyBullet's teaching role ends (Phase 3+).
- **Simulated perception/voice** (Phase 5, sim-side): pursued as a stretch or dropped.

> Near-term plan (Phase 0 + Phase 1) is unaffected by the still-open items — both live in Phase 2+.

---

*The physics and RL must be reproducible; the intelligence must emerge from reward, not be programmed. Nobody writes the gait — it is discovered, one randomised fall at a time.*
