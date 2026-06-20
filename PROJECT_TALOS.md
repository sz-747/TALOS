# TALOS

> *A from-scratch journey into reinforcement learning, physical AI, and sim-to-real robotics — teaching a machine to walk by letting it fall ten million times.*
>
> *Named for the bronze automaton of Greek myth — the giant mechanical guardian, forged by a god, that walked the shores of Crete. The original artificial walker.*

**Status:** Personal learning project (not for commercialisation)
**Author:** Steve
**Domains:** Reinforcement Learning · Physical AI · Robotics · Sim-to-Real Transfer

---

## The One-Liner

Build a quadruped robot that learns to walk *entirely by itself* through reinforcement learning in simulation — the same fundamental technique behind NVIDIA's GR00T, just at hobbyist scale and built from first principles for the sake of understanding it deeply.

Inspired by **"Walnut" (核桃)** — a ~$100 RL-trained robot dog that went viral — but where Walnut's goal was a viral demo, GAITKEEPER's goal is *mastery of the underlying field*.

---

## Why This Project Exists

This is a **learning project, not a product.** Plenty of tools already automate most of this pipeline (Isaac Lab, DrEureka, RobotCAD, urdf_from_step). That's not a problem — it's the curriculum. The entire point is to:

1. **Do the hard parts manually first** — write the environment, tune the reward, suffer the failures.
2. **Then use the real tools properly** — and appreciate exactly what they automate.
3. **Then study the automation** — read the source of the systems that replace the manual work, and understand *why* they work.

> If you skip to the automated tools, you learn nothing.
> If you only do it by hand, you miss the state of the art.
> Doing both, in order, is where the education lives.

---

## The Core Idea

The robot starts knowing **nothing** about walking. In a physics simulation it tries random leg movements, falls constantly, and receives a *reward signal* (move forward = good, fall over = bad). Over millions of iterations a small neural network — the **policy** — gradually discovers how to walk.

```
Iteration 1:        no idea → falls immediately
Iteration 1,000:    leg timing emerging → stumbles forward
Iteration 100,000:  developing a gait → walking awkwardly
Iteration 1,000,000: smooth, natural locomotion → policy converged
```

Nobody programs the gait. It **emerges** from physics + reward, the same way a baby learns to walk through trial and error.

### How it relates to engineering simulation

It's the same family as the bridge/stress simulations engineers run — using simulated physics to avoid expensive real-world failure. But with one profound difference:

| Engineering simulation | Robot RL simulation |
|---|---|
| **Analysis** — test a fixed design | **Discovery** — find the design itself |
| Human designs the solution, sim validates it | Sim *generates* the solution |
| Stops at validation | Adds an automatic learning loop that runs millions of times |

---

## Architecture

Four largely independent components, built and tested separately, wired together at the end:

```
┌──────────────────────────────────────────────┐
│  [1] Simulation + RL Training                 │
│      → trains a policy, exports a tiny file   │
└───────────────────┬──────────────────────────┘
                    │ (neural net weights)
                    ▼
┌──────────────────────────────────────────────┐
│  [2] Policy Deployment                        │
│      → runs inference on robot (ESP32 / RPi)  │
└───────────────────┬──────────────────────────┘
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
┌────────────────┐      ┌────────────────────┐
│ [3] Perception │      │ [4] LLM Voice Layer│
│  camera/vision │      │  speech → command  │
└────────────────┘      └────────────────────┘
```

### The deterministic / probabilistic split

A key design insight: **~85–90% of the codebase is deterministic** (physics, URDF, training loop, deployment). The AI/LLM calls are thin and surgical — used only where deterministic code hits genuine ambiguity (interpreting voice commands, diagnosing why training failed). The physics and RL *must* be reproducible.

---

## The Technology Stack

| Layer | Tool | Role |
|---|---|---|
| **Sim (beginner)** | PyBullet | CPU-friendly, easy to learn on |
| **Sim (production)** | Isaac Lab / MuJoCo / Genesis | GPU-parallel, thousands of envs at once |
| **RL algorithm** | PPO via Stable-Baselines3 | Handles all the gradient math internally |
| **Robot model** | URDF file | Defines geometry, mass, joints, limits |
| **Training compute** | RunPod (rented RTX 4090) | ~$2–10 per training run |
| **Voice (optional)** | Whisper + Claude API | Speech-to-text → command interpretation |
| **Vision (optional)** | OpenCV + lightweight CV models | Environment/state detection |
| **Hardware (optional)** | ESP32 + PCA9685 + servos | The physical body |

---

## The Sim-to-Real Gap — The Heart of the Project

> **The single most important lesson in physical AI.**

A policy that walks *perfectly* in simulation will very often **fail on the first step** in reality. Worse: a reward-maximising agent is brilliant at *exploiting flaws in the simulator* — it may learn to "vibrate" in a way the physics engine misreads as motion. High sim score, total real-world failure. **The sim score lies.**

### The mental model

```
Sim success                          ≠  Real success
Robust-across-randomised-sim success ≈  Real success
```

### What actually closes the gap

1. **Domain Randomisation** — deliberately make the sim *wrong* in thousands of random ways every episode (friction, motor strength, latency, mass, sensor noise). The policy learns to walk across a *distribution* of broken physics, so reality is just one more variation it can handle.
2. **Accurate actuator modelling** — especially servo latency and torque curves. Ignoring latency is the #1 cause of transfer failure.
3. **Smooth, conservative policies** — penalise jerky, high-torque motion. Smooth gaits transfer; aggressive ones don't.

### The design principle this implies

**Don't train a policy that just walks. Train one that walks robustly across a thousand randomised physics models — from day one, even before any hardware exists.** It will look slightly *worse* in sim. That "worse" policy is the one with a real chance of transferring.

---

## Roadmap

### Phase 1 — RL Fundamentals From Scratch *(2–3 weeks)*
Start with the absolute basics, no robots. Make the concepts naked and visible.
- [ ] CartPole with PPO — understand every single line
- [ ] Break the reward deliberately, watch behaviour change
- [ ] Understand policy gradients, value function vs policy, what PPO does to the weights
- [ ] **Read:** OpenAI *Spinning Up in Deep RL*

### Phase 2 — Build a Locomotion Environment By Hand *(3–4 weeks)*
Robots now — but write the environment and reward **manually**, specifically because it's hard.
- [ ] Load an open-source URDF (RealAnt or Spot Micro — skip the CAD pain)
- [ ] Write the observation space and reward function yourself
- [ ] Watch it fail (fall forward, hop in place, walk in circles) — *each failure is the lesson*
- [ ] Add domain randomisation from the start
- [ ] Train a robust walking policy
- [ ] Visualise it walking in the PyBullet GUI

### Phase 3 — Study the Automation *(1–2 weeks)*
Now read the code of the systems that automate what you just did by hand.
- [ ] Read & run **DrEureka** — LLM-generated rewards + domain randomisation
- [ ] Recognise exactly which manual pain each component replaces
- [ ] Explore **Isaac Lab** for production-grade, GPU-parallel training

### Phase 4 — Hardware & Sim-to-Real *(post-HSC / optional)*
The real, messy, defining challenge of robotics.
- [ ] Build a ~$80 quadruped (3D-printed Spot Micro / RealAnt-style)
- [ ] Deploy the sim-trained policy
- [ ] Debug the sim-to-real gap firsthand
- [ ] Iterate: refine actuator model → adjust randomisation → retrain

### Phase 5 — Physical AI Features *(stretch)*
- [ ] ESP32-CAM vision for environment states
- [ ] Whisper + Claude voice command layer
- [ ] Wire perception → decision → locomotion into one loop

---

## What Success Looks Like

This is a **learning** project, so success is measured in understanding, not in a product:

- ✅ Can explain *why* PPO works, not just run it
- ✅ Have personally felt the reward-shaping → behaviour relationship through failure
- ✅ Deeply understand the sim-to-real gap and the techniques that close it
- ✅ Can read cutting-edge robotics RL papers/code (Eureka, DrEureka) and *get* them
- ✅ (Stretch) A physical robot that walks — trained entirely by itself

---

## The Three Things Being Learned

| Domain | Depth achievable in sim-only | Needs hardware? |
|---|---|---|
| **Reinforcement Learning** | Deep — this is the core | No |
| **Physical AI** | Concepts: embodiment, sensorimotor loop, perception→action | Partly |
| **Robotics** | Conceptual only — the field is *defined* by messy physical reality | **Yes, eventually** |

> Be honest about which one is pulling you. If it's RL and physical AI as *concepts*, simulation is genuinely sufficient. If it's *robotics* — the embodied, real-world-is-messy part — then hardware eventually matters, and the sim-to-real struggle is the whole point.

---

## Key Resources

- **OpenAI Spinning Up in Deep RL** — best RL learning resource, free
- **Stable-Baselines3 docs** — clean, practical PPO
- **RealAnt** (paper + repo) — open-source low-cost quadruped built *for education*, with matching MuJoCo/PyBullet sims
- **DrEureka** (repo) — LLM-guided reward + domain randomisation, the Phase 3 study target
- **Isaac Lab tutorials** — production-grade tooling when ready

---

## Guiding Philosophy

> *Walnut's achievement wasn't a single innovation — it was integration and cost engineering on top of standard RL. TALOS's achievement is different: not to build something new, but to understand something deeply. The robot falling ten million times in simulation isn't a means to an end. The falling is the point.*

---

*The myth says Talos was given life by a single vein of ichor running from neck to ankle, sealed by one bronze nail. Pull the nail and the giant falls. This Talos is the inverse — it begins fallen, with no vein at all, and learns, one stumble at a time, how to stand.*
