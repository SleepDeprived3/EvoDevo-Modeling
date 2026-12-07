
## Running log: current build (`physics_engine_revised.py`) relative to the original (`physics_engine.py.bak`)

*Last updated 2026-11-12, after entry 33 (relocation at 90°, 8 paired runs). Add new entries at the top of each subsection.*

### 1. General challenges facing the current build

- **Evolved controllers don't beat a plain sine.**
  - Under the latest settings, a fixed full-range sine on the same body matches or beats the evolved controller in every seed (1.02–1.36×).
  - Only 1 of 3 seeds produced a deterministic rhythm, and no evolved network oscillates on its own.
- **Neural noise is both the main rhythm source and what keeps gaits robust.**
  - With noise, 2 of 3 seeds are noise-driven swingers whose sensors and recurrence contribute 0–15%.
  - Without noise, evolution builds integrated touch-reflex loops, but they move 2–4× less. Two of three are knife-edge: they fail with tiny noise (SD 0.01), a different step size, or a single mutation.
- **Fitness is scored on one noise draw per robot.** Noise-driven winners score only 80–90% of their recorded fitness on fresh noise draws, so selection favours lucky draws.
- **Sensors act as a pacemaker, not as feedback.** Where touch matters (one seed), the robot's own touch sequence delayed half a stride still gives 95% of fitness, so the timing relative to the body isn't used.
- **Bodies stay simple.** Winners have 2–5 bodies, but one muscle does nearly all the work; in one seed a second muscle is idle. Multi-joint coordination evolved only once, in the noise-free run.
- **Wiring is sparse.** Development deals about 6 wires per robot, and an intrinsic oscillator needs a specific multi-wire motif. Self-sustained rhythm is rarely reachable (`claude/ctrnn-capability-audit.md`).
- **Small residual physics artefacts.**
  - Tall two-body stacks topple at the start of the trial; at 1/60 s the impact gives one robot a one-off gain of about 15% of m·g·r (none at 1/240 s), and it isn't exploited.
  - Occasional energy-accounted hops of about 0.1 s.
- **Evolution is slower to start and runs are slower.**
  - Under the implicit Hill rule some seeds need about 60 generations to leave fitness 3–4, and fitness is still rising at generation 100.
  - The per-step mass matrix and force solve cost about 35% more runtime.
- **Limb relocation (`LIMB_OVERLAP_POLICY=relocate`, swept clearance) is physically sound but not adopted (entries 31–33).** In 8 paired runs at 90° it raised bodies (5.95 against 3.81) and sensors (4.35 against 2.80). But it halved heritability (elite offspring keep 0.43 against 0.85), because a mutation to one limb moves others, and it lowered population fitness in 8/8 pairs (0.66×). The extra parts were not used. Off by default.
- **Integration status of the code (resolved 2026-11-08, entry 30).** The revised engine now runs the full pipeline, and the switches that live outside it are in the repo. Remaining caveat: the engine's own defaults are still "off"; the experiment configuration comes from `EXPERIMENT_SWITCHES` in `multi_evodevo/runit.py`.

### 2. Changes from the oldest engine to the most recent one

**Pipeline (2026-11-08)**
- `python/experiments/main.py` imports `physics_engine_revised.py`; `multi_evodevo/simulate.py` calls `python/experiments/runit.py`.
- `main.py` reads a 13th joint column (muscle strength), scales weights by `WIRE_WEIGHT_SCALE`, supports `FITNESS_MODE`, and records a rejected settle as fitness 0.
- Development: muscled free joints with a strength gene, 45° limb-bud inhibition, perpendicular hinge axes, trophic wiring (`TROPHIC_WIRING`).
- `multi_evodevo/runit.py`: `EXPERIMENT_SWITCHES` defaults; multi-run experiments from one master seed, with unique genomes per run and a final random-fitness run; per-run folders; final-generation-only CSV export by default, with `export-all` for later.

**Actuation**
- The hand-written PD controller (`TORQUE_CONTROL`, `PD_KP`/`PD_KD`, torque slew limiter) is replaced by PyBullet's implicit `POSITION_CONTROL`, with `POSITION_GAIN` 0.7 and `VELOCITY_GAIN` 1.0.
  - `SERVO_GAIN_IN_TIME` optionally keeps the servo's time constant fixed in seconds at any step.
- The light-parent safety multiplier (`_inertia_safety_multiplier`, `_sphere_pivot_inertia`) is removed.
- **Muscle strength:**
  - `MUSCLE_STRENGTH_SCALE = 8` multiplies the size³ torque law, so joints can hold their limbs against gravity;
  - the cap is sized from the smaller of the two segments, times the genome strength gene;
  - `jointLimitForce` (20× the cap) makes joint limits actually hold, set in a separate call from `maxJointVelocity`.
- **Muscle model, added:**
  - an antagonistic muscle pair with size-scaled activation dynamics;
  - binary or graded excitation (`MUSCLE_EXCITATION`);
  - the Hill force–velocity curve, explicit or backward-Euler (`HILL_FV`, `HILL_IMPLICIT`). The backward-Euler version uses an effective-inertia mass matrix assembled from body Jacobians, an estimated load, and special handling at joint limits.
- The joint-speed backstop is configurable (`JOINT_SPEED_BACKSTOP`; 100 rad/s removes the energy-injecting 6 rad/s clamp).

**Bodies and joints**
- Collision spheres are full size (0.95 → 1.0), with a 12% joint gap (`JOINT_GAP_FRACTION`) so the range-of-motion clamp stays usable.
- Genome-rigid joints are built as `JOINT_FIXED` at their clamped lock angle (falling back to 0 if that would overlap another body).
- A limb that would overlap another body is pruned instead of the whole robot being rejected (`LIMB_OVERLAP_POLICY`).
  - `LIMB_OVERLAP_POLICY` is now an environment switch; `relocate` (2026-11-11) moves an overlapping limb to the nearest free direction on its parent (limb-bud rule) instead of pruning it. `RELOCATE_CLEARANCE=swept` (default) keeps that clearance across the limb's whole hinge range; `rest` checks only the rest pose.
- Links are created depth-first, so recorded joint indices match PyBullet's. A check raises an error if they ever differ.
- **New switches:**
  - `BODY_MASS_SCALE`: body mass relative to muscle;
  - `SEGMENT_SIZE_RATIO`: developmental bound on adjacent segment sizes;
  - `ROLL_MODE`/`ROLL_CRR`/`SPIN_FRAC`: rolling resistance proportional to body size.
- Sleeping is disabled on every link.

**Sensing**
- The fixed ±0.1 sensor box (`SENSOR_RADIUS`) is replaced by an angular receptive field (`SENSOR_HALF_ANGLE_DEG`) with a contact margin.
- Sensors read contacts in the sphere-centre frame instead of the joint-pivot frame, and every contact point counts, not just the last one per link.
- Sensor modes are phasic, tonic or load (`SENSOR_MODE`), with an optional afferent low-pass filter (`SENSOR_TAU`).

**Controller**
- The stateless feedforward network is replaced by a persistent CTRNN (τ = 0.1 s, bias 0, activation tanh(x/2)).
- Neural noise is Ornstein–Uhlenbeck and seeded per agent (`NEURON_NOISE_SD`), optionally as a synaptic current (`NEURON_NOISE_TAU`).
- Optional automatic neural sub-steps (`NEURON_SUBSTEPS`).
- Hooks for per-neuron τ and bias (`NEURON_TAU_CYCLE`, `NEURON_SELF_GAIN`).
- Control code moved into `_run_controller`, so settle can hold the opening posture.

**Episode and fitness**
- A pre-episode `settle()` runs physics to rest and re-anchors the fitness origin there.
  - It holds the controller's opening posture.
  - Optional perturb-and-re-settle against unstable balance (`SETTLE_PERTURB`).
  - Optional rejection of self-penetrating poses (`SETTLE_REJECT_PENETRATION`).
- `mark_fitness_origin()` supports scoring the second half of the trial only (`FITNESS_MODE=sustained`, set in `main.py`).

**Diagnostics**
- The per-joint CSV gains these columns:
  - base height;
  - ground and self-penetration;
  - whether the evolved range arrived inverted;
  - joint type and lock angle;
  - sensor activity;
  - neuron-state summaries.
