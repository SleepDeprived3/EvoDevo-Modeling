
## Running log: current build (`physics_engine_revised.py`) relative to the original (`physics_engine.py.bak`)

*Last updated 2026-12-28 (robot records in the run database; resumable runner; free/rigid rule and tendon compliance gene, entry 49), after entries 39–48 (limb capability and ceiling tests, energy budget, longer joints, series-elastic tendon, g = −4). Add new entries at the top of each subsection.*

### 1. General challenges facing the current build

- **One working muscle remains the outcome in every condition tested (entries 39–48).** On flat ground, with an optimal open-loop drive, no multi-limb body beats the one-limb robot (57.3 against 48.5 at best); rough terrain narrows the gap only to 17%. An energy budget brings one two-limb design level under the current strength rule, but evolution doesn't find it. The tendon, longer joints and low gravity raise the share of robots carrying extra muscles (up to 19%), yet no top robot coordinates two working limbs. The likely causes: the task (flat ground, distance in a fixed time) rewards rolling-like levers; a new limb disrupts the tuned controller before it can pay (premature body–brain convergence); sphere limbs are their own feet; legs do only one job.
- **Tendon timestep sensitivity (entries 47–48).** With `TENDON=1` most robots agree between 1/60 and 1/240 s, but some (one evolved run in each tendon experiment) score about half at 1/240 s even with noise off. Not the joint limits, self-contact or energy accounting; cause not yet found. Resolve before relying on tendon results.
- **Shared io folder (found in entry 44).** `runit.make_io_file` gives every process with the same population, error rates and gravity the same `../io/` folder, so two concurrent experiments with identical settings overwrite each other's blueprints and score robots as other robots. Fixed 2026-12-27: experiment runs now use their own `run_XX/io/` folder (see Runner, section 2); only calls without a run folder still share `../io/`.
- **Low gravity (entry 48)** doesn't produce limbs in this build: distance rises slightly (median 42.1 against 39.1), robots with ≥ 2 muscles become rarer (0.7% against 4.4%), and top robots hop.
- **Entry 38 (8 runs × 100 generations, entry 37's wiring rules + gene-determined part-wire direction):** fitness keeps rising after generation 50 (best median 26.4 → 39.4). Bodies diversify (only 40% two spheres at generation 99; 35% with ≥ 2 muscles), but every multi-muscle top robot depends on one muscle. Three runs evolve deterministic control (a pattern generator and two touch reflexes); no physics exploits. The direction rule did not restore heritability (elite keep 0.59 against 0.75 for entry 36). A matched 8 × 100 control is still needed.
- **Pruned limbs misroute the network (found in entry 37).** When the builder prunes an overlapping limb it renumbers the kept joints and drops sensors without remapping, so later joints and sensors read the pruned parts' wires (9% of recent robots had misaligned joint columns, 15% sensor rows). `BUILT_ONLY_WIRING=1` fixes it and should become the default.
- **Wiring rules (entry 37)** (`WIRING_MODE=affinity`, `PART_WIRES=1`, `BUILT_ONLY_WIRING=1`) give about 1.8× the working neurons and live wires, more deterministic and touch-driven controllers (7 and 9 of 12 top robots, against 3 and 3), and an intrinsic 5-neuron pattern generator in one run. Fitness is higher in most measures (best ever median 40.5 against 32.5) but not consistently, and heritability is lower in every pair (0.58 against 0.75). Bodies stay two spheres and one muscle. All off by default.
- **Base-scored fitness paid for turning on the spot; centre-of-mass scoring fixes it (Dec 13 replay, entry 36).** With `FITNESS_POINT=com`, muscled free joints and faster, stronger muscles (`HILL_VMAX=12`, `MUSCLE_STRENGTH_SCALE=16`), real travel roughly doubled (best robot median 31.0 against 14.4 for the baseline re-scored the same way; higher in 4 of 4 pairs), with no launches or self-contact energy gain. Bodies still collapse to two spheres and one muscle, and 3 of 4 runs are still noise-driven. All four switches stay off by default.
- **The self-contact energy bug takes over whenever honest movement is scarce (entry 35).** With noise lowered, the range output map and reciprocal wiring, flagged robots carried 95–99% of the population's fitness in 3 of 8 runs at g = −10. One new form: a muscle pressing a limb into the robot's own body propels it with zero muscle work, leaking about 0.023 m·g·r per trial, below the earlier 0.05 audit threshold. Fixing it (an in-trial energy or self-contact check) comes before further controller experiments.
- **Lower/slower noise + `OUTPUT_MAP=range` + `RECIPROCAL_WIRING` (entry 35)** made top robots touch-driven (10 of 12 clean moving robots) and mostly deterministic, with controllers within 1.23× of their bodies' best open-loop drive. But fitness fell about 4× (best clean robot median 4.0 against 17.2, 0/8 pairs), because early generations have little movement to select on and populations settle on low-ceiling bodies. The evolved robots depend on the range map, tolerate either noise level, and don't use the reciprocal rule. All three stay off by default.
- **Wire overproduction (`WIRE_OVERPRODUCTION=3`) makes networks denser but doesn't change final fitness (entry 34).** In 8 paired 50-generation runs at g = −10 it gave 1.6× the connections, more loops and more moving muscles, and faster early adaptation (population mean at generation 20 higher in 7/8 pairs), with unchanged heritability and physics. Fitness at generation 49 was the same. Controllers stayed mostly noise-driven, but one run evolved an intrinsic oscillator (0.87 Hz) that was the best robot of either arm. Off by default; its competition step can leave a robot with no wires (fix noted in entry 34).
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

**Robot records in the run database (2026-12-28)**
- Each run database has a `robots` table, one row per robot per generation (key: `gen`, `sim_num`), written in the same transaction as the robot's `gen<N>` row. Nothing else changes: selection, CSV export and the `gen<N>` tables are as before, and scores are identical.
- Source: the physics process writes `sim_<n>_robot.json` beside `sim_<n>.dat` after scoring (`main.py`, `save_robot_record`), describing the robot as built (after limb pruning, range clamping and network mapping); `AArunit.run_one` adds each built joint's `JR_FR+`/`JR_FR−` totals from development (`robot_row`). A record error can't cost a result (status `record_error`).
- Columns (lists are JSON text, one entry per built joint, in blueprint order):
  - `status`: `ok`, `invalid_build`, `settle_rejected`, `aborted` (no buildable frame or network), `not_simulated` (random-fitness run), `no_record`, `record_error`; `fitness`.
  - Body: `n_bodies`, `body_sizes`.
  - Joints: `n_joints`, `joint_cols` (blueprint columns), `joint_fr` ([FR+, FR−]), `joint_free` (as built: a genetically free joint whose range the builder collapsed to one angle is immobile, so `false`), `joint_limits` (built range), `joint_evolved_limits`.
  - Muscles: `n_muscles`, `muscle_present`, `muscle_strength` (null without a muscle), `tendon_strain` (the genome value; null unless `FREE_RIGID_RULE=threshold`).
  - Network: `n_sensors`, `n_neurons`, `n_wires`, `n_working_neurons` (a directed path to a built, muscled joint), `network` = `{"s": sensor rows, "n": neurons, "j": joint columns, "edges": [[src, dst, weight], ...]}` with labels `s0`/`n1`/`j2` and weights as the controller uses them (after `WIRE_WEIGHT_SCALE`).
- Resuming deletes the partial generation's `robots` rows too, and creates the table in a database from before 2026-12-28.
- Checks (entry-38 settings, g = −10): genomes and fitness identical to entry 38 (180 of 180 robots); every `robots` fitness equals its `gen<N>` fitness; 8 of 8 rows reproduced exactly by replaying the robot; a run killed partway through generation 2 (27 rows written) and resumed has 60 rows per generation, identical to the uninterrupted run; an older database resumed by this code gains the table; threshold-rule runs record FR totals, strains and muscles consistently; the random-fitness run records `not_simulated`/`aborted`.

**Runner: resumable runs and private io folders (2026-12-27)**
- `AArunit.run_generations(..., run_dir, resume=False)`: with a run folder (every experiment run), blueprints go to `run_XX/io/` instead of the shared `../io/`, so concurrent experiments with the same population size, error rates and gravity no longer score robots as other robots (entry 44). Results are unchanged; the files are temporary.
- `resume=True` continues after the last complete generation L: the run's stream `RandomState(evo_seed)` is advanced by L+1 seed draws (and the random-fitness stream by L+1 draws), generation L+1 is re-selected from L's stored fitnesses and germlines with L's selection seed, and rows of a partial generation are deleted. New helpers: `complete_generations`, `_rebuild_after`, `_germlines`, `_resume_state`.
- `evolve_run(..., resume=True)` (default): an interrupted run's database is resumed instead of being moved to `*.incomplete-<time>` and restarted. It refuses (and falls back to the old restart) if generation L rebuilt from L−1 doesn't match the database, e.g. a database from different code or settings; `resume=False` restores the old behaviour. Finished runs are skipped as before.
- Checks (entry-38 settings, g = −10): a fresh run matches entry 38's run 1 (180 of 180 robots); a run killed partway through generation 2 and restarted matches through generation 4 (300 of 300); two identical experiments run at once both match (the old code corrupted one: 59/60 and 48/60); the random-fitness run resumes identically (360 of 360); a tampered database is refused, moved aside and restarted, with an identical final result.

**Joint rule and tendon compliance gene (2026-12-27)**
- `FREE_RIGID_RULE` (sim config `DevelopmentConfig`, default `sign` = legacy). `threshold`: in `AAsubpart.py`, the `JR_FR±` balance b = (FR+ − FR−) / (FR+ + FR− + 2·c·updates) decides, with c = `FR_PSEUDOCOUNT` (default 1, one virtual FR codon on each side over the part's development updates).
  - b = 0 (no FR regulators, or equal amounts) is a free joint; the joint is rigid only when b ≤ −`FR_RIGID_THRESHOLD` (default 0.5).
  - A free joint gets a tendon strain on a log scale centred on the default: strain = √(min·max) · (max/√(min·max))^(b/threshold), clamped, with `TENDON_STRAIN_MIN` 0.05 and `TENDON_STRAIN_MAX` 0.8 rad (default 0.2 at b = 0). With `MUSCLED_FREE_JOINTS=1`, every free joint is muscled, as before.
  - No codon, regulator or development change: genomes build the same parts; only the free/rigid read-out and the new compliance differ.
- `Joint_Characteristics` and the blueprint `OutputJoint` gain `tendon_strain` (default None); `export.py` writes it as a 14th joint column only when it is set, so default blueprints are unchanged. `main.py` reads it as `joint.tendon_strain`.
- `TENDON_STRAIN_MODE` (sim config `MuscleConfig`, default `fixed`): `gene` gives each muscle its own tendon stiffness, k = torque cap ÷ its genome strain (stored in `_init_muscles`; joints without one use `TENDON_STRAIN`). Only used with `TENDON=1`.
- `runit.py` records `FREE_RIGID_RULE`, `FR_RIGID_THRESHOLD`, `FR_PSEUDOCOUNT`, `TENDON_STRAIN_MIN`, `TENDON_STRAIN_MAX` and `TENDON_STRAIN_MODE` at their legacy values; older configs fill them in when matching.
- Restored: `_actuate_tendon` in `engine/muscle_actuation.py` (missing since 2026-12-25) and the entry-36 fitness origin (`self.scored_position()`) and relative import in `engine/AA_settle.py`.

**Layout (2026-12-25)**
- `simulation/python_sim_revised/interface/` is gone:
  - `interface/main.py` → `python_sim_revised/main.py` (beside `engine/`);
  - `interface/runit.py` → `python_sim_revised/sim_runner.py` (renamed so it can't clash with `multi_evodevo/runit.py`);
  - `interface/sim_config.py` → `engine/sim_config.py`.
- Engine modules import their settings relatively (`from .sim_config import CONFIG`), so they resolve however the engine is imported and in any editor. `main.py` imports `engine.sim_config`; `multi_evodevo` imports `simulation.python_sim_revised.engine.sim_config` (and the runner as `simulation.python_sim_revised.sim_runner`). `develop.py` now adds only `python_sim_revised/` to the path.
- `pyrightconfig.json` (repo root) lists `simulation/python_sim_revised` for the editor; it is needed only for `develop.py`'s import of `engine.placement_check`.
- No behaviour change: replays and two generations of entry 38's run 1 are identical (120 of 120 robots). Earlier notes that name `interface/` paths describe the old layout.
- (2026-12-27) `multi_evodevo`'s `develop.py`, `subpart.py`, `runit.py` and `test_joint_mounts.py` are now `AAdevelop.py`, `AAsubpart.py`, `AArunit.py` and `test_genomes.py`. Imports use the new names in the bare style (`AArunit` imports `AAdevelop as develop` and `AAsubpart as subpart`; `blueprint.py`, `initiate.py` and `AAdevelop.py` import from `AAsubpart`/`AAdevelop`). Two generations of entry 38's run 1 and of entry 49's test run are identical (240 of 240 robots).

**Muscles and joints (2026-12-22)**
- `TENDON` (sim config `MuscleConfig.tendon`, default off) and `TENDON_STRAIN` (default 0.2 rad): series-elastic tendon in `engine/muscle_actuation.py` (`_actuate_tendon`, called from `actuate_joint` when on).
  - Each muscle has its own contractile angle; joint torque = k·(contractile angle − joint angle), with k = torque cap ÷ `TENDON_STRAIN` (the joint-angle stretch at full isometric force).
  - The antagonist pair's excitation and activation follow the servo path's rules, measured from the contractile angle.
  - The contractile speed and the tendon torque are solved together by backward Euler with the joint-inertia estimate (bisection; unique root), and the torque is applied with `TORQUE_CONTROL` after PyBullet's motor is freed once. Joint limits and contacts stay implicit.
  - Off reproduces the servo exactly.
- `JOINT_GAP_FRACTION` (placement config, default 0.12, now an environment switch): distance from the pivot (on the parent's surface) to the child's surface, as a fraction of the smaller radius. Larger values widen the safe swing (0.5 → about ±69°, 1 → ±95°, 2 → ±138°); the space between is a weightless link without a collision shape. `RELOCATE_CLEARANCE_FRACTION` (default 0.12) keeps relocation clearance at its old value.
- `runit.py` records `TENDON` and `JOINT_GAP_FRACTION` in `EXPERIMENT_SWITCHES` at their legacy values ('0', '0.12'); older configs fill them in when matching.
- Not in this build: the metabolic energy budget (`ENERGY_BETA`) used in entries 43, 44, 47 and 48 exists only in the cloud test copy.

**Wiring rules (2026-12-14)**
- (entry 38) `PART_WIRE_DIRECTION` (default `gene`): a neuron's own wire is an output if its output slots ≥ input slots, else an input (`alternate` = entry 37). `BUILT_ONLY_WIRING` is now **on by default**; experiments created earlier resume only with `BUILT_ONLY_WIRING=0`.
- `WIRING_MODE` (sim config `WiringConfig.mode`, default `rotation`): `affinity` picks each wire's source and target by chemoaffinity. Receptors are the wire gene's silent BR_S/BR_J location balances; ligands are the same regulators in sources (BR_S) and targets (BR_J). The best cosine match with a free slot wins.
- `PART_WIRES` (default off): every sensor and neuron brings one wire (sensors output; neurons alternate output/input), weighted by its own gene's WR_W/WR_D regulators, within slot limits, never to itself.
- `BUILT_ONLY_WIRING` (default off): development runs the builder's limb-overlap check (`engine/placement_check.py`) and deals sensors, neurons and wires only to parts that will be built; `AA_builder.py` maps network columns by blueprint position.
- Trophic pruning was not changed: a neuron with a wire to another neuron already survives.

**Fitness and muscles (2026-12-14)**
- `FITNESS_POINT` (sim config `FitnessConfig.point`, default `base`): `com` scores the horizontal displacement of the mass-weighted centre of mass. The settle re-anchoring and `FITNESS_MODE=sustained` use the same point.
- `HILL_VMAX` (sim config, default 6): sets the Hill curve's end, the servo's `maxVelocity` and the graded-excitation saturation speed together.
- `MUSCLE_STRENGTH_SCALE` (sim config `MuscleConfig.strength_scale`, default 8).
- `MUSCLED_FREE_JOINTS` (sim config `DevelopmentConfig`, read by `subpart.py`; default off, as the module constant was).
- `runit.py` records all four in `EXPERIMENT_SWITCHES` at their legacy values; older configs fill them in when matching.

**Wiring (2026-12-13)**
- `RECIPROCAL_WIRING` (sim config `WiringConfig.reciprocal`, default off; read by `develop.py`): when a wire forms from neuron A to neuron B, B's next neuron-bound wire returns to A if A has a free input slot. No gene controls it.
- `WIRE_OVERPRODUCTION` (development switch in `multi_evodevo/develop.py`, default 1 = unchanged): every wire gene is dealt k times with k× slot counts, then each target keeps its `input_num` strongest incoming wires and neurons left without a target die (`compete_for_targets`). Recorded in `config.json`.

**Pipeline (2026-11-08)**
- (2026-12-13) `runit.py` records `OUTPUT_MAP` and `RECIPROCAL_WIRING` in `EXPERIMENT_SWITCHES` (legacy values), and `_config_matches` treats a switch missing from an older `config.json` as its legacy value, so older experiments still resume.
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
- `OUTPUT_MAP` (sim config `MuscleConfig.output_map`, default `pi`; 2026-12-13, revised 2026-12-14):
  - `range`: the joint rests at its minimum angle, and excitation pulls it up its clamped range: low + (high − low)·max(0, tanh(x/2)). Negative input leaves it at rest. If another of the robot's bodies blocks the way down, the joint holds its angle and rests on that body instead of pressing into it.
  - `range_mid`: entry 35's version (then called `range`), mid + half·tanh(x/2), resting mid-range.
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
