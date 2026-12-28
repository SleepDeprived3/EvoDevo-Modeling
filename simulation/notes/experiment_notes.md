# EvoDevo PyBullet simulation: experiment log (2026-09-12 to 2026-11-08)

## Files

| File | What it is |
|---|---|
| `physics_engine.py.bak` | The oldest surviving engine, the 2026-09-13 backup taken just before the switch to `POSITION_CONTROL`. It has the hand-written torque PD with slew limiter, the light-parent inertia multiplier and 0.95 collision spheres. Long comments are shortened; the code is unchanged. |
| `physics_engine_revised.py` | The engine as of the last experiment in this log, with every change below. Long comments are shortened; the code is identical to the engine used for the runs. It passes all 13 test files in `python_sim`. Since 2026-11-08 it is the engine the full pipeline uses (`python/experiments/main.py` imports it; see entry 30). |

All experiment switches are environment variables that default to "off", so `physics_engine_revised.py` behaves like the established engine unless they are set.

The latest experiment configuration was:

```
ROLL_MODE=crr ROLL_CRR=0.25 SENSOR_HALF_ANGLE_DEG=90 SENSOR_MODE=tonic SENSOR_TAU=0.05
SETTLE_PERTURB=1 SETTLE_REJECT_PENETRATION=1 BODY_MASS_SCALE=0.1667
JOINT_SPEED_BACKSTOP=100 NEURON_SUBSTEPS=auto MUSCLE_EXCITATION=graded SERVO_GAIN_IN_TIME=1
HILL_IMPLICIT=1 SEGMENT_SIZE_RATIO=2 NEURON_NOISE_TAU=0.05
```

Some switches live outside the engine:
- `WIRE_WEIGHT_SCALE=2.5465` and `FITNESS_MODE` in `main.py`;
- `TROPHIC_WIRING=1` in `multi_evodevo/develop.py`;
- `BUILD_ER=0` and `REPRO_ER=0.0005` in the evolution driver;
- muscled free joints and 45° limb-bud inhibition in `multi_evodevo/subpart.py`;
- the perpendicular hinge axis in `blueprint.py`.

Since 2026-11-08 all of these are in the repo, and all of the switch values above are the pipeline defaults: they are set in `EXPERIMENT_SWITCHES` at the top of `multi_evodevo/runit.py` and saved in each experiment's `config.json` (entry 30).

**Shared evolution settings:** 60 robots, g = −10, dt = 1/60 s, 1000 scored steps after settle, and usually 3 seeds × 100 generations. **Characterisation:**
- Winners are the top 10 unique robots per seed from the last 10 generations.
- Each winner is re-run with parts removed one at a time (noise, sensors, recurrent wires, motors).
- A launch scan and an energy audit check every run.

The project's priorities are, in order: no physics bugs, emergent behaviour like the legacy simulation, and choices justified by biology, physics or mathematics.

## Experiments

**1. Joint-explosion investigation (Sep 12–13).**
- **Problem:** robots built as one PyBullet reduced-coordinate multibody "exploded", unlike the legacy maximal-coordinate Bullet hinges. The PyBullet tree has no joint compliance, so any correction goes straight into a joint's angle.
- **Seven mechanisms were found and fixed in turn:**
  1. A child could swing back through its own parent. Fix: a geometric range-of-motion clamp, θ_max.
  2. A short chain has no joints to share a correction among.
  3. The torque PD was effectively bang-bang. Fix: lower gain plus a torque slew limiter.
  4. There was no cap on solver correction speed. Fix: split impulse.
  5. The torque cap was sized from the larger body while the smaller one moved. Fix: size it from the child, plus a 6 rad/s joint-speed cap.
  6. A light parent under a heavy child was flung around. Fix: an inertia-ratio multiplier; a first version based on absolute inertia shut down all small robots and was replaced by a ratio.
  7. The clamp collapsed ranges lying wholly on one side of θ_max to a point. Fix: shift the interval instead of clamping each end.
- An inverted evolved range (lower > upper), which silently discarded the network's output, was repaired by sorting.
- **Outcome:** explosions stopped, but evolution moved on to floating and then toppling, each the next-cheapest exploit. `physics_engine.py.bak` is the engine at this point.

**2. Architecture review (Sep 13–14).**
- **Why:** the explicit torque PD caused mechanisms 3, 5 and 6. Actuation was switched to PyBullet's implicit `POSITION_CONTROL`, solved together with contacts and limits. That removed the slew limiter and inertia multiplier, about 200 lines.
- **Two PyBullet pitfalls found while verifying:**
  - joint limits have no holding force unless `jointLimitForce` is set (now 20× the muscle cap);
  - `maxJointVelocity` silently disables the limit when set in the same `changeDynamics` call.
- **Muscle strength:** the size³ muscle law had been calibrated against an unrelated legacy constant. Muscles could hold no limb against gravity at any size, because the gravity load grows as size⁴. `MUSCLE_STRENGTH_SCALE = 8` lets joints hold a same-size limb up to about size 2.3, keeping the square-cube falloff for larger bodies.
- **Sleeping:** PyBullet's body sleeping was disabled, matching legacy.
- **Outcome:** joints moved but froze after about 1 s, because the feedforward network has no memory. The legacy-vs-PyBullet comparison doc records the remaining deliberate differences: the θ_max clamp, size-scaled torque and the stiffer multibody.

**3. CTRNN controller (Sep 22–30).**
- **Change:** the stateless feedforward network (identical in legacy) was replaced by a continuous-time recurrent network, τ·dy/dt = −y + Σ W·σ(y) + input, with τ = 0.1 s and bias 0.
  - The existing dense neuron→neuron matrix already allowed loops, so no genome change was needed.
  - The state starts at a ±1e-3 seed, because exactly 0 is a fixed point.
- **Validation:** a hand-built oscillator drove a real robot body where the old network froze.
- **Outcome:** a user run of 490 generations reached fitness 49. Later analysis showed that run was refining falls, not gaits.

**4. Toppling, spawn height and settle (Sep 30 – Oct 2).**
- **Discovery:** fitness was base distance at the final step only. Development's `frame_raiser` lifts the whole robot when any child points downward, so robots spawned metres in the air and scored by falling, then stopped moving so the final reading could only stay good.
- **Change:** a passive pre-episode `settle()` that runs physics to rest and re-anchors the fitness origin there.
- **Outcome:** that removed free fall, but a new "snap" exploit appeared.
  - A genome-rigid joint (lower == upper) with a motor was driven from 0 to its lock angle on the first scored step, tipping top-heavy towers.
  - Legacy produced the same genomes, but its flat 0.4 impulse motor is about a million times weaker at these body sizes, so the snap never paid there.

**5. Legacy locomotion root cause (Oct 2).**
- **Method:** a headless legacy rebuild (Bullet 2.82) and a 2×2 factorial run (legacy or current development code × legacy or PyBullet engine).
- **Legacy's touch sensors never fired.** A null-pointer ID array meant every contact read body 0, so the network output was constantly 0 and motors were inert.
- **Legacy movement was energy injected by the solver:**
  - rigid joints locked at ±π fighting parent–child contact;
  - interpenetrating spheres at spawn.
  - Mechanical energy reached 8–770× the spawn potential energy with motors off.
- **The PyBullet port had removed every one of those sources, correctly.**
- **A later development change cut limb count:** the 5° mount de-duplication.
- **A 1 Hz pacemaker input, as a test,** turned winners into free-joint crawlers.
- **Conclusion:** legacy behaviour is not a valid target. The controller needed a source of rhythm.

**6. Touch-sensing fix (Oct 4).**
- **Bugs fixed:**
  - child sensors used the joint-pivot frame instead of the sphere centre;
  - only the last contact per link counted;
  - the receptive field was a fixed ±0.1 box.
- **New sensor model:**
  - a 30° angular field (about 7% of the surface at every size);
  - a 5 mm contact margin;
  - full-size collision spheres, with a 12% joint gap so θ_max stays usable;
  - phasic on/off pulses of 50 ms.
- **Outcome:** sensing was correct but changed nothing. It is a bootstrapping problem: sensors only fire when the robot moves, and the controller had no rhythm of its own.

**7. Rigid joints fused, posture-holding settle (Oct 4).**
- **Changes:**
  - Genome-rigid joints are now built as `JOINT_FIXED` at their clamped lock angle (falling back to 0 if that pose overlaps another body), so there is no motor and no snap.
  - Settle drives free motorised joints to the controller's opening command, so the robot "takes its stance" before scoring starts.
- **Outcome:** the snap exploit vanished. Former winners scored 0, and the rigid-joint fraction fell from 97% to 41%. Fitness collapsed to about 1, with only a slow passive roll left.

**8. Neural noise (Oct 4).**
- **Change:** intrinsic Ornstein–Uhlenbeck noise per neuron (stationary SD 0.1), with initial states drawn from the same distribution and a per-agent seed recorded so every evaluation can be reproduced.
- **Outcome:** best fitness rose from 1.3 to 21.4. Winners were 2-body, 1-free-joint robots doing "tremor locomotion" (filtered noise turned into travel). It is motor-paid and reproducible, but not a rhythm generator. Noise off gives 0, and sensors never fired.

**9. Why two bodies (Oct 4).**
- **Cause:** development keeps a median of one joint mount per body. New mounts barely change direction, so 3,047 of 4,421 were discarded by the 5° separation check, and the survivors point back at the parent. The overlap check then rejected 41% of multi-body plans.
- **Change:** a prototype with no spacing check and pruning of only the overlapping limb raised robots with ≥ 3 bodies from 5% to 56%. Overlap pruning (`LIMB_OVERLAP_POLICY="remove"`) and removal of the spacing check were kept.

**10. Neuron bias and τ in the genome (Oct 10, reverted).**
- **Codon study:** scaling mount-location genes can't spread mounts. Repurposing duplicate regulator codons costs the least for per-neuron bias and τ.
- **Change:** double-assigned codons for bias and τ were implemented and run.
- **Outcome:** every nonzero bias range lowered fitness, because it biased neurons with no input and damped the noise-driven tremor, the only motion source. It was reverted to a global bias of 0 (a defensible "centre-crossing" neuron) and τ = 0.1 s; the engine's per-neuron hooks remain.

**11. Movement assessment (Oct 10).**
- **Winners:** all 2 bodies and 1 motor; the network only relays noise (sensors and recurrence contribute nothing).
- **Torque:** joints sat at their torque cap 41% of the time.
- **Sine:** a fixed sine beat the evolved controller about 2×, best at about 4 Hz, which is vibration.
- **Development:** 89% of random robots have no motorised free joint.
- **Assessment:** morphology and development are the first bottleneck and control the second. Proposed: muscled joints, lateral-inhibition mounts, proprioception, activation dynamics.

**12. Vibration: exploit or physics? (Oct 12).**
- **Tests:** timestep, solver iterations, contact stiffness, limit force, airtime and energy.
- **Finding:** vibration is legitimate friction mechanics, not a solver exploit. With one reciprocal joint, slow motion is nearly reversible.
- **What favoured it:**
  - the torque cap was sized from the child, which in winners was the heavy anchor (3.4× too strong);
  - fitness ignores energy;
  - there were no force-rate dynamics.

**13. Hill force–velocity and smaller-segment cap (Oct 13).**
- **Changes:**
  - the torque cap now uses min(parent, child) size;
  - muscle force is scaled each step by a Hill curve: concentric force falls to 0 at 6 rad/s, eccentric force plateaus at 1.5×.
- **Outcome:**
  - Hill flattened the vibration peak, but evolution shrank bodies to the size floor (cap ∝ s³ against inertia ∝ s⁵).
  - The settle "perch" exploit (an unstable balance treated as rest) took over a seed.

**14. Muscle activation dynamics (Oct 18).**
- **Change:** an antagonistic muscle pair per joint, whose activation follows binary excitation with τ_act = 30 ms·√size and τ_deact = 60 ms·√size. Force has to wait for one muscle to relax and the other to activate after a reversal.
- **Outcome:** vibration-dependent winners went from 39/60 to 0/100, and motor-driven winners moved slowly through a large range. No gaits yet: the best robots were small spheres rolling a huge one, and perching grew.

**15. Muscled limbs and limb-bud inhibition (Oct 19, development).**
- **Changes:**
  - every free joint is motorised, with a genome strength gene from 0.1 to 1;
  - a new joint mount within 45° of an existing one moves to the nearest free direction.
- **Outcome:** robots with ≥ 2 working joints rose 90× (to 18% of random robots), but selection didn't use them. Winners were a huge sphere plus a small muscled one that tipped and rolled.
- **Half parent–child contact radius (addendum, tested):** widened swing to 120–180° but reduced fitness for existing winners; not adopted.

**16. Motor-limit diagnosis and perpendicular hinge axes (Oct 19).**
- **Diagnosis:**
  - in multi-joint robots, 69% of joints received a constant command, so the signal comes first;
  - with a good signal (a sine), force is the next limit;
  - hinge axes often ran nearly along the limb (twisting).
- **Change:** the hinge axis is now projected exactly perpendicular to the limb.
- **Outcome at 100 generations:** 26/30 winners became motor-driven (from 11/30) and perching nearly vanished.
- **Outcome at 500 generations:** fitness tracked about π × the largest radius. Evolution's main invention was a bigger sphere rolled half a turn, and motor use faded.

**17. Size-scaled rolling resistance (Oct 21).**
- **Discovery:** Bullet's rolling friction is a length, so the dimensionless coefficient was 0.25/R. Large spheres were nearly frictionless wheels, the opposite of soft bodies.
- **Change:** `ROLL_MODE=crr` sets rolling resistance to 0.25 × R × N (`hertz` mode scales as R^4/3).
- **Outcome:**
  - rolling and passive winners vanished (held-still fitness 0, base rotation 0.03 turns);
  - for the first time selection rewarded rhythmic limb swinging (about 0.5 Hz, 5 cycles);
  - bodies shrank to about 0.6.
- **Remaining limit:** the controller (sensors silent, network relaying noise).

**18. Sensor field and load sensing (Oct 22).**
- **Changes:** a 90° tonic field turned sensing on (sensors fired in 18/30 winners, against 0/30), with no new exploit.
- **Graded load sensing:**
  - unfiltered, it was exploited as a 30 Hz contact chatter;
  - with a 50 ms afferent filter it was clean but gave no gain.
- **Kept:** 90° tonic sensors with a short filter.

**19. Slow neurons and latches (Nov 1).**
- **Changes:** mixed τ (0.1 / 0.3 / 1 s) and doubled self-gain (latch arm).
- **Outcome:** neither mattered, because 50–70% of joint-driving neurons had no input: development wires networks too sparsely. Mixed τ's extra fitness came from controller-triggered tower falls.
- **Settle fix kept:**
  - two 3° tilts and re-settle judged by drift (`SETTLE_PERTURB`);
  - rejection of settled poses with self-penetration over 5% (`SETTLE_REJECT_PENETRATION`).
- **New bug found:** penetration that grows during the trial injects energy.

**20. Body shape (Nov 1, physics only).**
- **Question:** with all other rules unchanged, do cylinders behave differently from spheres?
- **Outcome:**
  - equal-mass cylinders moved no better than spheres;
  - slender cylinders moved 3.4× further, and so did spheres given the same 1/6 mass;
  - muscle strength relative to weight matters, not shape.

**21. Light bodies (Nov 2).**
- **Change:** `BODY_MASS_SCALE = 1/6` (slender-limb mass at the same density), with muscles unchanged.
- **Outcome:** towers disappeared, distance doubled, and every winner stroked its limb at least 5 times at about 0.3 Hz. The rhythm was still noise.
- **Launch audit:** one launch, traced to the 6 rad/s `maxJointVelocity` backstop. Bullet overwrites the joint rate, which instantly moves the heavy subtree with no force behind it (983 J from nothing).

**22. CTRNN capability audit (Nov 2, no code change).**
- **Wiring:** about 6 wires per robot; 58% of neurons have no input; 83% of joint wires land on joints that can't move.
- **Weights:** the atan weight map caps a single wire's loop gain at 0.79, so 94% of networks provably can neither oscillate nor remember. 0 of 18,947 random genomes could oscillate.
- **Build error:** at 0.5%, the evaluated wiring matched the genome only 5% of the time, so networks weren't heritable.

**23. Network fixes (Nov 2).**
- **Changes:**
  - build error 0;
  - target-dependent ("trophic") wiring: no wires to immovable joints, and neurons without targets die;
  - per-wire weights widened to ±4.
- **Outcome:**
  - evolved controllers beat the ideal sine in 67% of winners (from 3%);
  - recurrence mattered in 17/30 and sensors in 8/30;
  - the first touch-reflex rhythm evolved.
- **Remaining limit:** heritability, set by the 0.5% reproduction error.

**24. Mutation rate 0.05% (Nov 2).**
- **Outcome:** elite offspring kept about 90% of fitness and population fitness doubled. The first memory-based touch latch oscillator (about 3.5 Hz) evolved.
- **Low mutation also made exploits heritable:**
  - the joint-speed backstop launch exploit captured a whole seed;
  - a −12 self-loop gave a neuron an effective τ below one step, so another seed profited from Euler overshoot.

**25. Backstop and neural sub-steps (Nov 4).**
- **Changes:**
  - `JOINT_SPEED_BACKSTOP=100` (Bullet's default; muscles are already limited by Hill and the motor);
  - `NEURON_SUBSTEPS=auto`: integrate the CTRNN in the fewest sub-steps that keep each step well inside Euler's stable range.
- **Outcome:** 0 launches, controllers insensitive to neural step, and heritability 85–91% in every seed.
- **New problems:** what evolved was a noise swinger, toppling towers and a 30 Hz period-2 touch buzz (a contact loop at the physics Nyquist rate).
- **Step dependence:** fitness depended on the physics step.

**26. Timestep convergence (Nov 5).**
- **Finding:** body, contact and motor physics converge at 1/60 s (a sine drive changes by less than 10% down to 1/240 s), but evolved controllers didn't.
- **Cause:** binary muscle excitation from the sign of a per-step quantity chatters with noise, so co-contraction depends on dt.
- **Recommendation:** graded excitation defined in time, then a step of 1/120 s, or keep 1/60 s with a touch filter of at least 50 ms. Choosing the step that gives the highest fitness would be selecting for an artefact.

**27. Graded excitation and 50 ms touch filter at 1/60 s (Nov 8).**
- **Changes:**
  - `MUSCLE_EXCITATION=graded`: excitation proportional to the servo drive, saturating at the 6 rad/s muscle speed;
  - `SENSOR_TAU=0.05`.
  - Built as diagnostics: `SERVO_GAIN_IN_TIME`, `NEURON_NOISE_TAU`, `HILL_FV`, `FITNESS_MODE=sustained`.
- **Outcome:**
  - no towers and no buzz;
  - every winner beat the sine, with heritability 92–97%;
  - the first intrinsic pattern generator evolved (eigenvalues 2.44 ± 2.44i; it oscillates at 1.5 Hz with no noise or sensors).
- **Remaining step dependence (2 seeds)** had three causes:
  - the Hill rule used the previous step's speed (explicitly unstable for light limbs);
  - adjacent mass ratios up to 8000:1 that the solver can't resolve at 1/60 s;
  - roughness of white noise.
- **Hill off as a fix:** removing Hill instead gave explosive 30 m/s motions.

**28. Implicit Hill, segment size bound, synaptic noise (Nov 8).**
- **Changes:**
  - `SEGMENT_SIZE_RATIO=2`: adjacent masses within 8:1, as a developmental bound;
  - `HILL_IMPLICIT=1`: the force ceiling solved by backward Euler, F = T·g(w + dt(F − L)/I). It uses each joint's effective inertia from a mass matrix assembled from body Jacobians (PyBullet's own rejects some robots) and an estimated load, with special cases at joint limits.
  - `NEURON_NOISE_TAU=0.05`.
- **Link-order bug fixed:** PyBullet stores links depth-first but they were built breadth-first, so on branching robots controller outputs, limits and sensors went to the wrong joints. This affected 4% of initial robots and no past winners.
- **Outcome:**
  - 28/30 winners keep at least 80% of fitness at 1/120 and 1/240 s (before: 5/15);
  - no chatter or launches;
  - adjacent mass ratios at most 8.
- **New issue:** controllers only matched or trailed a sine (1.02–1.36×). Two seeds were noise-driven and no network oscillated on its own; part of the earlier margin over the sine had come from the explicit-Hill artefact.

**29. Noise-free evolution and component contributions (Nov 8).**
- **Change:** `NEURON_NOISE_SD` became settable from the environment.
- **Noise off:** every seed evolved deterministic touch-reflex controllers in which sensors, neurons and recurrence are all essential. One coordinated two muscles and beat the sine. But fitness was 2–4× lower, and two of three gaits were knife-edge: they failed with tiny noise, a different step, or a single mutation.
- **Ablations on the noisy run:** only seed 2 used network, sensors and motors together (its touch acts as a pacemaker); seeds 1 and 3 amplify noise, and one seed had an idle muscle.
- **Conclusion:** noise both stands in for a rhythm generator and enforces robustness.
- **Suggested next steps:**
  - low noise (SD 0.01–0.03);
  - scoring each robot on 2–3 noise draws.

**30. Pipeline integration and multi-run experiments (Nov 8, no new experiment).**
- **Engine connected:** `python/experiments/main.py` now imports `physics_engine_revised.py`, and `multi_evodevo/simulate.py` points at `python/experiments/runit.py` (the old path no longer existed, so the pipeline could not run). `main.py` also records a settle rejected by `SETTLE_REJECT_PENETRATION` as fitness 0 instead of crashing.
- **Outside-engine changes ported into the repo** (each added block is marked `# NEW (2026-11-08 integration ...)`):
  - muscled free joints and the strength gene (`subpart.py`, `blueprint.py`, `export.py`; `main.py` reads the 13th joint column);
  - 45° limb-bud inhibition (`subpart.py`);
  - perpendicular hinge axis (`blueprint.py`);
  - trophic wiring (`develop.py`, `TROPHIC_WIRING`);
  - `WIRE_WEIGHT_SCALE` and `FITNESS_MODE` (`main.py`; `FITNESS_MODE` stays `total`).
- **Defaults:** the experiment-29 switch values are set once, in `EXPERIMENT_SWITCHES` at the top of `multi_evodevo/runit.py`, as environment-variable defaults (a value set in the shell wins). The engine's own defaults are unchanged ("off"), so the engine tests still describe the old behaviour. Driver error rates are now reproduction 0.0005 and build 0.
- **Multi-run experiments (`runit.run_experiment`):**
  - One condition is run `NUM_RUNS` times with evolution, plus one final random-fitness run.
  - **Loop order (changed 2026-11-09):** `run_experiments` loops over runs on the outside and gravity on the inside (run 1 at every gravity, then run 2, …), then the random-fitness run at each gravity. Run k starts from the same population at every gravity, and each run has its own population. Each gravity keeps its own folder. Finished (run, gravity) pairs are skipped on restart, and a database left by an interrupted run is renamed `*.incomplete-<time>` and redone, so an experiment can be stopped and resumed. The new order reproduces the old-order databases exactly.
  - Everything comes from one master seed. Each run's seeds come from `SeedSequence(master_seed, spawn_key=(k,))`: k = 1…runs for the evolved runs, and 0 for the random run, so the random run doesn't depend on the number of runs. Each run has its own initial genomes, all generated at the start and saved in `initial_genomes.db`. The same master seed at another gravity gives the same genomes per run (a paired design).
  - **Random-fitness run:** robots are developed but not simulated. Robots that fail to develop get 0; every other robot gets a fitness drawn uniformly from [0, 1), a new draw per robot per generation. It is a viability-only drift control.
  - **Output:** `data/experiments/<condition>_seed<master>/` holds `config.json` (every setting, effective switch and per-run seed), `initial_genomes.db`, and one folder per run (`run_01/`, …, `run_NN_random/`) with its database, PRNG state and CSVs. By default only the final generation is exported. CSVs carry experiment, run, run_type, gravity, master_seed and generation columns. `python runit.py export-all <experiment folder>` exports every generation later.
- **Checks:**
  - a 2 + 1-run test (20 robots, 2 generations) ran end to end;
  - a rerun with the same master seed reproduced every database exactly;
  - the switches reach the physics subprocess (one robot: 0.31 with engine defaults, 0.96 with the experiment-29 switches);
  - `export-all` works.
- **Side effect:** the ported development rules change which robot a genome builds, so databases from before this change don't replay identically.

**31. Relocating overlapping limbs and a 60° sensor field (Nov 11).**
- **Change:** a new overlap policy, `LIMB_OVERLAP_POLICY=relocate`. Default `remove` is unchanged; `remove` builds are byte-identical to before (943/943 checked).
  - A limb whose requested mount overlaps a placed body moves to the nearest direction on its parent that is ≥ 45° from the parent's other mounts and its own attachment point (the limb-bud rule).
  - The new spot must keep the joint gap (12% of the smaller radius) from every body *at rest*.
  - The whole limb rotates rigidly: sub-limbs, hinge axes and sensor directions. It is pruned only if no direction is free.
  - Tested together with `SENSOR_HALF_ANGLE_DEG=60`.
- **Geometry:**
  - no build becomes invalid;
  - robots that had nothing pruned are unchanged (338/338);
  - mounts stay ≥ 45° apart, and hinges stay perpendicular;
  - limbs move a median of 22° (90th percentile 44°);
  - evolved robots go from 3.8 → 5.5 bodies and 2.9 → 4.4 sensors, and robots with ≥ 2 muscles from 25% → 52%.
- **Physics audit** (140 robots that relocation changes):
  - limb–limb contact rises from 5% to 41% of steps under a 1 Hz sine;
  - joint-limit overshoot reaches 1.42 rad (from 0.10);
  - settle rejections rise from 0.7% to 7.1%;
  - 2 robots gain energy from nowhere (up to 1.2 m·g·r);
  - sine-driven distance falls to a median 0.34× for evolved robots.
- **Evolution test:** g = −10, runs 1–3 (same starting populations as the full experiment), 100 generations, 60 robots, error rates 0.0005/0.0005. Arms: relocate + 60°, and remove + 60° (to isolate the field); the baseline is the full experiment's remove + 90° runs.
  - **Population mean at generation 99:**
    - baseline 13.7 / 15.4 / 13.0;
    - relocate + 60°: 12.5 / 7.2 / 6.2;
    - 60° only: 7.9 / 7.8 / 12.4.
    - The 10 baseline runs span 6.9–15.8.
  - **Best robot:** baseline 26.3 / 21.5 / 21.2; relocate + 60°: 22.1 / 20.7 / 13.2; 60° only: 12.6 / 14.9 / 19.3.
  - **Bodies / sensors / muscles at generation 99:** relocate + 60° 4.6 / 3.6 / 1.8 (67% with ≥ 2 muscles); 60° only 3.4 / 2.3 / 1.4; baseline 2.4 / 2.3 / 1.0.
  - **Extra parts are not used.** All 9 top relocate + 60° robots depend on one muscle, 0 of 9 use their sensors, and all 9 are noise-driven. Touch is on 3–14% of the time at 60°, against 43% at 90°.
  - **Heritability drops under relocation:** elite offspring keep a median of 0.52 (60° only 0.83, baseline 0.80). A change to one limb can move its neighbours.
  - **A passive exploit evolved.** Run 2's best robot (20.7) scores 0.999 of its fitness with all muscles held. Its limbs are in contact 100% of the time, and it gains 1.46 m·g·r from nowhere. 1 + 3 weaker robots out of 180 show it; there are none in the baseline or 60°-only arms.
- **Interpretation:**
  - Relocation achieves the structural goal, but at rest-only clearance it creates limb–limb contact energy injection (a priority-1 physics problem).
  - The fitness drop tracks the 60° field at least as much as relocation, but with 3 runs per arm this is suggestive only.
  - More parts didn't produce functional complexity within 100 generations; the task, not the part count, is the binding constraint.
  - **Not adopted:** the defaults stay `remove` and 90°. If relocation is pursued, use clearance across the swing (and re-audit energy).
- **Files:** `Claude outputs/relocate_exp/`.

**32. Limb relocation with clearance across the whole swing (Nov 11).**
- **Change:** `RELOCATE_CLEARANCE=swept`, now the default whenever `LIMB_OVERLAP_POLICY=relocate`; the default policy is still `remove`.
  - Every placed limb's sphere is sampled at 7 angles over its clamped hinge range, plus its rest angle.
  - A relocated limb, and every limb in a relocated subtree, must keep the joint-gap clearance from every other body's samples (ancestors at rest) across its own whole range. Up to 400 candidate directions are tried, nearest first.
  - Limbs never moved are checked only against moved ones, so robots without relocation are unchanged. `remove` and the first `relocate` version are byte-identical to before (943/943), and robots with nothing pruned are unchanged (338/338).
- **Geometry:**
  - parts are recovered almost as fully as at rest: evolved robots 3.8 → 5.5 bodies, 2.9 → 4.4 sensors, 1.4 → 2.0 muscles;
  - only 0.01 limbs per robot are still pruned;
  - limbs move further (median 33°, 90th percentile 67°);
  - the 45° rule and perpendicular hinges hold.
- **Physics audit** (same 140 robots):

  | | Remove | Relocate (at rest) | Relocate (whole swing) |
  |---|---|---|---|
  | Energy from nowhere, worst case | 0.011 | 1.2 | 0.010 |
  | Robots with overshoot > 0.2 rad | 0 | 7 | 1 (sine only) |
  | Steps with limb–limb contact | 5% | 41% | 13% |
  | Settle rejections | 0.7% | 7.1% | 2.1% |

- **Evolution test** (same design as entry 31, 60° field):
  - **Population mean at generation 99:** 9.8 / 8.9 / 6.2, against baseline 13.7 / 15.4 / 13.0. It beats 2, 2 and 0 of the 10 baseline runs.
  - **Best robot:** 15.2 / 24.4 / 19.5, against 26.3 / 21.5 / 21.2. Run 2 beats its baseline.
  - **Heritability:** elite offspring keep 0.60 (baseline 0.80, at-rest version 0.52).
  - **Bodies / sensors / muscles:** 4.1 / 3.9 / 1.7; 62% of robots have ≥ 2 muscles.
  - **No passive exploit:** held fitness ≤ 0.17 across 177 robots, no energy excess, and no limb–limb contact in the top robots.
  - **Top-3 robots per run (9):**
    - 6 use touch, against 3 in the baseline and 0 at rest;
    - only 3 are noise-driven (baseline 6, at rest 9);
    - run 2's robots stroke two muscles, and one depends on both, the first multi-muscle dependence in these arms;
    - 3 of 9 beat the best sine.
- **Interpretation:**
  - Swing clearance fixes the physics problem and keeps the structural gains.
  - Controllers look more integrated (more touch-driven, less noise-driven).
  - Population fitness and heritability remain below the baseline. Part of the fitness gap is likely the 60° field (the 60°-only arm is similarly low).
  - n = 3 per arm, so this is suggestive.
  - **Next:** a relocate-swept + 90° arm, and more runs, before adopting it in the main experiment.
- **Files:** `Claude outputs/relocate_exp/swept/`.

**33. Relocation with swing clearance at the 90° field, 8 paired runs (Nov 11–12).**
- **Design:**
  - `LIMB_OVERLAP_POLICY=relocate`, `RELOCATE_CLEARANCE=swept`, `SENSOR_HALF_ANGLE_DEG=90`;
  - runs 1–8 at g = −10, 100 generations, 60 robots, error rates 0.0005/0.0005;
  - each run paired with the full experiment's baseline run of the same number (same starting population and seeds). The only difference is the overlap rule.
- **Fitness, generation 99 (Wilcoxon signed-rank over the 8 pairs):**
  - **Population mean:** lower in 8/8 pairs; median ratio 0.66 (baseline median 13.4, relocate 7.5), p = 0.008. At generation 50 it is lower in 7/8 (p = 0.016).
  - **Best robot:** not significantly different (median 0.85×, relocate higher in 3/8, p = 0.11). Best-ever: 0.86×, p = 0.55.
- **Heritability:** elite offspring keep 0.43 against 0.85, lower in 8/8 pairs (p = 0.008). 44% of elite offspring collapse below 25%, against 25%.
  - **Mechanism:** under identical point mutations at the reproduction rate (512 mutants of top genomes), relocation changes the body plan in 33% of mutants against 20%, and moves, adds or loses 1.21 bodies per mutant against 0.56. A change to one limb shifts where others land.
- **Phenotype** (population means):
  - bodies 5.95 against 3.81 (7/8 pairs higher, p = 0.02);
  - sensors 4.35 against 2.80 (p = 0.016);
  - muscles 1.64 against 1.45 (p = 0.31);
  - robots with ≥ 2 muscles 56% against 26%;
  - 1.66 limbs relocated per robot, 0.01 pruned.
- **Use of parts** (top 3 robots per run, 24 per arm, relocate against baseline):
  - top robots depend on one muscle in both arms (0 multi-muscle dependences);
  - touch used in 5 against 6;
  - noise-driven 17 against 18;
  - beat the best sine 6 against 10;
  - touch is on 4% of the time against 17%.
  - The touch-driven and two-muscle robots seen in the 60° test (entry 32) did not replicate.
- **Physics:**
  - no passive exploit (0 of 240 top robots move ≥ 2 with muscles held; maximum 1.35);
  - worst energy excess 0.001;
  - limb–limb contact 4% of steps in top robots;
  - overshoot ≤ 0.07 rad;
  - 239 of 240 replays match the recorded fitness.
- **Conclusion:**
  - Swing-clearance relocation is physically sound and raises body and sensor counts substantially.
  - The extra parts aren't used, and the developmental rule is more epistatic, which halves heritability and lowers population fitness.
  - **Not adopted:** the main experiment stays on `remove`.
  - For the research question, structural counts are not a proxy for functional complexity: they can be raised about 1.6× with no change in how robots move.
- **Files:** `Claude outputs/relocate_exp/swept90/`.

**34. Wire overproduction with competition at the target, 8 paired runs (Dec 13).**
- **Question:** development deals only about 7 wires per robot by rotation, so 40–60% of neurons have no input and loops are rare (Dec 9–12 analysis of the gravity experiment). Does overproducing wires and letting targets compete for them change fitness and movement?
- **Change:** `WIRE_OVERPRODUCTION=k` in `multi_evodevo/develop.py` (environment switch, default 1 = unchanged rule; acts only with `TROPHIC_WIRING=1`; recorded in `config.json` under `development_constants`). Each block is marked `# NEW (2026-12-13 ...)`.
  - **Overproduce:** every wire gene is dealt k times in a row (copies keep its weight and joint bit), and every part's input and output slot count is multiplied by k while dealing. The existing trophic loop (no wires to joints that can't move; neurons without a target die and wires are re-dealt) runs on this overproduced deal.
  - **Compete:** each joint or neuron then keeps only its real `input_num` incoming wires, the ones with the largest |weight| (ties: earlier wire first). Neurons left without a target die, without re-dealing. Copies landing on the same source/target pair add up, as duplicate wires already did.
  - Biological reading: synapses are overproduced, and a target's limited trophic support decides which inputs survive.
- **Checks:** with k = 1 all 2,220 final-generation robots of the gravity experiment build identically to the old code. With k = 3, 2,219 of 2,220 match the prototype measured on Dec 12. The one difference is a robot whose only wires go to a joint that can't move, so it has no effect on movement.
- **Design:**
  - `WIRE_OVERPRODUCTION=3`, runs 1–8 at g = −10, 50 generations ("shortened"), 60 robots, error rates 0.0005/0.0005, all other switches identical to `pop60r0005b0005g-10_seed42_v2`.
  - Each run is paired with run k of that experiment, generations 0–49: same starting population and per-generation seeds, so the wiring rule is the only difference.
  - The new arm ran in the Linux cloud workspace and the baseline on the Mac; all 24 baseline top robots replay their recorded fitness exactly on Linux.
  - Statistics are Wilcoxon signed-rank over the 8 pairs.
- **Fitness:**

  | | Baseline (median of 8) | Overproduce (median of 8) | Overproduce higher | p |
  |---|---|---|---|---|
  | Best robot, gen 49 | 17.2 | 16.8 | 4/8 | 0.95 |
  | Best ever, gens 0–49 | 18.4 | 18.0 | 4/8 | 0.84 |
  | Population mean, gen 49 | 10.3 | 9.3 | 4/8 | 0.95 |
  | Population mean, gens 40–49 | 10.1 | 9.2 | 3/8 | 0.74 |
  | Population mean, gen 20 | 2.4 | 6.7 | 7/8 | 0.023 |
  | Best robot, gen 20 | 9.3 | 14.2 | 6/8 | 0.055 |

  - **Faster start, same end point.** Populations adapt faster early on (mean at generation 10: 3.1 against 1.3, 6/8, p = 0.08), and the baseline catches up by generation 40 (9.0 against 9.0).
  - **Runs diverge in both directions.** Best robot at generation 49, overproduce against baseline: run 1 24.2/22.4, run 2 15.1/10.8, run 3 15.6/20.9, run 4 0.2/9.7, run 5 18.0/15.5, run 6 30.6/15.6, run 7 18.6/18.8, run 8 12.9/22.0.
  - Run 4 never evolved a moving joint in 50 generations (its baseline pair found one around generation 32–40).
- **Heritability:** unchanged. Elite offspring keep a median of 0.76 against 0.78 (3/8 higher, p = 0.95); 35% against 30% collapse below 25% (p = 0.64).
- **Network structure** (population means over all 8 runs, generation 49, overproduce against baseline):
  - wires 11.4 against 7.1; non-zero connections 8.7 against 5.4 (higher in 7/8 runs, p = 0.023);
  - neurons with no input 47% against 59%;
  - neurons with input that reach a muscle 1.36 against 1.11; sensors with a path to a muscle 2.58 against 1.67; robots with any touch-to-muscle path 85% against 81%;
  - moving joints 1.63 against 1.07;
  - robots with a loop of ≥ 2 neurons 20% against 6%;
  - oscillation-capable networks (unstable complex eigenvalue of −I + 0.5·Wᵀ) 7% against 0.2%, almost all in run 6 (45% of its population).
  - The loop and oscillator gains are concentrated in a few runs (loops higher in only 3/8 runs, p = 0.81).
- **Movement** (top 3 unique robots per run at generation 49, 24 per arm, re-simulated):

  | | Baseline | Overproduce |
  |---|---|---|
  | Driven by neural noise (noise off keeps < 50%) | 24 | 18 |
  | Intrinsic rhythm (keeps > 90% with noise and touch both off) | 0 | 3 (run 6) |
  | Depend on touch (touch zeroed keeps < 80%) | 1 | 2 |
  | Beat the best full-range sine | 4 | 7 |
  | Median best sine ÷ evolved | 1.24 | 1.02 |
  | Muscles per robot (mean) | 1.13 | 1.67 |
  | Robots moving ≥ 2 muscles | 3 | 11 |
  | Robots depending on 2 muscles (freezing each in turn) | 1 | 0 |
  | Median share of steps with the joint target pinned at a limit | 30% | 40% |

  - The other 3 robots in the new arm that aren't noise-driven are run 4's motionless robots (fitness 0.2).
  - **A second intrinsic pattern generator in this project** (after entry 27). Run 6's top robots score 29.3–30.6, the highest in either arm. With noise and touch both removed they keep 91–96% of their fitness.
    - A loop of three neurons has eigenvalues 0.45 ± 0.83i, and the isolated network oscillates at 0.87 Hz.
    - The robots match the best sine (0.98–1.01×).
    - Their baseline pair is purely noise-driven at 15.6.
  - **Extra muscles are moved but not coordinated.**
    - In 2 robots (run 3) either of two muscles alone keeps ≥ 87% of fitness, so the second one is redundant.
    - In several robots freezing an extra muscle raises fitness (up to 1.4×).
  - Target flips per trial are unchanged (median 51 against 52): the rhythm still mostly comes from noise crossing the switching point.
- **Physics:**
  - worst energy excess 0.0006 m·g·r against 0.004;
  - no passive exploit (muscles held keeps ≤ 6% in every moving top robot);
  - 24 of 24 replays exact in both arms.
- **Implementation flaw found after the run (not fixed, so the code matches the data).**
  - The trophic rule is written never to change whether a robot is valid, but competition can strip a robot of every wire, and `runit` then scores it 0.
  - This hit 47 of 480 generation-0 robots, against 8 under the old rule.
  - Selection removes these genotypes quickly: in generations 40–49, 1.2% of robots score exactly 0, against 1.6% in the baseline. The flaw can only have handicapped the new arm early, and it was still ahead at generation 20.
  - **Fix before further use:** in `compete_for_targets`, if competition leaves no wires, return the networks from before competition.
- **Conclusion:**
  - Overproduce + compete does what it was meant to structurally: about 60% more connections, fewer input-less neurons, more loops and moving muscles, faster early adaptation, with no cost to heritability or physics.
  - Within 50 generations it doesn't change final fitness. Controllers remain mostly noise-driven (18 of 21 moving top robots), touch is rarely used (2 of 24), and no robot depends on two muscles.
  - It did make an intrinsic oscillator reachable, and that robot outperformed everything else, but that is one run of eight.
  - Wire count is no longer the main limit. The remaining ones are noise (SD 0.1) setting the rhythm at the output's switching point, the saturating output map, sensors that never touch, and rotation-based addressing.
  - **Not adopted yet:** default stays `WIRE_OVERPRODUCTION=1`. Next: apply the fix above, then test longer runs (100–150 generations) to see whether oscillator lineages recur, ideally combined with lower noise (SD 0.01–0.03, entry 29).
- **Files:**
  - `data/experiments/pop60r0005b0005g-10_seed42_wireop3/`: config, initial genomes, run databases, final-generation CSVs and PRNG states.
    - The databases were moved as `.xz` copies, which are left beside them, and checked by SHA-256.
    - The folder was created as `pop60r0005b0005g-10_seed42` and renamed, so the CSVs' experiment column shows the old name.
  - `analysis/` in the same folder: summaries, per-robot results and the scripts used.

**35. Lower, slower noise + range output map + reciprocal wiring, 8 paired runs (Dec 13).**
- **Question:** the open-loop ceiling test (Dec 13, project doc `claude/open-loop-ceiling-test.md`) found that a tuned open-loop rhythm moves the top bodies about 1.5× further than their evolved controllers, which are mostly noise-driven. Do three controller changes together make touch, rather than noise, drive the joints, and how do they change fitness and movement?
- **Changes** (each block marked `# NEW (2026-12-13 ...)`; all defaults reproduce the old behaviour).
  Since 2026-12-14 this entry's output map is `OUTPUT_MAP=range_mid`; `range` now rests at the joint minimum. This experiment's `config.json` still says `range`, so set `range_mid` to reproduce it:
  1. **Noise:** existing `NEURON_NOISE_SD` 0.1 → 0.03 and `NEURON_NOISE_TAU` 0.05 → 0.2 s (lower and slower). Both are stationary-SD-preserving, so τ changes only how slowly the noise varies.
  2. **Output map:** `OUTPUT_MAP` (sim config, `MuscleConfig.output_map`; `pi` = legacy). With `range`, a joint's target is mid + half·tanh(x/2), so the network's output range spans the joint's own clamped range, instead of tanh(x/2)·π clipped to it (which pinned joints at a limit once |x| > about 0.35). Implemented in `engine/world.py` `_run_controller`.
  3. **Reciprocal wiring:** `RECIPROCAL_WIRING` (sim config, new `WiringConfig.reciprocal`; read by `multi_evodevo/develop.py` each time wires are dealt).
     - When a wire forms from neuron A to neuron B (A ≠ B), B owes A a return. B's next wire that the existing rules send to a neuron goes back to A instead, if A still has a free input slot.
     - The return takes the weight of the wire gene being dealt then, and creates no new debt. Debts that can never be paid are dropped.
     - The number of wires doesn't change, and no gene controls the rule.
- **Supporting code changes:**
  - `runit.py` records `OUTPUT_MAP` and `RECIPROCAL_WIRING` in `EXPERIMENT_SWITCHES` at their legacy values (`pi`, `0`).
  - `_config_matches` now treats a switch missing from an older `config.json` as its legacy value. Without this, the 2026-12-08 gravity experiment (and any older one) would no longer resume after entry 34 added `WIRE_OVERPRODUCTION`.
- **Checks:**
  - With all switches at their defaults, all 2,220 final-generation robots of the gravity experiment build identically, and replays are bit-identical to before (12 of 12 tested).
  - A hand-built network confirms the rule: N0→N1, then N1's next neuron-bound wire returns to N0, and a joint-bound wire is not redirected.
  - Old `config.json` files resume; configs that differ in a real setting don't.
- **What the reciprocal rule does to structure** (before evolution):
  - On generation-0 genomes it raises robots with a loop of ≥ 2 neurons from 17% to 27%, but oscillation-capable networks fall from 1.1% to 0%.
  - It turns would-be three-neuron rings (which can oscillate on their own) into back-and-forth pairs, which can't without strong self-excitation.
- **Design:**
  - `NEURON_NOISE_SD=0.03 NEURON_NOISE_TAU=0.2 OUTPUT_MAP=range RECIPROCAL_WIRING=1` (`WIRE_OVERPRODUCTION=1`).
  - Runs 1–8 at g = −10, 50 generations, 60 robots, error rates 0.0005/0.0005, otherwise identical to `pop60r0005b0005g-10_seed42_v2`.
  - Each run is paired with that experiment's run of the same number, generations 0–49 (same starting population and per-generation seeds).
  - All three changes are on together, so their separate effects come only from the ablations below.
- **The self-contact energy bug took over 3 of 8 runs** (this is the bug from entries 19 and 31 and the Dec 9 g = −4 assessment).
  - **Audit:** a robot is flagged if it gains more than 0.01 m·g·r beyond its muscles' work, and more than 20% of that work. This is stricter than the earlier 0.05 threshold, because one form leaks slowly.

    | Run | Flagged robots at gen 49 | Share of population fitness | Best clean robot |
    |---|---|---|---|
    | 2 | 31 / 60 | 95% | 3.9 |
    | 7 | 25 / 60 | 99% | 4.1 |
    | 8 | 25 / 60 | 99% | 2.0 |
    | 1, 3, 4, 5, 6 | 0 | 0% | — |

  - **Run 7:** a generation-0 robot already scored 19.8 through the bug. It is the same genome (seed 743593, 7 bodies) as the g = −7 run-07 generation-0 case of Dec 9; the range map's mid-range resting posture triggers it at g = −10 too.
  - **Run 2, a new form:** a muscle drives a limb toward a target it can't reach because the limb presses on the robot's own body (a small constant overlap, about 0.015). The joint doesn't move (0.001 rad) and the muscle does no work, yet kinetic and potential energy rise steadily (0.023 m·g·r per trial) and the robot drifts 7.6.
  - **Under the stricter audit,** the baseline's and entry 34's top robots are clean (0 of 24 each).
  - **Why it surfaced now:** with the noise gait gone, honest movement is scarce early on, and the leak is the cheapest motion available.
- **Fitness** (Wilcoxon over the 8 pairs; "clean" removes flagged robots, counting them as 0):

  | | Baseline (median) | New (median) | New higher | p |
  |---|---|---|---|---|
  | Best robot, gen 49, as recorded | 17.2 | 6.1 | 1/8 | 0.023 |
  | Best clean robot, gen 49 | 17.2 | 4.0 | 0/8 | 0.008 |
  | Population mean, gen 49, as recorded | 10.3 | 2.5 | 0/8 | 0.008 |
  | Population mean, gen 49, clean | 10.3 | 0.49 | 0/8 | 0.008 |
  | Population mean, gen 40 | 9.0 | 2.0 | 1/8 | 0.023 |

  - **Slow bootstrapping.** Generation-0 best robots are ≤ 0.15 in 7/8 runs (baseline 0.07–7.4); without the noise gait there is almost nothing to select on early. Run 3 sat at 0.1 until about generation 45, and run 4 never evolved a working muscle.
  - **Heritability:** elite offspring keep a median of 0.48 against 0.78 (p = 0.38; excluding run 7, 0.71 against 0.77).
- **Movement** (top 3 robots per run; clean moving robots are the 12 from runs 1, 3, 5 and 6, as run 4's are motionless):
  - **Touch now drives the joints.**
    - 10 of 12 depend on touch (touch zeroed keeps < 80%); 9 of those keep ≤ 1%.
    - Their sensors switch on and off 48–62 times per trial (about 1.4–1.9 Hz): the limb's own contact cycle is the rhythm.
    - In the baseline, 1 of 24 top robots depended on touch.
  - **Mostly deterministic:** 9 of 12 keep ≥ 86% with noise off (baseline: 0 of 24).
  - **Output no longer bang-bang:** joint targets are within 5% of a limit on 10% of steps, against 35% in the baseline.
  - **Controllers close to their bodies' ceiling, but the bodies are poor.**
    - With the open-loop ceiling method (best per-muscle sine drive, 200 trials per robot), clean robots reach a median 1.23× of their evolved score, against 1.5× in the baseline and entry 34.
    - But those best drives reach a median of only 5.6, against 23.6 on the baseline's top bodies.
    - The fitness loss is mostly in the bodies that evolved, not in how they are controlled.
  - **Other features:**
    - every clean robot uses one muscle;
    - a full-range sine matches or beats the evolved controller in 11 of 12;
    - all clean robots pass the energy audit (worst 0.018).
- **Which change the robots depend on** (switching one back on the evolved robots):
  - **Old noise** (0.1 / 0.05) keeps 85–100%. The evolved controllers don't rely on the noise level.
  - **Old output map** keeps 0–65% in 8 of 12 clean robots (runs 1, 3, 5; 7 of them ≤ 43%): most depend on the range map. Run 6's robots keep 93–100%.
  - **Reciprocal wiring off** keeps 97–100% in every robot. The rule is almost inactive in evolved populations: it changes the network of 0–11 of 60 robots in runs 1–3 and 5–7, though 28–60 per run have neuron-to-neuron wires. Only run 4 (no working muscle) and run 8 (bug) have more.
- **Network structure** (population means at gen 49, new against baseline):
  - neurons with input that reach a muscle 0.10 against 1.11;
  - robots with a touch-to-muscle path 74% against 81%;
  - neurons with no input 70% against 59%;
  - loops 23% against 6%; oscillation-capable networks 0% against 0.2%.
  - So touch reaches the muscle mostly through direct sensor-to-joint wires, bypassing neurons. The extra loops are pairs that can't oscillate.
- **Conclusion:**
  - The three changes make controllers touch-driven, deterministic and graded, and close to what an open-loop rhythm can get from their bodies. That was the aim.
  - But within 50 generations fitness is about 4× lower, because populations bootstrap slowly and settle on bodies that can't move far.
  - The range output map is what the evolved controllers depend on. The lower noise is tolerated either way. Reciprocal wiring adds nothing measurable and removes the ring motif behind the only intrinsic oscillator seen so far (entry 34, run 6).
  - With honest movement scarce, the self-contact energy bug wins 3 of 8 runs. It is now the priority-1 problem for any controller experiment.
- **Recommendations:**
  1. **Fix the self-contact bug before further controller experiments.** For example, an in-trial energy check that zeroes fitness when energy gained beyond muscle work exceeds about 0.01 m·g·r, or rejection of persistent self-contact during the trial, not only at the end of settle.
  2. **Drop reciprocal wiring** (leave `RECIPROCAL_WIRING=0`).
  3. **Re-test `OUTPUT_MAP=range` on its own,** keeping noise at 0.1/0.05 or a middle value such as 0.05, so early generations still have movement to select on, and run longer (100–150 generations).
  - Pipeline defaults are unchanged (noise 0.1/0.05, `OUTPUT_MAP=pi`, `RECIPROCAL_WIRING=0`).
- **Files:**
  - `data/experiments/pop60r0005b0005g-10_seed42_noise_map_recip/`: config, initial genomes, run databases (moved as `.xz`, left beside them, checked by SHA-256), final-generation CSVs and PRNG states.
  - `analysis/` in the same folder: summaries, population audit, per-robot results, open-loop ceiling results and scripts.
  - The folder was created as `pop60r0005b0005g-10_seed42` and renamed, so the CSVs' experiment column shows the old name.

**36. Centre-of-mass fitness + muscled free joints + faster, stronger muscles, 4 paired runs (Dec 14).**
- **Question:**
  - The Dec 13 replay found that fitness, scored at the base body, paid robots for turning on the spot. This was most of the score for the new arm's best robot without the bug, and for baseline runs 2, 4, 5 and 6.
  - Joints of the top robots never reached their torque cap. The Hill curve (none of the cap left at 6 rad/s) limited their power.
  - Most random robots had no muscle.
  - Do these four changes together give robots that really travel further?
- **Changes:** each block is marked `# NEW (2026-12-14)`, and every default reproduces the old behaviour.
  1. **`FITNESS_POINT`** (sim config `FitnessConfig.point`; `base` = legacy, `com` = centre of mass):
     - with `com`, fitness is the horizontal displacement of the robot's mass-weighted centre of mass (`fitness.py` `scored_position`);
     - the settle re-anchoring (`AA_settle.py`) and `FITNESS_MODE=sustained` use the same point.
  2. **`MUSCLED_FREE_JOINTS`** (sim config `DevelopmentConfig.muscled_free_joints`, read by `subpart.py`; default off as before):
     - every free joint gets a muscle;
     - the active/passive regulator pair sets its strength (0.1–1) instead of switching the motor on or off;
     - rigid joints stay fixed.
  3. **`HILL_VMAX`** 6 → 12 rad/s (sim config; `HillConfig.vmax` and `MotorConfig.max_speed`). It moves the whole muscle speed scale together: where the Hill curve's concentric force reaches zero, the servo's `maxVelocity`, and the speed at which graded excitation saturates.
  4. **`MUSCLE_STRENGTH_SCALE`** 8 → 16 (sim config `MuscleConfig.strength_scale`).
  5. **Unchanged:** wiring (`WIRE_OVERPRODUCTION=1`, `RECIPROCAL_WIRING=0`) and controller (`OUTPUT_MAP=pi`, noise 0.1 / 0.05 s) stay at pipeline defaults.

  `runit.py` records the four new switches. `_config_matches` treats a missing switch as its legacy value, so older experiments still resume; this was checked with the `_v2` config.
- **Checks:**
  - **Defaults unchanged:**
    - 48 top robots replay identically, including all energy-audit fields;
    - 240 generation-0 genomes develop and build identically;
    - the `_v2` config resumes, and a changed switch opens a new folder.
  - **Safety, before the run:** 116 generation-0 genomes were built with muscled free joints and run under the new muscles, on their own controllers and under a forced full-range 2 Hz sine.
    - No robot was airborne for more than 2% of the trial.
    - Peak joint speed was 10.2 rad/s, below the new 12 rad/s limit.
    - Rises of up to 1.2 came with matching muscle work.
    - The self-contact bug appeared in 1 of 116 robots, against 2 of 116 with the old muscles.
    - At 1/120 s, the median sine-drive distance ratio was 0.96 (66% of moving robots within 20%), against 0.98 (70%) with the old muscles, so the step dependence was no worse.
- **Design:**
  - runs 1–4, g = −10, 50 generations, 60 robots, error rates 0.0005 / 0.0005;
  - paired with runs 1–4 (generations 0–49) of `pop60r0005b0005g-10_seed42_v2`, which share the starting genomes and the per-generation seeds.
  - The baseline is re-scored by replaying its generation-49 populations (238 robots) with `FITNESS_POINT=com` under the baseline's own settings.
  - With 4 pairs, the smallest possible Wilcoxon p is 0.125, so the results below are reported per pair.
- **Fitness** (centre-of-mass distance at generation 49):

  | Run | Best, new | Best, baseline | Mean, new | Mean, baseline | Baseline's best by its own base score |
  |---|---|---|---|---|---|
  | 1 | **36.6** | 22.4 | 13.6 | 13.3 | 22.4 |
  | 2 | **41.0** | 3.4 | 24.6 | 1.3 | 10.8 |
  | 3 | **25.3** | 20.8 | 15.6 | 10.6 | 20.9 |
  | 4 | **21.8** | 7.9 | 10.3 | 1.2 | 9.7 |
  | Median | 31.0 | 14.4 | 14.6 | 6.0 | 15.9 |

  - The new arm is higher in all 4 pairs, for both the best robot and the population mean.
  - Baseline runs 2 and 4's best robots scored mostly by turning: 10.8 at the base, 3.4 by centre of mass.
  - **Learning curve:** the new arm's best at generations 0 / 10 / 20 / 30 / 40 / 49 was a median of 2.9 / 11.2 / 19.2 / 22.6 / 29.5 / 31.0.
- **Audit:**
  - **Self-contact bug:** 0 of 240 new-arm robots at generation 49 are flagged under the strict criterion (energy gained beyond muscle work > 0.01 m·g·r and > 20% of that work); the baseline has 0 of 238.
  - **Top 12 robots:** none airborne, peak joint speed 6.8 rad/s, energy excess 0.000.
  - **Replays:** every new-arm robot reproduces its recorded score to 7×10⁻¹⁵.
- **Movement** (top 3 unique robots per run):
  - **Body:**
    - all 12 are two spheres joined by one muscle (radii 2.0–3.0, mass 16–50);
    - across the generation-49 population, 91% of robots have two bodies and 88% one muscle;
    - in the baseline, 50% have two bodies.

    Muscled free joints raised the number of muscles available, but selection still settled on the two-sphere roller.
  - **Control:**
    - **Runs 1, 3 and 4:** driven by noise. With noise off they keep 0%, and touch plays no part.
    - **Run 2:** deterministic and touch-driven. With noise off it keeps 93–98%, and with touch zeroed it keeps 40–50%. The base's touch sensor triggers a full-range limit-to-limit swing (a reflex rhythm; video `analysis/run_02_top_replay.mp4`).
  - **Against a fixed sine:** the best of 0.5, 1 and 2 Hz full-range sines beats the evolved controller in runs 1, 3 and 4 (by 1.06–1.58×), but not in run 2 (0.89–0.90).
  - **Muscles:** switched back to the old settings (vmax 6, scale 8), the same robots keep 41–72%. Their gaits depend on the faster, stronger muscles.
  - **Timestep:** at 1/120 s they keep 0.77–1.01 (median about 0.91).
- **Conclusion:**
  - The changes roughly double real travel (best robot median 31.0 against 14.4) and raise the population mean in every pair, with no launches and no self-contact energy gain.
  - Centre-of-mass scoring removes the turning payoff. Selection then converges on the honest two-sphere roller, and the stronger, faster muscles make it travel further.
  - **Not solved:**
    - bodies still collapse to two spheres and one muscle;
    - three of four runs are still driven by noise, and a fixed sine still beats them;
    - only one run evolved touch-driven control.
- **Caveats:**
  - 4 pairs and 50 generations.
  - The baseline was selected on base distance, so on centre-of-mass distance it is judged by a measure it wasn't selected for. That is the point of the comparison, but it isn't a like-for-like test of selection.
  - The four changes were applied together. Only the muscle ablation separates one of them.
- **Next:** the wiring change discussed on Dec 13 (automatic in/out wires for neurons and muscles), now that bodies can move. Pipeline defaults are unchanged.
- **Files:**
  - `data/experiments/pop60r0005b0005g-10_seed42_com_muscle/`: config, initial genomes, the 4 run databases (shipped as `.xz` and left beside them, checked by SHA-256), final-generation CSVs and PRNG states.
  - `analysis/` in the same folder:
    - the baseline generation-49 extract (`v2_gen49_runs1to4.db`) and its exported robots (`base49.json`);
    - population and top-robot replays;
    - summaries (`pop_summary.json`, `top_char.json`, `curves.json`);
    - the video and the scripts.
  - The folder was created as `pop60r0005b0005g-10_seed42` and renamed, so the CSVs' experiment column shows the old name.

**37. Wiring: chemoaffinity, wires from sensors and neurons, wiring only built parts; 4 paired runs (Dec 14).**
- **Question:**
  - Entry 36's robots move well but are mostly driven by noise.
  - Their networks are sparse: about 6 wires per robot, half of them live, and 1.25 working neurons (a working neuron has an input and reaches a muscle).
  - Do these wiring rules give more connected, functional networks, and how do they change fitness and control?
- **Changes:** each block is marked `# NEW (2026-12-14)`, and all defaults reproduce the old behaviour. All three new switches are in sim config `WiringConfig`.
  1. **Trophic pruning: not changed.** The request was to let neurons that connect to other neurons survive, but `neurons_with_targets` already keeps any neuron that sends a wire to a joint or to another neuron; only self-loops don't count. Neurons die only when they have no outgoing wire at all, which is a wire-supply problem addressed by change 2.
  2. **`PART_WIRES=1`** (wires from sensors and neurons):
     - after the wire genes are dealt, every sensor and every neuron brings one wire of its own, in genome order;
     - a sensor's wire is an output, and neurons alternate output, input, output, …;
     - weight and joint/neuron preference come from the part's own gene (its `WR_W` and `WR_D` regulators, the same rule as a wire gene);
     - slot limits hold, a neuron's own wire never connects it to itself, and a neuron whose slot for that direction is full tries the other direction;
     - in `develop.py` these wires are stored as `PartWire` and weighted through `wire_weight`.
  3. **`BUILT_ONLY_WIRING=1`** (wire only parts that will be built):
     - development runs the physics builder's own limb-overlap check first (new `engine/placement_check.py`, using `PlacementMixin._resolve_body_placements_and_prune` on the same exported frame);
     - sensors, neurons and wires are then dealt only to bodies and joints that will be built, and sensor and neuron mounts on a pruned body go to the remaining bodies;
     - the builder (`AA_builder.py`) numbers network columns by each joint's position in the blueprint.
     - **Pre-existing bug found and fixed under this switch:** with the default, when the builder prunes a limb it renumbers the kept joints 0…n−1 and drops sensors on pruned bodies without remapping, so later joints and sensors read the pruned parts' wires. In 594 recent robots, 389 had a joint pruned, 55 (9%) had misaligned joint columns and 91 (15%) misaligned sensor rows. The default keeps this behaviour so old robots reproduce; I recommend turning `BUILT_ONLY_WIRING` on by default.
  4. **`WIRING_MODE=affinity`** (chemoaffinity):
     - every gene already counts every regulator codon, so non-body genes carry the body-mount direction regulators (`BR_S` and `BR_J` x/y/z balances) silently;
     - these now serve as ligands: `BR_S` on sources (sensors, neurons) and `BR_J` on targets (joints, neurons);
     - a wire's own `BR_S` and `BR_J` balances are its receptors, and it connects to the free source and target whose ligand best matches (cosine similarity; ties go to the lowest index);
     - the same rules as before decide what kind of connection each wire makes.

     No codons, genome length or gene parsing changed, and wiring stays entirely gene-determined.

  `runit.py` records the three switches, and older configs fill them in when resuming.
- **Checks before the run:**
  - **Defaults unchanged:** 48 replays (energy audit included), 240 generation-0 builds and 120 entry-36 blueprints are identical.
  - **New rules on 303 robots** (200 random, 103 evolved; 520 pruned joints): every check passes.
    - Development is deterministic.
    - Slot limits hold, and no part wire connects a neuron to itself.
    - No wire goes to a pruned joint, and no sensor sits on a pruned body.
    - The engine prunes exactly the joints development predicted, and every joint reads its own column.
  - **Development funnel** (entry-36 starting genomes, means per robot):

    | | Entry 36 rules | New rules |
    |---|---|---|
    | Wires | 6.0 | 9.0 |
    | Live wires | 0.58 | 1.88 |
    | Working neurons | 0.13 | 0.55 |
    | Robots with ≥ 3 working neurons | 4 / 240 | 19 / 240 |
    | Robots invalid because their network is empty | 10 / 240 | 18 / 240 |

    The rise in invalid robots comes from robots whose sensors would all sit on pruned limbs: they now count as having none.
  - **Mutant test** (20 top entry-36 genomes × 40 reproduction-rate mutants; body unchanged in 375 of 800):
    - networks identical in 42% of mutants against 56% under rotation;
    - 21% of wire entries changed against 13%.

    The new rules make previously silent regulators matter, so more point mutations reach the wiring.
- **Design:**
  - runs 1–4, g = −10, 50 generations, 60 robots, error rates 0.0005 / 0.0005;
  - entry 36's settings (`FITNESS_POINT=com`, `MUSCLED_FREE_JOINTS=1`, `HILL_VMAX=12`, `MUSCLE_STRENGTH_SCALE=16`; `OUTPUT_MAP=pi`, noise 0.1 / 0.05) plus `WIRING_MODE=affinity`, `PART_WIRES=1` and `BUILT_ONLY_WIRING=1`;
  - paired with entry 36's runs 1–4: same starting genomes and per-generation seeds.
- **Fitness** (centre-of-mass distance):

  | Run | Best at gen 49, new / entry 36 | Best ever | Mean, gens 40–49 | Best at gen 0 | Elite offspring keep (median) |
  |---|---|---|---|---|---|
  | 1 | **48.3** / 36.6 | 48.3 / 37.0 | 16.7 / 15.3 | 12.6 / 9.3 | 0.22 / 0.59 |
  | 2 | 30.0 / **41.0** | 37.9 / 41.4 | 16.0 / 23.0 | 6.8 / 4.5 | 0.73 / 0.76 |
  | 3 | **43.2** / 25.4 | 43.2 / 28.0 | 22.2 / 14.7 | 8.6 / 1.3 | 0.52 / 0.74 |
  | 4 | 21.4 / 21.8 | 30.2 / 21.8 | 12.4 / 10.0 | 3.7 / 1.2 | 0.63 / 0.78 |
  | Median | 36.6 / 31.0 | 40.5 / 32.5 | 16.4 / 15.0 | 7.7 / 2.9 | 0.58 / 0.75 |

  - **Higher with the new rules:** the best at generation 49 in 2 of 4 runs; the best ever and the mean over generations 40–49 in 3 of 4; the generation-0 best in 4 of 4.
  - **Lower:** heritability, in 4 of 4 runs. Offspring of the top 3 parents collapsing below 25% of their parent's fitness: 37% against 27%.
  - With 4 pairs the smallest possible Wilcoxon p is 0.125, so no difference is significant.
- **Network use** (generation-49 populations, development + build):

  | | Entry 36 | New rules |
  |---|---|---|
  | Live wires | 3.10 | 5.49 |
  | Working neurons | 1.25 | 2.20 |
  | Robots with ≥ 2 working neurons | 84 / 240 | 160 / 239 |
  | Networks with a loop of ≥ 2 neurons | 39 | 76 |
  | Oscillation-capable networks | 0 | 11 (all run 1) |

- **Control** (top 3 unique robots per run; entry 36's figures in brackets):
  - **Deterministic** (≥ 90% with noise off): 7 of 12 (3 of 12).
  - **Touch-dependent** (< 80% with touch zeroed): 9 of 12 (3 of 12).
  - **Run 1:** an intrinsic pattern generator. Each robot has a 5-neuron network with complex eigenvalues of positive real part. With noise off it keeps 93–103%. Its touch sensor is on throughout the trial, so touch carries no information, and zeroing it changes nothing. The muscle target is a clean square wave at about 1.2 Hz (video `analysis/run_01_top_replay.mp4`). It is the second intrinsic pattern generator in this project, after entry 27.
  - **Run 3:** deterministic touch reflexes (touch zeroed keeps 22–28%).
  - **Run 2:** touch reflexes, one deterministic and two partly noise-driven.
  - **Run 4:** noise plus touch.
  - **Against a fixed sine:** the best of the 0.5, 1 and 2 Hz full-range sines still beats the evolved controller in 10 of 12 (1.07–1.75×; entry 36: 9 of 12). Two of run 1's three robots beat every sine (by 1.03× and 1.33×).
  - **Muscles:** with the old muscle settings, the robots keep 25–61%.
  - **Timestep:** at 1/120 s, 0.84–1.10.
- **Bodies:**
  - 95% of the population has two spheres and 91% one muscle (entry 36: 91% and 88%);
  - all top robots are two-sphere rollers with one muscle, radius 1.4–4.2.
- **Audit:**
  - 0 of 239 generation-49 robots flagged for energy gained beyond muscle work;
  - two low-fitness robots (about 2.6) are briefly airborne (4% of steps), in muscle-powered hops with no energy excess;
  - peak joint speed 9.2 rad/s;
  - replays match the recorded scores to 7×10⁻¹⁵.
- **Conclusion:**
  - The wiring rules do what they were meant to:
    - networks are better connected and more of them work (1.8× the working neurons and live wires);
    - more controllers are deterministic and touch-driven, and one run evolved an intrinsic pattern generator;
    - starting populations are better.
  - Fitness is higher in most measures but not consistently: run 2 is worse at generation 49, and n = 4.
  - The cost is heritability: every pair is lower, matching the mutant test. Chemoaffinity and wires from sensors and neurons make more of the genome affect the wiring.
  - Bodies are unchanged: still two spheres and one muscle.
- **Next:**
  1. Make `BUILT_ONLY_WIRING` the default (it fixes a mapping bug).
  2. If heritability matters, test chemoaffinity and wires from sensors and neurons separately (2 arms).
  3. Multi-limb bodies still need a task or developmental change: R4 / part-count feasibility.
- **Files:**
  - `data/experiments/pop60r0005b0005g-10_seed42_com_muscle_wiring/`: config, initial genomes, the 4 run databases (shipped as `.xz` and left beside them, checked by SHA-256), final-generation CSVs and PRNG states.
  - `analysis/` in the same folder:
    - population and top-robot replays;
    - development funnels;
    - network structure for both arms;
    - fitness summaries and the video;
    - scripts (including `test_wiring37.py` and `mutant_net.py`).
  - The folder was created as `pop60r0005b0005g-10_seed42` and renamed, so the CSVs' experiment column shows the old name.

**38. Gene-determined part-wire direction, BUILT_ONLY_WIRING on by default; 8 runs × 100 generations (Dec 14).**
- **Question:**
  - Entry 37's wiring rules gave more working networks but lower heritability.
  - Does deciding each neuron's own wire direction from its gene (instead of alternating in genome order) help?
  - How do the rules behave over 8 runs and 100 generations?
- **Changes** (marked `# NEW (2026-12-14)`):
  1. **`PART_WIRE_DIRECTION`** (sim config `WiringConfig.part_wire_direction`; used only with `PART_WIRES=1`):
     - `gene` (default): a neuron's own wire is an output if it has at least as many output slots as input slots (its `NR_O` against `NR_I` regulators), otherwise an input; if that slot is full it tries the other direction;
     - `alternate`: entry 37's rule.
     - `runit._config_matches` ignores this switch when `PART_WIRES` is off.
  2. **`BUILT_ONLY_WIRING` is now on by default** (sim config and `EXPERIMENT_SWITCHES`). It fixes the pruned-limb network misrouting (entry 37). `BUILT_ONLY_WIRING=0` restores the legacy behaviour.
     - **Consequence:** pipeline defaults no longer reproduce older robots that had a limb pruned.
     - **Resuming:** an experiment created before 2026-12-14 resumes only with `BUILT_ONLY_WIRING=0`, because its config.json lacks the switch and is read as the legacy 0.
- **Checks before the run:**
  - **Legacy behaviour (`BUILT_ONLY_WIRING=0`):** 48 replays and 240 generation-0 builds are identical to before.
  - **Entry 37 reproduces** with `PART_WIRE_DIRECTION=alternate` (240 of 240 blueprints identical); the gene rule changes 91 of those 240.
  - **Wiring tests:** all pass on 303 robots.
  - **Mutant test** (reproduction-rate mutants, body unchanged): the share of mutants whose connections change was 40% → 38% on entry 36's genomes, and 31% → 32% on entry 37's.
  - So the alternation was only a small part of entry 37's heritability cost: mutations that create or remove neuron genes are rare. The cost comes mainly from chemoaffinity's winner-take-all choice and slot competition.
- **Design:**
  - runs 1–8, g = −10, 100 generations, 60 robots, error rates 0.0005 / 0.0005;
  - entry 37's settings plus `PART_WIRE_DIRECTION=gene`.
  - Generations 0–49 of runs 1–4 share seeds with entries 36 and 37. There is no matched control for runs 5–8 or generations 50–99.
- **Paired comparison, generations 0–49, runs 1–4** (medians; entry 37 differs only in the direction rule):

  | | Entry 38 | Entry 37 | Entry 36 |
  |---|---|---|---|
  | Best at gen 49 | 26.9 | 36.6 | 31.0 |
  | Mean, gens 40–49 | 12.7 | 16.4 | 15.0 |
  | Elite offspring keep, gens 40–49 | 0.59 | 0.58 | 0.75 |

  - Entry 38's best at generation 49 is higher than entry 37's in 1 of 4 pairs (run 2: 36.7 against 30.0) and than entry 36's in 0 of 4.
  - Its mean is higher than entry 37's in 2 of 4 pairs.
  - Heritability is unchanged from entry 37 and still below entry 36's (lower in 3 of 4 pairs).
  - With 4 pairs no difference is significant.
- **8 runs × 100 generations:**

  | Run | Best at gen 49 | Best at gen 99 | Best ever | Mean, gens 90–99 | Elite keep, gens 90–99 |
  |---|---|---|---|---|---|
  | 1 | 32.0 | 54.2 | 55.9 | 21.7 | 0.49 |
  | 2 | 36.7 | 39.9 | 40.1 | 24.9 | 0.93 |
  | 3 | 21.8 | 20.9 | 26.9 | 10.8 | 0.60 |
  | 4 | 17.1 | 24.5 | 28.7 | 11.7 | 0.76 |
  | 5 | 23.8 | 39.1 | 39.1 | 11.4 | 0.27 |
  | 6 | 15.2 | 16.1 | 20.4 | 8.0 | 0.63 |
  | 7 | 29.0 | 43.9 | 48.1 | 18.4 | 0.74 |
  | 8 | 36.7 | 39.7 | 42.1 | 26.6 | 0.98 |
  | Median | 26.4 | 39.4 | 39.6 | 15.0 | 0.68 |

  The best robot keeps improving after generation 50 (median 26.4 → 39.4; runs 1, 4, 5 and 7 gain the most).
- **Audit** (all 474 generation-99 robots that develop):
  - 0 flagged for energy gained beyond muscle work, and none airborne;
  - replays match the recorded scores to 7×10⁻¹⁵;
  - muscled joints briefly reach up to 15.6 rad/s when external loads push them (the Hill limit caps only the speed a muscle can drive), with no energy excess.
- **Bodies diversify:**
  - At generation 99 only 40% of robots are two spheres: mean 3.45 bodies, 35% with ≥ 2 muscles.
  - Already at generation 49 (runs 1–4), entry 38 has 3.03 bodies and 28% with ≥ 2 muscles, against 2.07 and 3% in entry 37.
  - With 4 runs this may be chance; the direction rule has no direct effect on bodies.
  - **Top robots** (3 per run, 24): runs 2, 3, 4, 5 and 6 have 3–7 bodies, and 8 of the 24 robots have 2 muscles.
  - **But each multi-muscle top robot depends on one muscle:** freezing the other keeps 97–100% of fitness.
- **Networks** (generation 99, means):
  - 4.2 neurons, 10.5 wires, 5.8 live wires, 1.83 working neurons (46% of robots have ≥ 2);
  - 49 of 474 networks are oscillation-capable, in 6 of 8 runs.
- **Control** (top 24):
  - **Run 1, an intrinsic pattern generator:** 7 neurons, oscillation-capable; keeps 90–92% with noise off; touch irrelevant. Its best robot (54.2) beats every fixed sine by 1.5×.
  - **Run 2, touch reflex on a 3-body, 2-muscle robot:** deterministic (99–100% with noise off), and with touch zeroed it stops (0–1%). It beats every sine (by 1.1–1.2×). Video: `analysis/run_02_top_replay.mp4`.
  - **Run 8, touch reflex:** deterministic, touch-dependent (1% with touch zeroed); 2 bodies.
  - **Runs 3–7:** noise-driven. A sine beats them in runs 3–6 and roughly ties in run 7.
  - **Totals:**
    - deterministic (≥ 90% with noise off): 9 of 24 (runs 1, 2 and 8);
    - touch-dependent: 7 of 24;
    - the evolved controller beats every sine: 8 of 24.
  - **Old muscle settings:** the robots keep 16–66%.
  - **Timestep (1/120 s):** 0.87–1.02 everywhere except run 3 (0.41–0.82, noise-driven and step-dependent).
- **Conclusion:**
  - The gene-determined direction is the more biological rule, but it did not restore heritability. The mutant test and the paired heritability both show no gain, and the paired fitness at generation 49 was lower than entry 37's in 3 of 4 pairs (n = 4, noisy).
  - Over 100 generations, with 8 runs:
    - fitness keeps rising;
    - bodies diversify to 3–7 bodies with second muscles;
    - three runs evolve deterministic control (one pattern generator, two touch reflexes);
    - there are no physics exploits.
  - Functional morphological complexity hasn't followed structural complexity: extra muscles move but don't contribute.
- **Next:**
  1. A matched control (8 × 100 with entry 36's or the baseline's wiring) before attributing any long-run effect to the wiring rules.
  2. Reducing chemoaffinity's mutational sensitivity (global stable matching, or a threshold to keep an existing connection).
  3. A task that rewards a second working muscle (`claude/research-question-requirements.md`, R4).
- **Files:**
  - `data/experiments/pop60r0005b0005g-10_seed42_com_muscle_wiring_gene/`: config, initial genomes, the 8 run databases (shipped as `.xz` and left beside them, checked by SHA-256), final-generation CSVs and PRNG states.
  - `analysis/` in the same folder:
    - fitness and heritability summaries (`arm38_full.json`);
    - the generation-99 population audit;
    - network structure at generations 49 and 99;
    - the top-24 characterisation (with each muscle frozen in turn);
    - the video and the scripts.
  - The folder was created as `pop60r0005b0005g-10_seed42` and renamed, so the CSVs' experiment column shows the old name.

**39. Is the limit heritability, muscle control or muscle capability? Entry 38's top robots (Dec 14).**
- **Test:** each entry-38 run's best generation-99 robot was given its best open-loop drive (per-muscle sine; frequency, amplitude, phase and offset found by search, 80 trials, centre-of-mass scoring). For the 2-muscle robots, each muscle was also driven alone. No repository code changed.
- **Results:**
  - **Capability is the block for second muscles.** Driven alone, a second muscle moves the robot 0.2–0.6 (against 21–52 for the main muscle), and driving both adds nothing except about 10% in run 6. Second limbs are small and have low strength genes, so their torque caps are 8–250× lower than the main muscle's (median cap ratio 8.2×: 4.6× from size³, 2.4× from the strength gene). At generation 0 there is no bias by limb order (211 against 208 robots).
  - **Control is a moderate limit.** Evolved controllers reach 1.06–1.48× below the best open-loop drive (median about 1.3×); the gap is smallest for the run-1 pattern generator (1.06) and the run-2 reflex (1.22).
  - **Heritability is not the block.** Elite offspring keep a median of 0.68, yet the best fitness rose from 26.4 to 39.4 between generations 49 and 99.
- **Conclusion:** a useless second limb is invisible to selection, so its size and strength genes drift low and it stays useless. A body or task in which a strong second limb pays is needed (entry 40).

**40. Multi-limb ceiling test: can strong extra limbs beat the one-limb robot? (Dec 17).**
- **Question:** on flat ground at g = −10 with entry 38's physics, does a body development could produce move further with two or more strong limbs than with one?
- **Method** (one-off, no repository code changed): about 17 bodies hand-built in development's export format, within its rules (radii 0.5 or 1 + 0.2k; child 0.5–2× its parent; mounts ≥ 45° apart; strength 1; perpendicular hinge axes). Each was given its best open-loop drive (150–250 trials × 2 seeds; 500–600 for the leaders). All drives energy-audited, no excess.
- **Results** (variants of entry 38's best one-limb robot, base 3.4, limb 2.8; "mass-matched" shrinks extra limbs to keep total mass equal):

  | Design | Bodies / muscles | Best distance |
  |---|---|---|
  | Champion, one limb | 2 / 1 | **57.3** |
  | + second limb at 90° | 3 / 2 | 48.5 |
  | + second limb at 90°, mass-matched | 3 / 2 | 48.1 |
  | + two-segment chain, mass-matched | 3 / 2 | 41.8 |
  | + mirrored second limb | 3 / 2 | 26.6 |
  | Four legs (either variant) | 5 / 4 | 18.3–19.1 |
  | Generic two-limb chain, mass-matched (base 3.0) | 3 / 2 | 49.1 |
  | Generic four legs (base 3.0) | 5 / 4 | 30.1 |

- **Conclusion:** strong extra limbs do move the robot, but no multi-limb design beat the one-limb robot, and four legs were the worst. Under this task (flat ground, distance in a fixed time, sphere bodies) a second limb gives no advantage even at full strength, so longer runs or diversity selection alone would not make second limbs functional.
- **Files:** `data/experiments/limb_ceiling_test_2026-12-17/`.

**41. Strength from the body housing the muscle, and muscle mass (Dec 20).**
- **Question:** the "smaller segment" strength rule handicaps small limbs on large bodies. Can strength come from the body that houses the muscle without bringing back the early joint explosions, and does charging muscle mass to that body change the ceiling test?
- **Method** (one-off; strength rule and muscle mass monkeypatched in test scripts, no repository code changed):
  1. Two- and three-sphere bodies driven by square waves (0.5–8 Hz) and sines (0.5–4 Hz) over the full range, with strength from the smaller segment, the larger segment, or the housing body (development parent). Development-legal sizes and extreme pairs (up to 92:1 radius, with `SEGMENT_SIZE_RATIO=100`).
  2. Entry 40's ceiling test with housing-body strength, without and with muscle mass (0.3 × strength gene × mass of a sphere of the cap size, added to the housing body).
- **Results:**
  - The builder already limits mismatch to 2× in radius, so in evolved robots the larger-body rule raises torque at most 8×.
  - Under the current implicit Hill control, strength from the larger body launched nothing and gained no energy, even at 92:1; joint speed stayed at the 12 rad/s Hill limit. The old explosion was an explicit-control artefact. Distance rose sharply (P5_C10: 2.3 → 21.7).
  - **One failure:** a light body between two strong joints under the larger-body rule (joint speed 14–17 rad/s against 12; 13.6 reversals/s at a 1 Hz drive; penetration 22% of the light body's radius). Housing-body strength can't produce that case and was stable everywhere.
  - **Ceiling test:** housing-body strength nearly closes the gap (champion 66.2, best multi-limb 64.7, against 57.3 and 41.5 under the current rule). Muscle mass reopens it (64.3 against 52.5; four-legged cores 58–75% heavier). Multi-limb designs bound (centre of mass rises about 1.2 units, airborne 15–50%), energy-clean.
- **Conclusion:** housing-body strength plus muscle mass is safe and closer to biology, but one limb still wins on flat ground. Not adopted.
- **Files:** `data/experiments/muscle_rule_test_2026-12-20/`.

**42. Ceiling test on fractal terrain (Dec 20).**
- **Method** (one-off; ground replaced by a PyBullet heightfield via a monkeypatch, no repository code changed): fBm Perlin terrain (octaves at 10, 5.2, 2.7, 1.4 units), 0.5-unit grid over ±75 units, overall slope removed, flat start pad of radius 10. Moderate: median slope 7.6°, 95th percentile 15°; rough: heights doubled (median 15°, 95th percentile 28°). Drives optimised on two training terrains and scored on four unseen terrains at each roughness; the current rule and housing-body strength + muscle mass.
- **Results** (mean of four unseen terrains): one-limb champion 46.9 (moderate) and 33.4 (rough) under the current rule, against 36.8 and 27.6 for the best multi-limb design. Under housing-body strength + muscle mass: 48.4 and 30.5, against 39.8 and 26.7. The gap shrinks only from 25% (flat) to 17% (rough) under the current rule. Training on rough terrain helped only one design. No terrain-caused energy creation.
- **Conclusion:** rough ground slightly favours extra limbs but doesn't reverse the ranking. Smooth relief is the setting where rolling still works; obstacles would be the stronger test.
- **Files:** `data/experiments/terrain_ceiling_test_2026-12-20/`.

**43. Energy budget in selection: ceiling test (Dec 20).**
- **Rule tested** (one-off, test scripts only): each robot has a metabolic budget B = β·M·|g|. Each step costs positive joint work ÷ 0.25 plus negative joint work ÷ 1.2. When the budget is spent the muscles go limp and the robot coasts; fitness is still centre-of-mass displacement. β = 200 (loose; the champion's unconstrained drive spends about 405) and 100 (tight). Drives re-optimised under each budget; close pairs repeated with 3 seeds.
- **Results:**

  | | Current rule, loose | Current rule, tight | Housing + mass, loose | Housing + mass, tight |
  |---|---|---|---|---|
  | One-limb champion | 36.8 | **22.8** | **40.3** | **23.9** |
  | Best multi-limb design | **37.1** (side limb at 90°) | 21.4 | 30.1 | 17.7 |
  | Four legs (best variant) | 16.2 | 9.9 | 18.1 | 8.9 |

  - Under the current rule the energy budget erases one limb's advantage (tie at the loose budget, 6% behind at the tight one; 25% without a budget). Under housing-body strength + muscle mass it widens the gap to 25–26%.
  - Cost of transport fell under the budget (champion 7.1 → 5.5 / 4.7), but robots still spend about 5–25× more energy per distance than animals. There is no cost for holding a muscle still.
- **Conclusion:** the first lever that brought a multi-limb design level with one limb, under the current strength rule only.

**44. Energy budget in evolution: 8 runs × 100 generations, g = −10 (Dec 20).**
- **Setup:** entry 38's settings plus the energy budget (β = 200), paired with entry 38 (identical initial genomes; the budget was the only config difference). The budget code (`ENERGY_BETA`, `world.start_energy_budget`) existed only in the cloud copy and **was not moved into this build**.
- **Runner bug found:** `runit.make_io_file` gives every process with the same population, error rates and gravity the same `../io/` folder. A first attempt ran two batches in parallel; they overwrote each other's blueprints, so robots were scored as other robots (run 1 diverged at generation 19; 2 of 30 top robots didn't replay). That attempt was discarded and rerun as one process with a resumable runner that gives each run its own io folder. Entries 36–38 each ran as one process (all 40 entry-38 top robots replay exactly). **This build still has the shared io folder:** don't run two experiments with identical settings at the same time on one machine.
- **Results** (best of the generation-99 top 5, all scored under the budget):

  | | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 | Run 7 | Run 8 | Median |
  |---|---|---|---|---|---|---|---|---|---|
  | Entry 38 robots, rescored with budget | 26.8 | 37.0 | 20.9 | 24.5 | 38.9 | 16.1 | 32.1 | 37.3 | 29.5 |
  | Energy runs | 41.3 | 37.1 | 28.2 | 24.5 | 25.9 | 16.1 | 38.6 | 42.4 | **32.6** |

  - Efficiency was selected (better in 5 of 8, worse in 1; p = 0.31). Unconstrained speed fell slightly (median 33.4 against 39.4). Runs 4 and 6 evolved identically to entry 38, because their robots never exhaust the budget.
  - No shift towards multiple limbs: top robots are 2 spheres with 1 muscle in 4 runs, and freezing any second muscle keeps 91–104%. Population: 6.2% with ≥ 2 muscles (4.4% in entry 38). Heritability median 0.75 (0.68).
- **Conclusion:** the ceiling test's tied two-limb design was not found in 100 generations; evolution refined the one-limb robot instead.

**45. Longer joints (`JOINT_GAP_FRACTION`): ceiling test (Dec 21).**
- **Change:** the pivot stays on the parent's surface and the child sits further out (gap 0.5, 1 or 2 smaller-radii, instead of 0.12). The space between is a weightless rigid link without a collision shape. Swing opens from about ±32° to ±69°, ±95° and ±138°.
- **Results** (drives re-optimised; current rule):
  - Without a budget every design improves, legged ones the most (four legs 13.3 → 28.6 at gap 1), but so does the champion (57.3 → 68.6 at gap 2); its lead stays at 15–23%.
  - With the energy budget, longer joints hurt every design (champion 37.1 → about 30; cost of transport 5.5 → about 7). A longer lever lifts the limb higher every stroke, and nothing returns that energy.
  - The weightless link never went through the ground or another body in any optimised drive.
- **Conclusion:** longer joints fix the narrow swing but need elastic energy return to be efficient (entry 46).

**46. Series-elastic tendon (`TENDON`): implementation and brief evolution (Dec 21).**
- **Change:** see the running log (Muscles and joints, 2026-12-22). Each muscle gets a contractile angle in series with a tendon spring; contractile speed and tendon torque are solved together implicitly with the existing joint-inertia estimate; the torque is applied with `TORQUE_CONTROL`. Off by default.
- **Physics checks:**
  - off: identical to before;
  - on, 40 entry-38 top robots: 0 energy flags, airborne ≤ 1.6%, joint speed ≤ 12.5 rad/s; 1/240 against 1/60 s median ratio 1.00 (servo 0.945);
  - a hanging limb with a relaxed muscle swings exactly like a limp joint (the servo, commanded to its own position, freezes it). Holding a raised limb, the contractile element does 27% less positive work than the joint receives.
- **Brief evolution:** 4 runs × 30 generations, g = −10, paired with entry 38 (no energy budget). Best at generation 29: 56.5 / 36.8 / 24.5 / 9.3 against 32.2 / 34.2 / 17.4 / 12.8 (higher in 3 of 4). Entry 38's generation-29 robots score 7% more with the tendon. In run 4 all five top robots need both muscles (freezing either loses 40–90%), the first top-5 set to rely on two muscles, though the weakest run. Population with ≥ 2 muscles 2.9% against 0.8%.
- **Caveat:** the excitation rule still includes the servo's velocity term, so commanded muscles still damp the limb.

**47. Tendon + energy budget + longer joints: 5 runs × 100 generations, g = −10 (Dec 21).**
- **Setup:** `TENDON=1`, `ENERGY_BETA=200`, `JOINT_GAP_FRACTION=1.0`, otherwise entry 38's settings; paired with entries 38 and 44 (runs 1–5). With the tendon, the budget charged contractile work. (The energy budget is not in this build.)
- **Results** (best of the generation-99 top 5, all under the budget): 29.3 / 33.4 / 41.5 / 39.6 / 32.4, median 33.4, against 28.2 for entry 44 and 26.8 for entry 38's robots rescored. Runs reached 90% of their final best by generation 9–36 (33–88 before). Population with ≥ 2 muscles 15.4% (entry 44: 6.2%). No top robot uses more than one muscle (run 5's second muscles: freezing keeps 97–104%). All 25 top robots replay exactly; 0 flagged.
- **Open issue:** run 4's top robots score about half at 1/240 s even with noise off. Not the energy accounting, joint limits or self-contact; the servo with the same body is stable. Specific to the tendon on that body; cause not found.

**48. Low gravity (g = −4): this build against the tendon + energy + long-joint build, 5 × 100 each (Dec 21).**
- **Setup:** an exact copy of this build (checksums matched) with entry 38's settings, and the entry-47 build, each 5 runs × 100 generations at g = −4, from the same initial genomes as entries 38 and 47. The energy budget scales with gravity, so at −4 it is 0.4× that at −10.
- **Results:**

  | | Best (median of runs) | Mean bodies | ≥ 3 bodies | ≥ 2 muscles | Working neurons |
  |---|---|---|---|---|---|
  | This build, −4 | 42.1 | 3.32 | 57% | 0.7% | 0.88 |
  | This build, −10 (entry 38) | 39.1 | 3.45 | 60% | 4.4% | 1.04 |
  | Tendon + energy + long joints, −4 | 26.6 | 3.76 | 59% | 19.1% | 0.63 |
  | Tendon + energy + long joints, −10 (entry 47) | 33.4 | 3.35 | 41% | 15.4% | 1.00 |

  - This build: low gravity changed little; robots with ≥ 2 muscles became rarer. The 4- and 6-body top robots drive one muscle (freezing the other loses ≤ 10%). Top robots hop (airborne up to 21%, energy-clean).
  - Tendon build: bodies became bulkier, but only 1 of 25 top robots needs both muscles.
  - All 50 top robots replay exactly; 0 flagged. Tendon timestep sensitivity again in one run (22.5 → 12.4 at 1/240 s).
- **Interpretation:** low gravity is not a "water stage". Buoyancy reduces weight but keeps drag and inertia; low gravity reduces weight and traction together while muscle strength stays the same, so one strong lever becomes relatively stronger.
- **Files (entries 43–48):** analysis scripts and databases are in the cloud workspace only (`data_e39`, `gap`, `data_t40`, `data_t41`, `data_g4_wd`, `data_g4_cl`); not copied to `data/experiments/`.

**49. Neutral free/rigid rule and a tendon compliance gene: implementation and short test (Dec 27).**
- **Why:** with the tendon, every muscle had the same compliance (`TENDON_STRAIN` = 0.2 rad), a design imposed on every robot. Compliance is now gene-determined, with neither stiffness nor springiness the default, so selection on it can be measured.
- **Change:** see the running log (Joint rule and tendon compliance gene, 2026-12-27). No codon or regulator-pool change: the `JR_FR±` balance now also sets compliance. With `FREE_RIGID_RULE=threshold`, a joint with no FR regulators is free and muscled at the default strain (0.2 rad); about two net `FR+` codons give the springiest tendon (0.8 rad), about two net `FR−` codons make the joint rigid, and one net codon either way gives 0.50 or 0.08 rad (symmetric on a log scale). The fitness origin fix from entry 36 (`AA_settle.py` used the base body's position again) and the tendon code (missing from `muscle_actuation.py` since Dec 25) were restored first.
- **Checks:**
  - Defaults unchanged: 150 random genomes give byte-identical blueprints (default and entry-38 settings); 8 saved robots replay identically with the servo and with `TENDON=1`, and `TENDON_STRAIN_MODE=gene` on blueprints without the new column matches `fixed` exactly.
  - Rule checks (8 of 8 pass): no FR regulators → muscled at 0.2; equal FR+/FR− → 0.2; ±1 net codon → 0.50 / 0.08 (product 0.04, symmetric); ±2 → 0.8 cap / rigid; independent of development length.
  - On developed robots, `gene` differs from `fixed` only where a moving joint's strain isn't 0.2; setting every strain to 0.2 reproduces `fixed` exactly; the servo ignores the column.
- **Random genomes (150, entry-38 settings):** rigid joints fall from 60% (sign rule) to 3%; the strain distribution is nearly symmetric (37% stiffer than default, 41% springier, 22% at the default, 2.6% at the springy cap), and rigid joints (3.0%) match the springy cap. The abort rate is unchanged (13 of 150).
- **Short evolution:** 2 runs × 8 generations, g = −10, entry-38 settings plus `FREE_RIGID_RULE=threshold TENDON=1 TENDON_STRAIN_MODE=gene`, from entry 38's initial genomes. Best by generation 7: 6.3 and 17.5 (entry 38: 21.6 and 9.9); every generation-0 robot plans ≥ 2 muscled joints, and no joint is rigid by generation 7. Median strain by generation 7: run 1 0.21, run 2 0.17; top robots use 1–2 muscled joints with strains from 0.08 to 0.41. All 12 top robots replay their database fitness exactly. Too short for conclusions about selection on compliance.
- **Files:** cloud workspace only (`data_fr`, `scripts/fr_char.py`, `scripts/devgen.py`).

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
