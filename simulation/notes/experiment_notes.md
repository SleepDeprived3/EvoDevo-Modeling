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
