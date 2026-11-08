# EvoDevo PyBullet simulation: experiment log (2026-09-12 to 2026-11-08)

## Files

| File | What it is |
|---|---|
| `physics_engine.py.bak` | The oldest surviving engine, the 2026-09-13 backup taken just before the switch to `POSITION_CONTROL`. It has the hand-written torque PD with slew limiter, the light-parent inertia multiplier and 0.95 collision spheres. Long comments are shortened; the code is unchanged. |
| `physics_engine_revised.py` | The engine as of the last experiment in this log, with every change below. Long comments are shortened; the code is identical to the engine used for the runs. It passes all 13 test files in `python_sim`. To use it, import it in place of `physics_engine_MULTI` (as `main.py` does). |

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
