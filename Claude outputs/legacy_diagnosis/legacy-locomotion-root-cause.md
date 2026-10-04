# Why PyBullet evolves toppling pillars and legacy didn't: root cause (2026-10-02)

Question: legacy C++ evolution produced multi-limb robots that moved far.
The PyBullet port evolves 2-sphere towers that topple. Fitness scoring must
stay the same. Why do the two diverge?

Method (all of it actually run, not inferred):
- Built a headless copy of `NoiseWorld` against **Bullet 2.82** (the version
  in the legacy build), with physics/ANN/fitness copied verbatim plus
  ablation flags and an energy trace. Tools are in
  `Claude outputs/legacy_diagnosis/` on the user's machine.
- Ran a **2x2 factorial evolution** (pop 60, 100 gens, gravity -10, error 0.005,
  same selection/mutation/seeding as `runit.py`): {legacy `subpart.py` (commit
  46415151), current `subpart.py`} x {legacy engine, PyBullet engine}. Then a
  fifth run: PyBullet plus a pacemaker input (fitness unchanged).
- Replayed every run's top genomes with ablations: motors off, parent/child
  collision off, rigid lock angle set to 0, joint-target variability, energy
  accounting.

## Finding 1: legacy's touch sensors never fired, so the ANN never did anything

`NoiseWorld.h` declares `btAlignedObjectArray<int*> IDs` and fills it with
`IDs.push_back(0)` (null pointers). Every collision object's user pointer is
`&IDs[k]`, so in `myContactProcessedCallback`, `*ID1`/`*ID2` always read
**0**. Only `bodyTouches[0]` (the ground slot) is ever set. The sensor loop
reads `bodyTouches[body_id + 1]`, which is always 0. The 2016 original
(commit cd6101e6) has the same code.

Measured: **0 sensor activations** in every legacy run: 56 random genomes and
all evolved winners. So `sensorTouches` is all zeros, and every ANN layer
outputs 0. Then `2/(1+e^0)-1 = 0`, so **every motorized joint gets a constant
target of 0 rad** (clamped by `btAngularLimit::fit` when 0 lies outside the range).
Turning the motors off barely changes legacy fitness: random genomes mean
18.1 vs 17.2, top evolved winner 200.4 vs 200.4. Several top legacy winners
have no motorized joints at all.

> This corrects `legacy-vs-pybullet-comparison.md`, which called the legacy
> controller a "faithful match". Legacy's controller was inert. Its movement
> was never neurally driven.

## Finding 2: legacy movement came from energy the solver injected

With motors **disabled**, legacy robots' total mechanical energy (KE + PE
above rest) climbs far past the potential energy they spawn with. That is
impossible for a passive system:

- Random genomes (legacy dev): median peak energy = **8.4x** spawn PE; 77%
  of robots exceed 2x.
- Top-15 evolved legacy winners: peak energy **19x to 770x** spawn PE.
  Kinetic energy keeps rising through the episode.

Two mechanisms, both confirmed by ablation on the evolved winners (mean
fitness 117):

1. **Rigid joints locked at ±π, fighting parent/child contact.** For a rigid
   joint (`lower == upper`), `btAngularLimit` locks the hinge at that angle
   with unbounded corrective impulse. The genome very often produces ±π
   (`(a-b)/(a+b)` saturates). A 180° lock drags the child sphere through its
   own parent, and parent/child collision (`addConstraint(joint, false)`)
   pushes back. That is a permanent constraint-vs-contact fight that pumps
   energy. Fixes: parent/child collision off → mean fitness 41; rigid locks
   set to 0 → 40; both → 29.
2. **Interpenetrating spheres at spawn.** All 15 of the top winners spawn with 1–28
   overlapping *unlinked* sphere pairs, up to 10 units deep. These come from
   duplicate joint mounts (see Finding 4). Bullet pushes them apart against
   the hinge constraints every step. More stacked limbs means more thrust,
   which is why legacy rewarded "multiple limbs".

The "articulation" seen in legacy was these joints being thrashed by solver
corrections, not controlled movement.

## Finding 3: the PyBullet port removed every one of those energy sources (correctly)

- θ_max clamp: a ±π lock becomes ±θ_max (no driving the child through the parent).
- Featherstone multibody: joints can't be pried apart, so there's no
  constraint-vs-contact fight.
- 0.95 collision radius plus a 3% gap: parent and child don't touch at rest.
- `_initial_body_overlaps` **rejects** any blueprint with interpenetrating
  spheres (fitness 0). This hit 15 of 30 multi-body random legacy-dev genomes.
- `settle()` removes free fall from spawn height.

Result: on the same 56 random genomes, legacy median fitness is **11.5**
and PyBullet's is **≈0** (max 0.77). The only energy left is gravity plus
real motor work.

## Finding 4: the PyBullet controller is also effectively constant, so toppling is the optimum

- Touch sensors: 0 activations in every PyBullet winner. Two reasons. The
  receptive field is a fixed ±0.1 box regardless of body size. And for child
  links, `PointWorldToLocal` uses the link (joint/pivot) frame
  (`getLinkState[4:6]`), not the sphere's centre-of-mass frame. That shifts
  every child sensor by about one radius.
- CTRNN: with no bias and a ±1e-3 initial state, neuron state decays to about
  1e-80. Motor-target standard deviation after the first second is **0.000**
  in every winner.
- So each motor makes one move, from spawn angle 0 to a constant target, and
  then holds. On a rigid joint (lock ≠ 0) that one move is the "snap".

Every top PyBullet winner (current dev) is 2 bodies with 1 rigid motorized
joint. With motors made passive, fitness drops to 0. The snap tips a
top-heavy tower and gravity does the rest. With energy conserved and no
time-varying control, this is the best strategy available, not an evolution
bug.

## Finding 5: a shared `multi_evodevo` change also cut limb count

`subpart.py`'s mount de-duplication changed after the legacy era (commit
46415151 → HEAD). It went from an exact-duplicate check over
`zip(s_mount_loc, j_mount_loc)`, which skips the check entirely when a body
has no sensor mounts, to a 5° minimum angular separation
(`MIN_MOUNT_ANGULAR_SEPARATION = π/36`; the comment says 45°). On the same 60
random genomes:

- Legacy dev: 3.8 bodies on average; 30 of 56 have ≥3.
- Current dev: 2.25 bodies on average; 10 of 51 have ≥3. More development
  aborts (9 vs 4).

## Factorial evolution results (median of best over the last 10 gens)

| Dev code | Engine | Best fitness | Mean bodies | Pop. fraction ≥3 bodies | Rigid-joint fraction |
|---|---|---|---|---|---|
| legacy | legacy | 390 | 5.9 | 0.83 | 0.77 |
| current | legacy | 200 | 2.2 | 0.08 | 0.93 |
| legacy | PyBullet | 28 | 3.1 | 0.33 | 0.79 |
| current | PyBullet | 14 | 2.1 | 0.07 | 0.83 |
| current | PyBullet + pacemaker | 19 | 2.0 | 0.02 | **0.17** |

- The **engine** sets whether high fitness is available: the legacy glitch
  gives about 200–400; honest physics gives about 14–28.
- The **dev change** sets limb count. Legacy physics plus current dev still
  converges to 2-body robots.
- The legacy engine's high scores need no working controller at all.

## Counterfactual: give the controller a rhythm (fitness unchanged)

Experiment only, via `pyablate.py`. Sensor slot 0 was driven by a 1 Hz square
wave through the genome's own evolved s2n/s2j weights, a minimal
central-pattern-generator input. Real touch sensors still barely fired, so the
clock did the work.

- Top 10 after 100 gens: **9 of 10 use a free (non-rigid) motorized joint**,
  with targets oscillating at about 0.32 rad SD.
- 9 of 10 are still moving at step 999. Only a median 3.5% of their distance
  comes in the first 2 s, against 46% for the toppling winners. The base
  stays grounded.
- The population's rigid-joint fraction dropped from 0.83 to 0.17. Selection
  actively switched from snap-and-topple to joint-driven crawling at a
  similar or better fitness level.

So the PyBullet physics can reward real gait. What was missing is a
controller that can produce time-varying commands.

## Implications and options (none implemented; fitness untouched)

1. Don't use legacy behaviour as the target. Its locomotion was solver
   energy injection plus an inert controller. Reproducing it means
   reintroducing those bugs.
2. Give the controller a source of rhythm (highest leverage, biologically
   grounded):
   - a CPG/pacemaker input, or
   - evolvable neuron biases and time constants so the CTRNN can self-oscillate.
3. Fix touch sensing:
   - use the COM frame (`getLinkState[0:2]`) for child links;
   - scale the receptive field with body size.
4. Make genome-"rigid" joints actually fused, either `JOINT_FIXED` or built
   at the lock angle. This removes the snap exploit.
5. If multi-limb bodies matter, revisit the 5° mount de-dup and the
   whole-robot rejection on overlap. Resolving or pruning only the offending
   limb would keep more limbs without bringing back the legacy energy glitch.

Caveats:
- One seed per condition.
- Bullet 2.82 was built on Linux in single precision. Individual trajectories
  are chaotic and won't match the user's Windows build bit-for-bit, but the
  IDs bug, the energy injection and the ablation effects are structural.
