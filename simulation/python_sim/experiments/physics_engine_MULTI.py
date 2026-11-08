"""physics_engine_(MULTI)
Used to run a pybullet implementation of the physics engine (instead of Bullet sim, 
which was previously used in previous iterations).

This file is currently a work in progress, and is not fully implemented yet,
but the hope is that this engine will allow for a stronger and more easily adoptable/adjustable
implementation of the physics simulation used in the previous ECE mode.

Author: James Hatch
"""

from pathlib import Path

import pybullet as p
import pybullet_data
import numpy as np
import math
import time
import csv
from collections import deque


# ---- All identified part constants ----
# world properties
UNITS_TO_RADS = math.pi
# ---- touch sensors (2026-10-04; see claude/touch-sensing-fix.md) ----
# Each sensor is a unit direction on its sphere's surface (blueprint mount
# vector). It responds to any contact point whose direction from the sphere's
# CENTRE lies within SENSOR_RECEPTIVE_HALF_ANGLE of that direction: a
# circular receptive field covering a fixed fraction of the body's surface,
# so its surface radius (~angle * size) scales with body size. Replaces the
# old fixed +/-0.1 axis-aligned box, which covered ~11 deg of a size-0.5 body
# but ~1 deg of a size-5 body.
SENSOR_RECEPTIVE_HALF_ANGLE = math.radians(30.0)
SENSOR_RECEPTIVE_COS = math.cos(SENSOR_RECEPTIVE_HALF_ANGLE)
# A contact counts as touch when the surfaces are penetrating or separated by
# at most this much. Collision spheres are full size (COLLISION_RADIUS_SCALE
# = 1.0), so this is measured from the body's real surface. Must stay below
# PyBullet's contact-breaking threshold (0.02 by default) or such points are
# never reported at all.
SENSOR_CONTACT_MARGIN = 0.005
# Sensor output mode:
#   "phasic" (default) -- rapidly-adapting receptor: outputs 1 for
#       SENSOR_PULSE_STEPS physics steps whenever contact inside the field
#       starts OR stops, 0 otherwise (Meissner/Pacinian-like on/off response).
#   "tonic" -- outputs 1 for as long as contact persists (the pre-2026-10-04
#       semantics).
# Neither mode changes the genome: sensor count, mount location and wiring
# genes are read exactly as before; only what the 0/1 signal means changes.
SENSOR_MODE = "phasic"
# ~50 ms at 60 Hz, the order of a rapidly-adapting afferent's on/off burst;
# also long enough for the downstream CTRNN (tau = 0.1 s) to register it.
SENSOR_PULSE_STEPS = 3
DENSITY = 1.9098593171   
FRICTION = 0.8
ROLLING_FRICTION = 0.5

# motors
MOTOR_MAX_IMPULSE = 0.4
DT = 1.0 / 60.0
BASE_TORQUE_CONSTANT = MOTOR_MAX_IMPULSE / DT
# rad/s; passed as maxJointVelocity in create_robot's changeDynamics call so
# every joint is capped here instead of at PyBullet's own unconfigured
# default (100 rad/s). 6 rad/s =~ 340 deg/s, a fast but not absurd peak
# joint speed at this sim's scale.
MAX_MOTOR_SPEED = 6.0
JOINT_DAMPING = 0.5

# ---------------------------------------------------------------------------
# CTRNN neuron dynamics (2026-09-29; see claude/ctrnn-controller-plan.md).
#
# The controller's neuron population ("n2n") used to be evaluated as a
# single one-shot feedforward layer, recomputed from scratch every physics
# step from that step's sensor readings alone -- no persistent state, no
# memory, nothing carried from one step to the next (identical to legacy;
# see legacy-vs-pybullet-comparison.md's Controller/ANN section). Once a
# robot's contact pattern stabilizes, that made every joint's commanded
# target mathematically frozen, with nothing able to unstick it -- the
# documented "joints move, then stop after about a second" symptom.
#
# Each neuron is now a leaky integrator (a continuous-time recurrent neural
# network / CTRNN, the standard ALife/evolutionary-robotics model for this
# exact problem -- Beer & Gallagher 1992 and its many descendants):
#
#     tau * dy_i/dt = -y_i + sum_j(W_ij * sigma(y_j + bias)) + input_i
#
# Euler-integrated at the physics dt. This reuses weights_n2n exactly as
# evolved -- it is already a full N x N matrix (confirmed directly in
# multi_evodevo/blueprint.py's make_matrix/ann_to_send), so it can already
# express self-loops and cycles between neurons; no genome change was
# needed to allow the recurrent connectivity a CTRNN's sustained,
# self-driven oscillation depends on. See _update_ctrnn_neurons() below.
#
# tau/bias are global constants for now, not evolved per-neuron -- doing
# the latter would mean extending the genome's fixed-size codon/regulatory
# -pool system in multi_evodevo/ (part.py/subpart.py/initiate.py), a bigger
# and riskier change to the core genetic encoding than this fix needs to
# start with (per the project's own "default simpler" priority). See the
# plan doc's "Phase 1 vs Phase 2" scoping note for the follow-up path to
# making these evolvable per neuron.
#
# NEURON_TIME_CONSTANT (seconds): chosen relative to DT (1/60 s) the same
# way TORQUE_SLEW_FRACTION_PER_STEP was -- ~6 physics steps (~100 ms) to
# substantially update, comparable to the muscle-activation timescale
# reasoning already used elsewhere in this file, and well inside the
# Euler-stability region (dt/tau << 2) for DT = 1/60 s.
NEURON_TIME_CONSTANT = 0.1
NEURON_BIAS = 0.0

# ---------------------------------------------------------------------------
# Intrinsic neuronal noise (2026-10-04; see claude/ctrnn-noise.md).
#
# Real membrane potentials fluctuate constantly (stochastic ion-channel gating,
# probabilistic synaptic release). Modelled as a white-noise input current to
# each CTRNN neuron, which the neuron's own leak low-pass filters:
#
#     tau * dy = (-y + sum_j W_ij*sigma(y_j + bias) + input) dt + sigma_n dW
#
# integrated with Euler-Maruyama (noise increment scales with sqrt(dt), so the
# statistics do not depend on the physics step size). For an isolated neuron
# this is an Ornstein-Uhlenbeck process with stationary variance
# sigma_n^2 / (2*tau), so the noise is specified by its stationary SD in
# membrane-potential units and sigma_n = NEURON_NOISE_SD * sqrt(2*tau).
#
# Each neuron's initial state is also drawn from that stationary distribution
# (a resting brain is never silent). NEURON_NOISE_SD = 0 restores the exact
# pre-noise behaviour (deterministic +/-1e-3 symmetry-breaking seed, no noise).
#
# Randomness comes from a per-evaluation seed passed down from multi_evodevo
# (the agent's per-generation seed; see PyBulletWorld(noise_seed=...)), so a
# whole evolutionary run is reproducible from its master seed.
NEURON_NOISE_SD = 0.1
# Independent stream id: the agent seed also drives development build errors
# in multi_evodevo, so the noise generator uses SeedSequence([seed, this]).
NOISE_STREAM_ID = 1

# Per-neuron bias and time constant hooks (2026-10-10; see
# claude/neuron-bias-tau-and-limbs.md). PyBulletWorld.neuron_bias / neuron_tau
# can hold one value per neuron; an empty list or missing entry falls back to
# NEURON_BIAS / NEURON_TIME_CONSTANT. The genome no longer evolves these (the
# evolvable version lowered fitness in every tested range and was reverted), so
# main.py leaves both lists empty and every neuron uses the global defaults
# (bias 0, tau 0.1 s). Time constants are clamped to at least
# NEURON_TAU_MIN_STEPS physics steps to keep the Euler update stable.
NEURON_TAU_MIN_STEPS = 2.0

# See create_robot's changeDynamics call and _biological_torque_cap below.
# PyBullet's jointLowerLimit/jointUpperLimit (set via changeDynamics) only
# have holding force if jointLimitForce is ALSO set -- confirmed directly
# against this sim's pybullet build (bulletphysics/bullet3#2919 added
# jointLimitForce as a separate, required parameter; without it, a joint
# configured with e.g. a +/-0.05 rad limit was driven straight through to a
# 1.2 rad target under both POSITION_CONTROL and a large TORQUE_CONTROL
# force, with zero resistance from the "limit"). This was true of the
# ORIGINAL code too (create_robot's changeDynamics call never set
# jointLimitForce) -- an independent, pre-existing gap, not something the
# 2026-09-13 POSITION_CONTROL change introduced. See
# claude/pybullet-architecture-review.md for the verification.
JOINT_LIMIT_FORCE_STIFFNESS = 20.0

# ---------------------------------------------------------------------------
# Actuator control mode (2026-09-13, architecture review): actuate_joint now
# drives every motorized joint with PyBullet's native POSITION_CONTROL
# (implemented internally as a constraint, solved implicitly in the same
# linear system as contacts and joint limits) instead of a hand-rolled PD
# computed in Python and applied via TORQUE_CONTROL (an explicit external
# force, decoupled from that same-step solve). See
# claude/pybullet-architecture-review.md for the full rationale, and
# claude/joint-explosion-investigation.md for Mechanisms 3/5/6, which were
# all specific consequences of the old explicit-force approach (bang-bang
# saturation, torque/inertia mismatches, and the light-parent "floating"
# bug) and needed their own hand-built safety nets (a slew-rate limiter, an
# inertia-safety multiplier) that are no longer required with an implicit
# controller. POSITION_GAIN/VELOCITY_GAIN are PyBullet's own
# positionGain/velocityGain terms (not numerically interchangeable with the
# old dimensionless PD_KP/PD_KD -- PyBullet's internal error formula
# differs), calibrated empirically against the same regression cases the
# old controller was tuned against (see test scripts referenced in the
# architecture review doc).
POSITION_GAIN = 0.7 # <------------------------------------------------------------------------------- was 0.2 initially
VELOCITY_GAIN = 1.0

# ---------------------------------------------------------------------------
# Muscle force-velocity relation (2026-10-13; see
# claude/vibration-exploit-tests.md and claude/hill-muscle-and-cap.md).
#
# Before this, a motor could deliver its full torque cap at ANY joint speed up
# to MAX_MOTOR_SPEED and then hit a hard velocity clamp. Real muscle follows
# Hill's (1938) force-velocity relation: force falls hyperbolically with
# shortening speed and reaches zero at the muscle's maximum shortening
# velocity, while a lengthening (braking, eccentric) muscle resists with MORE
# than its isometric force. Free full-speed torque let bang-bang
# high-frequency drives (vibration) work at full strength exactly where a
# real muscle is weakest.
#
# actuate_joint() now scales the force it hands to POSITION_CONTROL each step
# by hill_force_fraction(), evaluated at the joint's current angular speed
# relative to the direction the motor is about to push:
#   concentric (pushing the way the joint is moving):
#       F/F0 = (1 - u) / (1 + u / HILL_K),        u = speed / HILL_VMAX
#   eccentric (pushing against the motion, i.e. braking):
#       F/F0 = 1 + (HILL_ECC_MAX - 1) * u / (u + HILL_ECC_K)
# The control mode stays implicit POSITION_CONTROL; only the force ceiling
# changes, so none of the stability work in pybullet-architecture-review.md
# is undone. Static holding (speed 0) still gets the full cap, so the
# gravity-holding regression checks are unaffected.
#
# HILL_K = 0.25: Hill's a/F0, typically 0.15-0.4 across vertebrate muscle.
# HILL_VMAX: maximum joint angular shortening speed. Set equal to the
#   existing MAX_MOTOR_SPEED (6 rad/s), so the muscle's force reaches zero
#   exactly where the old hard clamp sat. For isometrically scaled limbs
#   (fibre length and moment arm both ~ size) angular Vmax is
#   size-independent, so a single constant is consistent with the size^3
#   torque law. maxJointVelocity stays as a backstop against
#   gravity/contact-driven speed, but the motor itself can no longer push
#   past it.
# HILL_ECC_MAX = 1.5, HILL_ECC_K = 0.05: eccentric force plateaus at
#   ~1.5x isometric, and its slope at zero speed is twice the concentric
#   slope (the usual Katz 1939 asymmetry).
HILL_ENABLED = True
HILL_K = 0.25
HILL_VMAX = 6.0
HILL_ECC_MAX = 1.5
HILL_ECC_K = 0.05


# ---------------------------------------------------------------------------
# Muscle activation dynamics (2026-10-18; see claude/muscle-activation.md).
#
# Real muscle force cannot change instantly: excitation-contraction coupling
# (calcium release and re-uptake) makes activation rise with a time constant
# tau_act and decay with a slower tau_deact (Zajac 1989; typical limb muscle
# ~10-30 ms rise, 30-60 ms decay; larger animals' muscles are slower).
# Before this, the motor's full force was available in either direction on
# every step, so it could flip from +cap to -cap within one 17 ms step --
# what let bang-bang high-frequency drives vibrate at full strength.
#
# Each motorized free joint is now crossed by an antagonistic muscle pair
# (+ and -). Per step (actuate_joint):
#   1. Excitation: the implicit POSITION_CONTROL servo toward the
#      controller's target angle (unchanged) is about to push in the sign of
#      its drive, POSITION_GAIN*(target - q)/dt - VELOCITY_GAIN*qdot. That
#      side's muscle is excited (e = 1) and the other is not (e = 0).
#   2. Activation: each muscle's activation follows its excitation with
#      first-order dynamics -- tau_act rising, tau_deact falling --
#      integrated exactly: a <- e + (a - e) * exp(-dt / tau).
#   3. Force: the servo's force ceiling is the pushing muscle's force minus
#      the opposing muscle's residual force, each Hill-scaled (above):
#          ceiling = cap * max(0, a_push * hill(push, qdot)
#                                  - a_opp * hill(-push, qdot))
#      so after a reversal the force has to wait for the old muscle to
#      relax (tau_deact) and the new one to activate (tau_act).
# The servo itself stays PyBullet's implicit POSITION_CONTROL (stable, solved
# with contacts, and the only motor PyBullet's joint limits hold against --
# a velocity or torque motor drove a +/-0.05 rad limit to 0.10-0.48 rad in a
# 2026-10-18 test). An explicit reflex PD feeding a torque was tried first
# and chattered at 30 Hz on light-parent/heavy-child joints.
#
# Time constants scale with the muscle's segment (the same min(parent,child)
# size the torque cap uses): tau = tau_ref * (size / REFERENCE_SIZE) ** 0.5,
# i.e. 30 / 60 ms at size 1, 21 / 42 ms at size 0.5 (genome floor), 67 / 134
# ms at size 5. Larger muscles are slower, as in real animals.
#
# MUSCLE_ACTIVATION_ENABLED = False restores the exact 2026-10-13 behaviour
# (POSITION_CONTROL with a Hill-scaled force ceiling, no activation).
MUSCLE_ACTIVATION_ENABLED = True
ACTIVATION_TAU_REF = 0.030
DEACTIVATION_TAU_REF = 0.060
ACTIVATION_SIZE_EXPONENT = 0.5


def muscle_time_constants(size):
    """(tau_act, tau_deact) in seconds for a muscle of the given segment size."""
    scale = (size / REFERENCE_SIZE) ** ACTIVATION_SIZE_EXPONENT
    return ACTIVATION_TAU_REF * scale, DEACTIVATION_TAU_REF * scale


def activation_step(activation, excitation, dt, tau_act, tau_deact):
    """Exact first-order step of activation toward excitation (rise with
    tau_act, decay with tau_deact)."""
    tau = tau_act if excitation > activation else tau_deact
    return excitation + (activation - excitation) * math.exp(-dt / tau)


def hill_force_fraction(push_direction, joint_velocity):
    """Fraction of the isometric torque cap a muscle can produce while the
    joint moves at `joint_velocity` (rad/s) and the motor pushes in
    `push_direction` (+1/-1; 0 = no preferred direction -> isometric)."""
    if not HILL_ENABLED or push_direction == 0:
        return 1.0
    shortening = push_direction * joint_velocity   # >0: moving the way it pushes
    u = abs(shortening) / HILL_VMAX
    if shortening >= 0.0:
        if u >= 1.0:
            return 0.0
        return (1.0 - u) / (1.0 + u / HILL_K)
    return 1.0 + (HILL_ECC_MAX - 1.0) * u / (u + HILL_ECC_K)

# Mechanism 6 ("floating" persists after the inverted-limit repair; see
# joint-explosion-investigation.md, 2026-09-13 continued): torque_cap_for_joint's
# size^3 muscle-force law is scaled off the CHILD body's size alone (see that
# function's docstring -- this was Mechanism 5's fix, and it is still correct
# as far as it goes). But a rigid two-body joint's *actual* dynamical
# response is governed by the REDUCED inertia of BOTH bodies about the pivot
# -- exactly like a classic two-body problem, 1/I_reduced = 1/I_parent +
# 1/I_child -- which is dominated by whichever side is lighter, not
# necessarily the child. Mechanism 5's fix handles a light CHILD correctly;
# it has no way to notice a light PARENT. Confirmed directly: a large child
# (e.g. size 6.4) jointed to a much smaller/lighter parent gets a torque_cap
# sized for the large child, but the parent -- not the child -- is what
# actually has to absorb the reaction torque, and its own tiny pivot inertia
# means even the slew-limiter's smallest first-allowed step (20% of
# torque_cap) is already far more than enough to send the joint's relative
# velocity straight to MAX_MOTOR_SPEED in a single 1/60s step (reproduced
# against real evolved-genome diagnostics: commanded_torque = 0.2*torque_cap
# at step 0, velocity_rad_s = +/-6.0 by step 1).
#
# NOTE (2026-09-13, same day, later): a first version of this fix bounded
# torque_cap against an ABSOLUTE target -- "N steps of sustained torque_cap
# to reach MAX_MOTOR_SPEED from rest," via a since-removed
# TORQUE_INERTIA_RAMP_STEPS constant, matching the slew limiter's own
# ~5-step ramp intent. That shipped, was verified against the regression
# suite and both reported "floating" genomes, and looked correct -- but a
# subsequent 500-generation run at gravity -10 came back with essentially
# all joint-driven movement gone (the fittest robots were 2 large segments
# locomoting by toppling over, not articulating). Root cause: inertia
# scales as size^5 while the biological torque law scales as size^3, so
# tying the safety cap to a FIXED absolute velocity/step target made the
# cap shrink far faster than the biological law for genuinely small (but
# perfectly well-MATCHED, non-mismatched) bodies -- e.g. two matched
# 0.1-radius spheres had torque_cap crushed by ~83% even though there was
# no torque/inertia mismatch between them at all; two matched 0.05-radius
# spheres, ~96%. That was an artifact of the absolute target, not a real
# fix requirement -- a joint with no size mismatch should be unaffected by
# Mechanism 6 regardless of how small both bodies happen to be. See
# the corrected, scale-invariant (ratio-based, not absolute-target-based)
# replacement that shipped as `_inertia_safety_multiplier`: dimensionless,
# left a matched pair's torque_cap completely untouched regardless of
# absolute size, and only reduced torque_cap as the parent became lighter
# relative to the child. That multiplier was itself later REMOVED (see
# torque_cap_for_joint's docstring below) once actuate_joint switched to
# native POSITION_CONTROL and testing showed it was no longer needed.


# motor reference
REFERENCE_SIZE = 1.0
REFERENCE_MOMENT_ARM = REFERENCE_SIZE

# NOTE (2026-09-14, toppling-dominance investigation, continued): the
# un-scaled line below ("meant to replicate the 0.4 from the legacy code")
# calibrated REFERENCE_MUSCLE_FORCE by reverse-matching legacy's fixed,
# size-INDEPENDENT motor-impulse budget (MOTOR_MAX_IMPULSE=0.4 -> 24 N*m for
# every joint regardless of body size) at one arbitrary reference size. That
# match is cosmetic, not physical: legacy's motor law and this sim's size^3
# biological law are different SHAPES of function (flat vs. cubic in size),
# so agreeing at a single point says nothing about whether either law
# actually supplies enough torque to do real mechanical work -- specifically,
# to hold or lift a limb against gravity, which is exactly what a
# ground-pushing/leg-lifting gait requires and what a passive topple never
# needs. Checked directly: a limb's own gravitational torque about its
# hinge (mass * g * moment_arm) scales as size^4 (mass ~ size^3, arm ~ size),
# one power of size steeper than the size^3 muscle-torque law -- so whatever
# ratio of available-to-required torque exists at one size gets WORSE for
# every larger size and BETTER for every smaller one, regardless of the
# absolute calibration chosen. With the un-scaled constant, that ratio at
# REFERENCE_SIZE=1.0 (the genome's own default/floor-adjacent size -- see
# multi_evodevo/subpart.py's size formula, clamped to [0.5, 10]) works out to
# roughly 0.29: a reference-size joint has under a third of the torque
# needed to even hold a same-size limb level against this sim's -10 gravity
# baseline, let alone actively lift one there from a hanging start. Verified
# empirically, not just algebraically: a synthetic reference-size joint
# commanded to hold ANY target requiring genuine lift against -10 gravity
# never converges under the un-scaled constant -- it saturates at max torque
# and perpetually oscillates instead of settling, at every tested size from
# 0.5 to 5.0 -- while a joint free to move in a gravity-NEUTRAL plane (a yaw
# swing about a vertical axis, which is what every case in
# regression_tests_actuation.py happens to test) converges fine, which is
# why this gap was never caught by that suite despite it already running at
# gravity=-10.0.
#
# MUSCLE_STRENGTH_SCALE recalibrates the absolute constant independently of
# legacy's unrelated fixed-impulse number, using a straightforward
# biomechanical criterion instead: a joint should be able to comfortably
# hold or lift a same-size limb through its full usable range against this
# sim's own gravity baseline, not just break even. 8.0 is the smallest
# round-number scale that empirically gives a fully-converging margin
# (tested against the worst-case fully-horizontal hold, the hardest case
# geometry produces) through about 2x REFERENCE_SIZE, while still leaving
# much larger bodies (roughly >2.3x REFERENCE_SIZE, where the ratio falls
# back below 1 -- 8x moves the break-even point from size 0.29 to size
# ~2.33) progressively torque-limited against gravity. That upper cutoff is
# deliberately kept, not engineered away: real animals show exactly this
# square-cube pattern (small/mid-sized creatures can hold and swing their
# limbs; very large ones increasingly can't), and it gives a biologically
# motivated reason for the largest evolved bodies to still favor toppling
# over articulation, rather than making every size unconditionally capable.
# JOINT_LIMIT_FORCE_STIFFNESS's 20x relationship to the active torque cap
# (see create_robot) is unaffected -- it is expressed as a multiple of
# _biological_torque_cap, so the passive limit-stop strength scales up
# automatically along with the active cap.
MUSCLE_STRENGTH_SCALE = 8.0
REFERENCE_MUSCLE_FORCE = MUSCLE_STRENGTH_SCALE * BASE_TORQUE_CONSTANT / REFERENCE_MOMENT_ARM

# spawn overlap handling
BODY_OVERLAP_TOLERANCE = 1e-4
SIBLING_MIN_GAP_FRACTION = 0.03   # clearance epsilon, as a fraction of the smaller radius in a pair
# Space between a jointed parent's surface (where the pivot sits) and its
# child's surface, as a fraction of the smaller radius -- read as joint
# space / ligament length. Needed because collision spheres are now full size
# (COLLISION_RADIUS_SCALE = 1.0): with the old 3% gap, any swing about a pivot
# on the parent's surface drives the child into the parent, so the geometric
# range-of-motion clamp would allow ~0 deg. 0.12 keeps roughly the old range
# (theta_max ~34 deg for equal sizes, ~26-30 deg for 4:1 / 2:1 size ratios).
JOINT_GAP_FRACTION = 0.12
SIBLING_OFFSET_STEP = 0.1        # how much the offset multiplier grows per retry
MAX_SIBLING_OFFSET_MULT = 3.0    # cap; beyond this the joint/subtree is pruned instead

# How a limb whose body would overlap an already-placed body is handled
# (2026-10-10; see claude/neuron-bias-tau-and-limbs.md):
#   "remove" -- (default) each child is placed only at its natural position
#               (joint gap from its parent's surface) and is checked against
#               EVERY body placed so far except its own parent; if it overlaps
#               any, that joint and its whole subtree are removed. Nothing is
#               pushed outward, so no limb ends up hanging off an invisible
#               stalk, and any overlapping blueprint is trimmed rather than
#               rejected outright.
#   "push_siblings" -- the pre-2026-10-10 behaviour: only siblings are
#               checked; a clashing child is pushed outward along its mount
#               direction in SIBLING_OFFSET_STEP increments up to
#               MAX_SIBLING_OFFSET_MULT before being removed, and overlaps
#               with non-siblings make create_robot reject the robot.
LIMB_OVERLAP_POLICY = "remove"

# diagnostics (see step()/_record_diagnostics): tolerances used only for
# flagging "at limit" / "in contact" in the log, not for any physics
JOINT_LIMIT_EPS = 1e-3          # rad; within this of lower/upper_limit counts as "at limit"
CONTACT_PENETRATION_EPS = 1e-6  # m; contact distances more negative than -this count as penetrating

# ---- passive pre-episode settle (see PyBulletWorld.settle) ----
# Implements the "start from a ~0-potential-energy position" fix discussed
# in claude/joint-explosion-investigation.md: rather than scoring a genome's
# evolved spawn pose directly (which can leave mass elevated -- see
# frame_raiser in blueprint.py -- and hands evolution a free, zero-cost
# gravity-driven displacement before the CTRNN ever acts), run a short,
# physics phase first (passive except for the posture hold described at
# SETTLE_HOLDS_POSTURE) and let the structure
# actually fall/settle under the same gravity and contact physics used
# everywhere else, before the scored episode -- and the CTRNN -- ever starts.
SETTLE_MAX_STEPS = 400                  # hard cap; ~1.3-2x the ~100-300 steps a
                                         # fall was observed to take empirically
SETTLE_LINEAR_VELOCITY_THRESHOLD = 0.02   # m/s; base linear speed below this counts as "at rest"
SETTLE_ANGULAR_VELOCITY_THRESHOLD = 0.02  # rad/s; base angular speed and every joint's own
                                           # angular velocity below this counts as "at rest"
SETTLE_STABLE_STEPS_REQUIRED = 30       # consecutive steps under threshold before
                                         # declaring the structure settled
# 2026-10-04 (claude/fixed-joints-and-posture.md): during settle(), motorized
# joints are driven to the controller's opening command and held there, so the
# one-time move from spawn angle 0 to that command (the "snap") happens BEFORE
# the origin is re-anchored instead of being scored. Read as the animal taking
# up its stance before a trial. False restores the fully passive settle.
SETTLE_HOLDS_POSTURE = True

# Collision-shape radius as a multiple of body size. Was 0.95 (a clearance
# margin that let jointed spheres swing without touching); restored to 1.0 on
# 2026-10-04 so contact -- and therefore touch sensing -- happens at a body's
# real surface. Joint clearance now comes from JOINT_GAP_FRACTION instead.
# Kept as a named constant because the geometric range-of-motion clamp below
# must reason about the same radii pybullet actually collides.
COLLISION_RADIUS_SCALE = 1.0  # collision spheres match true body size (was 0.95)

# a joint whose geometrically-safe swing (see _max_safe_swing_angle) comes
# out smaller than this (radians) is treated as unable to articulate at all
# and is locked at its rest angle rather than left free to explode; this
# should only ever trigger in pathological blueprints, since spawn placement
# already guarantees clearance at the joint's rest angle (theta=0).
MIN_USABLE_SWING_RAD = 1e-3



class BodyPart: ###
    """
    Represents a rigid body (sphere) in the simulation
    Properties include the sphere's ID, position (x,y,z), and size (radius)
    """
    def __init__(self, id, x, y, z, size):
        self.id = id
        self.x = x
        self.y = y
        self.z = z
        self.size = size

class JointPart: ###
    """
    Represents a hinge constraint between two bodies
    Properties include the joint's ID, connecting bodies, 
    and constraint parameters (location, flexion limits, associated motor)
    """
    def __init__(self, id, base_body, other_body, px, py, pz, 
                 ax, ay, az, lower_limit, upper_limit, motor):
        self.id = id
        self.base_body = base_body
        self.other_body = other_body
        self.px = px
        self.py = py
        self.pz = pz
        self.ax = ax
        self.ay = ay
        self.az = az
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self.motor = motor

        # Set by _resolve_body_placements_and_prune's geometric range-of-motion
        # clamp (see _max_safe_swing_angle) only when the evolved
        # lower_limit/upper_limit above had to be narrowed to keep this
        # joint's child sphere from swinging back into its parent. None
        # means "not clamped" -- lower_limit/upper_limit above are exactly
        # what was evolved.
        self.geometric_theta_max = None
        self.evolved_lower_limit = None
        self.evolved_upper_limit = None

        # Set by _resolve_body_placements_and_prune if the RAW evolved
        # lower_limit/upper_limit above arrived inverted (lower > upper) --
        # see the "validate/repair the evolved range itself" comment there.
        # False for a normal, correctly-ordered evolved range.
        self.genome_limits_were_inverted = False

        # Genome-rigid joint (2026-10-04, claude/fixed-joints-and-posture.md):
        # development encodes a rigid joint as lower_limit == upper_limit
        # (the 'free' gene itself is not exported). Such joints are built as
        # p.JOINT_FIXED, pre-rotated to fixed_angle = the evolved lock angle
        # clamped into the geometrically safe swing [-theta_max, theta_max].
        # fixed_angle_fell_back is True if that pose overlapped another body
        # and the joint was fixed at its spawn angle (0) instead.
        self.is_rigid = False
        self.fixed_angle = 0.0
        self.fixed_angle_fell_back = False

        # Raw geometry breadcrumb from the range-of-motion clamp computation
        # (see _max_safe_swing_angle / the clamp block in
        # _resolve_body_placements_and_prune), recorded for EVERY joint that
        # reaches that computation -- regardless of whether the clamp
        # actually narrowed anything. Unlike geometric_theta_max (only set
        # when clamping fires), these let a logged range like the exact
        # (-0.0, -0.0) seen in joint-explosion-investigation.md's "Open
        # question" be told apart directly: a genuinely evolved zero-width
        # range (these breadcrumbs present with clamp_diag_theta_max > 0 and
        # evolved_lower_limit still None, i.e. the clamp never had to touch
        # anything) versus an actual clamp edge case (evolved_lower_limit
        # set) versus this joint never reaching the clamp computation at all
        # (breadcrumbs stay None).
        self.clamp_diag_parent_radius = None
        self.clamp_diag_child_radius = None
        self.clamp_diag_axis_dot_mount = None  # None when the hinge axis was zero-length
        self.clamp_diag_theta_max = None

        # Pivot-to-child-COM distance ("r_off" in _resolve_body_placements_
        # and_prune / _max_safe_swing_angle), recorded alongside the other
        # clamp_diag_* breadcrumbs above. Originally used by
        # torque_cap_for_joint's Mechanism-6 reduced-inertia safety
        # multiplier (since removed -- see torque_cap_for_joint's docstring
        # -- as unnecessary once actuate_joint switched to native
        # POSITION_CONTROL); kept as a diagnostic breadcrumb in case a
        # similar per-joint pivot-inertia computation is useful again.
        self.clamp_diag_child_pivot_offset = None

class SensorPart: ###
    """
    Represents a touch sensor attached to a body
    Properties include the sensor's ID, associated body, and relative position (x,y,z)
    """
    def __init__(self, id, body_id, x, y, z):
        self.id = id
        self.body_id = body_id
        self.x = x
        self.y = y
        self.z = z


class InvalidBodyPlanError(ValueError):
    """Raised when an evolved blueprint begins with intersecting spheres."""


def _biological_torque_cap(size):
    """Plain size^3 biological muscle-force law (muscle force ~ size^2 via
    cross-sectional area, moment arm ~ size). This is torque_cap_for_joint's
    entire ACTIVE motor torque cap (no further safety adjustment -- see that
    function's docstring for the now-removed Mechanism-6 multiplier this
    once fed into), and is also reused to size the joint's PASSIVE
    limit-stop strength (see JOINT_LIMIT_FORCE_STIFFNESS / create_robot's
    changeDynamics call) -- a ligament/bone-on-bone ROM stop is a passive,
    structural property of the limb, sized off the same underlying law
    rather than an unrelated constant.
    """
    scale = size / REFERENCE_SIZE
    muscle_force = REFERENCE_MUSCLE_FORCE * (scale ** 2)
    moment_arm = REFERENCE_MOMENT_ARM * scale
    return muscle_force * moment_arm


def _clamp_range_to_safe_swing(lower, upper, theta_max):
    """Fit an evolved [lower, upper] joint range inside the geometrically
    safe swing window [-theta_max, theta_max], preserving as much of its
    width as possible instead of clamping each endpoint independently.

    Mechanism 7 (see joint-explosion-investigation.md, 2026-09-13
    continued): the original implementation here was
    `clamped_lower = min(max(lower, -theta_max), theta_max)` and the same
    for `upper`, clamping each endpoint on its own. That is correct and
    width-preserving whenever the evolved range already overlaps the safe
    window -- but when the evolved [lower, upper] lies ENTIRELY on one
    side of it (both endpoints above theta_max, or both below -theta_max --
    an entirely plausible mutation outcome, and confirmed directly against
    real evolved-genome diagnostics to actually occur), both endpoints
    clamp to the SAME boundary value, collapsing the range to a single
    point. `step()`'s own target clamp
    (`max(min(motor_command, upper), lower)`) then discards the ANN's
    output completely whenever `lower == upper`, for exactly the same
    reason an inverted range does (see the "validate/repair" comment
    above) -- the joint is driven toward one fixed, constant angle every
    step, forever, with any apparent motion coming only from PyBullet's
    compliant (not perfectly rigid) joint-limit enforcement being pushed
    around by external forces (contacts, a toppling body), not from the
    ANN. This reads exactly like "motors can't move the robot," and was
    confirmed to be the actual mechanism behind a real report of that
    symptom: two out of three joints in the reported genome had
    `lower_limit == upper_limit` to full float precision, at values
    matching plausible `theta_max` outputs for this sim's scale, not a
    single evolved zero-width range appearing on every joint by chance.

    This instead SHIFTS the interval to fit within the safe window when
    the evolved range lies entirely on one side, preserving up to its
    full original width (clipped to the window's own width, `2*theta_max`,
    when the evolved range is wider than what's geometrically safe at
    all): pushed flush against `+theta_max` if the evolved range was
    entirely above it, flush against `-theta_max` if entirely below.
    When the evolved range already overlaps the window (the common,
    already-correct case), this reduces to the original per-endpoint
    clamp exactly. Never returns a range wider than `2*theta_max` or
    outside `[-theta_max, theta_max]`, so Mechanism 1's self-collision
    safety guarantee is unaffected -- only which *sub-interval* of the
    safe window is kept when the evolved range doesn't fit changes.
    """
    if lower > upper:
        lower, upper = upper, lower  # defensive; callers already repair this

    width = min(upper - lower, 2.0 * theta_max)

    if lower >= theta_max:
        # Evolved range entirely at/above the safe window: push flush
        # against the upper safe boundary instead of collapsing to it.
        new_upper = theta_max
        new_lower = theta_max - width
    elif upper <= -theta_max:
        # Evolved range entirely at/below the safe window: push flush
        # against the lower safe boundary instead of collapsing to it.
        new_lower = -theta_max
        new_upper = -theta_max + width
    else:
        # Already overlaps the safe window -- independent per-endpoint
        # clamping is correct and width-preserving here.
        new_lower = max(lower, -theta_max)
        new_upper = min(upper, theta_max)

    return new_lower, new_upper


def _max_safe_swing_angle(parent_radius, child_pivot_offset, axis_dot_mount, safe_distance):
    """
    Largest symmetric hinge swing |theta| (radians, measured from the
    child's spawn/rest pose) that keeps a child sphere's *center* at least
    `safe_distance` away from the parent sphere's center for every angle in
    [-theta, theta] -- i.e. the largest range of motion that cannot swing
    the child back into its own parent.

    Geometry: the pivot sits on the parent's surface, `parent_radius` from
    the parent's center, along the parent->child mount direction. The child
    sits `child_pivot_offset` from that pivot, initially aligned with the
    same mount direction (theta=0). Rotating the hinge by theta about its
    axis moves the child's center along a circle (or, if the axis isn't
    perpendicular to the mount direction, a smaller circle / cone) centered
    on the pivot. Via Rodrigues' rotation formula, the squared distance from
    the parent's center works out to:

        |C(theta) - P|^2 = d_p^2 + r_off^2 + 2*d_p*r_off*[cos(theta)*(1-c^2) + c^2]

    where d_p = parent_radius, r_off = child_pivot_offset, and
    c = axis_dot_mount = cos(angle between the hinge axis and the mount
    direction). The bracketed term is symmetric in theta and monotonically
    non-increasing in |theta| over [0, pi] (its derivative is
    -sin(theta)*(1-c^2), which is <= 0 there), so solving for where the
    distance first drops to `safe_distance` gives a single, well-defined
    maximum safe |theta|.

    Special case: if the axis is (anti)parallel to the mount direction
    (c^2 == 1), rotating about it never moves the child relative to the
    parent at all -- the child just spins in place -- so any angle is safe
    and this returns pi.
    """
    d_p = parent_radius
    r_off = child_pivot_offset

    if d_p <= 0.0 or r_off <= 0.0:
        return math.pi

    c2 = axis_dot_mount * axis_dot_mount
    denom = 1.0 - c2

    if denom < 1e-9:
        return math.pi

    numerator = (safe_distance ** 2 - d_p ** 2 - r_off ** 2) / (2.0 * d_p * r_off)
    cos_theta_max = (numerator - c2) / denom
    cos_theta_max = max(-1.0, min(1.0, cos_theta_max))
    return math.acos(cos_theta_max)



# ---- A class that defines part contact ----
# originally from - NoiseWorld.cpp
def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return (v / n).tolist() if n > 0 else [0.0, 0.0, 1.0]


class ContactCallback:
    """Manages collision detection and touch tracking"""
    def __init__(self):
        self.body_touches = {}
        self.touches_point = {}
        # Every contact point this step, per (body, link): list of
        # (world_point_on_that_link, contact_distance). touches_point above
        # keeps only the LAST point seen per link (later contacts overwrite
        # earlier ones), so touch sensing reads this list instead.
        self.contact_points = {}

    def check_collisions(self, physics_client):
        """Check all collisions and update body_touches"""
        contacts = (p.getContactPoints(physicsClientId = physics_client))
        
        # reset all contacts
        self.contact_points = {}
        for body_id in self.body_touches:
            self.body_touches[body_id] = 0
            self.touches_point[body_id] = np.array([0.0, 0.0, 0.0])
        
        # process current contacts
        for contact in contacts:

            # finding the bodies and links that are contacting + the position on each body that is beng contacted
            body_id_a = contact[1]
            body_id_b = contact[2]
            link_index_a = contact[3]
            link_index_b = contact[4]
            contact_point_a = np.array(contact[5]) 
            contact_point_b = np.array(contact[6])
            contact_distance = float(contact[8])
            self.contact_points.setdefault((body_id_a, link_index_a), []).append(
                (contact_point_a, contact_distance))
            self.contact_points.setdefault((body_id_b, link_index_b), []).append(
                (contact_point_b, contact_distance))
            
            # map tracking directly to unique (body, link) configurations <--------------------- TODO:
            self.body_touches[(body_id_a, link_index_a)] = 1
            self.touches_point[(body_id_a, link_index_a)] = contact_point_a
            
            self.body_touches[(body_id_b, link_index_b)] = 1
            self.touches_point[(body_id_b, link_index_b)] = contact_point_b




class PyBulletWorld:
    """
    A class that defines the world using the previously defined bodies and collision properties
    """
    
    def __init__(self, gravity=-9.81, dt=DT, headless=True, diagnostics_path=None,
                 noise_seed=None):
        """
        Initialize PyBullet world using gravity, timestep rate, and mode (GUI vs. headless)

        diagnostics_path: if given, per-step/per-joint diagnostics (commanded
        torque, joint-limit state, parent-link self-contact penetration, base
        speed) are written to this CSV path -- see _record_diagnostics().
        Left as None, no diagnostics file is written and step() behaves as
        before (minus the old raw print of last_joint_states).
        """
        # Connect to PyBullet (GUI or DIRECT mode... we need headless for most cases)
        # Most information taken from: https://docs.google.com/document/d/10sXEhzFRSnvFcl3XxNGhnD4N2SedqwdAvK3dsihxVUA/edit?tab=t.0
        if headless:
            self.client = p.connect(p.DIRECT)
        else:
            self.client = p.connect(p.GUI)

        # setting the physics solver to more iterations to solve competing constraints moree easily
        # useSplitImpulse separates penetration-recovery velocity from real
        # contact-response velocity so a corrected-for penetration can't
        # leak into the body's actual reported velocity/momentum -- a cheap,
        # standard solver safety net (still open item from the "floating"
        # investigation, joint-explosion-investigation.md, 2026-09-13) that
        # doesn't fix any specific mechanism found so far on its own, but
        # removes one more way a contact-resolution correction could inject
        # spurious velocity into the system.
        p.setPhysicsEngineParameter(
            numSolverIterations=100, useSplitImpulse=1, physicsClientId=self.client
        )

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        
        # world parameters (gravity, timesteps, etc.)
        p.setGravity(0, 0, gravity, physicsClientId=self.client)
        self.gravity = gravity

        p.setTimeStep(dt, physicsClientId=self.client)
        self.dt = dt
        self.time_step = 0
        
        # setting the bounds of the 3D world
        self.world_aabb_min = [-10000, -10000, -10000]
        self.world_aabb_max = [10000, 10000, 10000]
        
        # setting up dictionaries to tie part ids with their Pybullet ids # TODO: Has now been fricken made superfluous
        self.bodies = {} 
        self.bodies_by_id = {}
        self.joints = {}  
        # setting up the lists of all physical robot structures
        self.body_parts = []  
        self.joint_parts = [] 
        self.sensors = []  
        
        # setting upcollision detection using the previously defined ContactCallback class
        self.contact_callback = ContactCallback()
        
        # setting up ANN matrices
        self.weights_s2n = []  # sensor to neuron
        self.weights_n2n = []  # neuron to neuron
        self.weights_s2j = []  # sensor to joint
        self.weights_n2j = []  # neuron to joint

        # Per-neuron CTRNN parameters (index = neuron row/column in the ANN
        # matrices). Empty -> global defaults; see NEURON_TAU_MIN_STEPS.
        self.neuron_bias = []
        self.neuron_tau = []
        
        # setting up ANN outputs
        self.sensor_touches = []
        # raw contact-in-field state per sensor and the phasic-mode memory
        # (see detect_sensor_touches / prime_sensors)
        self.sensor_contact_state = []
        self._sensor_prev_contact = None
        self._sensor_pulse_left = []
        self.output_s2n = []
        self.output_n2n = []
        self.output_s2j = []
        self.output_n2j = []

        # Persistent CTRNN neuron state (see NEURON_TIME_CONSTANT above and
        # _update_ctrnn_neurons below). Lazily sized to the genome's actual
        # neuron count on first use in step(). A fresh PyBulletWorld is
        # created per genome evaluation, so starting this at [] here is
        # already the correct per-episode reset -- no separate reset hook
        # is needed.
        self.neuron_state = []

        # Neural noise generator (see NEURON_NOISE_SD). noise_seed is the
        # agent's per-evaluation seed from multi_evodevo; without one, seed 0
        # is used so standalone runs are still reproducible.
        self.noise_seed = 0 if noise_seed is None else int(noise_seed)
        self.noise_seed_given = noise_seed is not None
        self._noise_rng = np.random.default_rng(
            np.random.SeedSequence([self.noise_seed, NOISE_STREAM_ID])
        )

        # These are updated every step after physics has run.  Keeping the
        # measured state separate from the requested target makes it possible
        # to tell a silent ANN from a motor/constraint that is not moving.
        self.last_motor_targets = {}
        self.last_motor_commands = {}
        self.last_target_velocities = {}
        self.last_torque_caps = {}
        # per-joint Hill force fraction applied on the last actuate_joint call
        self.last_hill_fraction = {}
        # Muscle activation model (see MUSCLE_ACTIVATION_ENABLED): per pybullet
        # joint index, reflex/time-constant parameters (filled in create_robot)
        # and the (+, -) muscle activations, carried across steps.
        self.muscle_params = {}
        self.muscle_activation = {}
        self.last_muscle_torque = {}
        self.last_joint_states = {}
        self.robot_id = None

        # link_parent_index[i] = pybullet link index of link i's parent, or
        # -1 if link i's parent is the base. Filled in by create_robot();
        # used by _record_diagnostics() to identify parent/child self-contacts.
        self.link_parent_index = []

        # Horizontal reference point that save_position() measures distance
        # from. Defaults to the world origin (0, 0) -- unchanged, backward-
        # compatible behavior for any caller that never calls settle().
        # settle() re-anchors this to wherever the robot actually comes to
        # rest, so the scored episode's fitness reflects displacement from
        # its *settled* starting point, not from world (0, 0) -- otherwise
        # any horizontal drift during settling (a lopsided structure tipping
        # as it falls) would still be banked for free. See
        # claude/joint-explosion-investigation.md, "0-potential-energy
        # start" discussion.
        self.origin_x = 0.0
        self.origin_y = 0.0

        # ---- diagnostics (optional CSV log; see _record_diagnostics) ----
        self.diagnostics_path = diagnostics_path
        self._diag_file = None
        self._diag_writer = None
        if self.diagnostics_path is not None:
            self._diag_file = open(self.diagnostics_path, 'w', newline='')
            self._diag_writer = csv.writer(self._diag_file)
            self._diag_writer.writerow([
                "step", "joint_id", "pybullet_idx",
                "position_rad", "velocity_rad_s", "applied_torque",
                "target_angle_rad", "torque_cap", "torque_saturated",
                "lower_limit", "upper_limit", "at_lower_limit", "at_upper_limit",
                "genome_limits_were_inverted",
                "parent_contact_penetration_m", "max_self_contact_penetration_m",
                "ground_contact_penetration_m", "max_ground_contact_penetration_m",
                "base_z", "base_linear_speed", "base_angular_speed",
                "neuron_state_rms", "neuron_state_max_abs",
                "phase",
                "sensors_in_contact", "sensor_outputs_on",
                "joint_type", "fixed_angle_rad",
            ])

        # creating a ground plane (defined in the following function)
        self.create_ground()



    # ---- Creating world objects ----
    def create_ground(self): ###
        """
        Create static ground plane at y = 0
        """
        # sets up the plane shape
        ground_shape = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.client)
        
        # creates the ground body (static and massless)
        ground_body = p.createMultiBody(
            baseMass = 0,
            baseCollisionShapeIndex = ground_shape,
            basePosition = [0, 0, 0],  # trying this for now since the bodies keep spawning below it
            physicsClientId = self.client
        )

        # setting up the collision group
        p.setCollisionFilterGroupMask(ground_body, -1, collisionFilterGroup=1, collisionFilterMask=3, physicsClientId=self.client)

        # sets the ground id and contact tracking for the ground body
        self.ground_id = ground_body
        self.contact_callback.body_touches[ground_body] = 0
        self.contact_callback.touches_point[ground_body] = np.array([0.0, 0.0, 0.0])
    

    # ---------- Overlap handling ---------
    @staticmethod
    def _initial_body_overlaps(body_blueprints):
        """Return initially intersecting sphere pairs from a body blueprint."""
        overlaps = []
        for index, body_a in enumerate(body_blueprints):
            center_a = np.array([body_a.x, body_a.y, body_a.z])
            for body_b in body_blueprints[index + 1:]:
                center_b = np.array([body_b.x, body_b.y, body_b.z])
                penetration = body_a.size + body_b.size - np.linalg.norm(center_a - center_b)
                if penetration > BODY_OVERLAP_TOLERANCE:
                    overlaps.append((body_a.id, body_b.id, penetration))
        return overlaps

    @staticmethod
    def _spheres_overlap(center_a, radius_a, center_b, radius_b):
        """True if two spheres interpenetrate by more than BODY_OVERLAP_TOLERANCE."""
        distance = np.linalg.norm(np.asarray(center_a) - np.asarray(center_b))
        penetration = (radius_a + radius_b) - distance
        return penetration > BODY_OVERLAP_TOLERANCE

    @staticmethod
    def _resolve_body_placements_and_prune(body_blueprints, joint_blueprints):
        # retrive the full body map
        body_map = {b.id: b for b in body_blueprints}

        # saving the initial positions post-spawn
        original_positions = {
            b.id: np.array([b.x, b.y, b.z], dtype=float) for b in body_blueprints
        }

        # get a list of joints for every base body
        adjacency_list = {b.id: [] for b in body_blueprints}
        for joint in joint_blueprints:
            if joint.base_body in adjacency_list:
                adjacency_list[joint.base_body].append(joint)

        # find the base body and its branches
        child_ids = {joint.other_body for joint in joint_blueprints}
        base_blueprint = next(
            (b for b in body_blueprints if b.id not in child_ids),
            body_blueprints[0],
        )

        # visited holds every body with a final valid position 
        # (anything added to it gets built for simulation)
        visited = {base_blueprint.id: original_positions[base_blueprint.id]}
        pruned_joint_ids = set()
        pruned_details = []

        # make a queue starting with the base body (traversing from base to children)
        queue = deque([base_blueprint.id])
        while queue:
            # each body withdrawn is a parent, investigate every attached joint for children
            parent_id = queue.popleft()
            parent_blueprint = body_map[parent_id]
            parent_center = visited[parent_id]
            parent_radius = parent_blueprint.size

            # [(center, radius), ...] for this parent's children so far
            placed_siblings = []  

            # loop through children
            for joint in adjacency_list[parent_id]:
                child_id = joint.other_body
                if child_id in visited or child_id not in body_map:
                    continue
 
                child_blueprint = body_map[child_id]
                child_radius = child_blueprint.size
 
                mount_dir = original_positions[child_id] - original_positions[parent_id]
                norm = np.linalg.norm(mount_dir)
                if norm < 1e-9:
                    # Degenerate blueprint (child originally coincides with
                    # parent) -- fall back to the joint's own axis so we at
                    # least get *a* consistent direction instead of
                    # dividing by zero.
                    fallback = np.array([joint.ax, joint.ay, joint.az], dtype=float)
                    if np.linalg.norm(fallback) < 1e-9:
                        fallback = np.array([0.0, 0.0, 1.0])
                    mount_dir = fallback / np.linalg.norm(fallback)
                    print(
                        f"WARNING: body {child_id} originally coincided with "
                        f"parent {parent_id}; falling back to joint axis for "
                        "mount direction."
                    )
                else:
                    mount_dir = mount_dir / norm

                # determiniing needed offset for overlapping joints based on parent/child radii
                gap = SIBLING_MIN_GAP_FRACTION * min(parent_radius, child_radius)
                joint_gap = JOINT_GAP_FRACTION * min(parent_radius, child_radius)
                base_distance = parent_radius + child_radius + joint_gap
 
                if LIMB_OVERLAP_POLICY == "remove":
                    obstacles = [(visited[other_id], body_map[other_id].size)
                                 for other_id in visited if other_id != parent_id]
                    max_offset_mult = 1.0
                elif LIMB_OVERLAP_POLICY == "push_siblings":
                    obstacles = placed_siblings
                    max_offset_mult = MAX_SIBLING_OFFSET_MULT
                else:
                    raise ValueError(f"unknown LIMB_OVERLAP_POLICY {LIMB_OVERLAP_POLICY!r}")

                offset_mult = 1.0
                accepted_center = None
                while offset_mult <= max_offset_mult + 1e-9:
                    candidate_center = parent_center + mount_dir * base_distance * offset_mult
                    if all(
                        not PyBulletWorld._spheres_overlap(
                            candidate_center, child_radius, obs_center, obs_radius
                        )
                        for obs_center, obs_radius in obstacles
                    ):
                        accepted_center = candidate_center
                        break
                    offset_mult += SIBLING_OFFSET_STEP
 
                if accepted_center is None:
                    # Could not clear its siblings within the cap, so prune just this joint
                    # (since we loop over children for each parent, children are pruned to...
                    # I am realizing this sounds terrible out of context lol)
                    pruned_joint_ids.add(joint.id)
                    pruned_details.append({
                        "joint_id": joint.id,
                        "parent_id": parent_id,
                        "child_id": child_id,
                        "reason": ("overlaps an already-placed body"
                                   if LIMB_OVERLAP_POLICY == "remove"
                                   else "sibling overlap exceeded max offset"),
                    })
                    continue
 
                # ccepted: commit the new position, move the joint's pivot
                # to sit on the parent's surface along that same (unchanged)
                # mount direction, and keep walking.
                child_blueprint.x, child_blueprint.y, child_blueprint.z = accepted_center.tolist()
                pivot = parent_center + mount_dir * parent_radius
                joint.px, joint.py, joint.pz = pivot.tolist()

                # ---- geometric range-of-motion clamp ----
                # Nothing above checks whether *rotating* this hinge through
                # its evolved [lower_limit, upper_limit] would swing the
                # child sphere back into its own parent -- only that the
                # spawn pose (theta=0) is clear. Clamp the usable range to
                # the largest swing that provably keeps the child's collision
                # sphere clear of the parent's at every angle in range (see
                # _max_safe_swing_angle for the derivation). This is what
                # prevents PyBullet's rigid multibody joint from ever having
                # to resolve a deep self-penetration with a single-step
                # correction -- the mechanism identified in
                # joint-explosion-investigation.md as the most likely direct
                # cause of low-segment robots "exploding."
                axis_vec = np.array([joint.ax, joint.ay, joint.az], dtype=float)
                axis_norm = np.linalg.norm(axis_vec)
                r_off = float(np.linalg.norm(accepted_center - pivot))
                safe_distance = COLLISION_RADIUS_SCALE * (parent_radius + child_radius) + gap

                if axis_norm < 1e-9:
                    # Zero-length hinge axis; create_robot() rejects this
                    # blueprint outright later with a clear error, so don't
                    # guess a direction here -- just leave the range alone.
                    theta_max = math.pi
                    cos_axis_mount = None
                else:
                    axis_unit = axis_vec / axis_norm
                    cos_axis_mount = float(np.dot(axis_unit, mount_dir))
                    theta_max = _max_safe_swing_angle(
                        parent_radius, r_off, cos_axis_mount, safe_distance
                    )

                # Diagnostic breadcrumb (see JointPart.__init__): recorded
                # unconditionally, for every joint that reaches this point,
                # so a future "why is this range (0,0)" question is directly
                # readable from the log instead of requiring reverse
                # engineering (see joint-explosion-investigation.md's "Open
                # question", 2026-09-13).
                joint.clamp_diag_parent_radius = parent_radius
                joint.clamp_diag_child_radius = child_radius
                joint.clamp_diag_axis_dot_mount = cos_axis_mount
                joint.clamp_diag_theta_max = theta_max
                joint.clamp_diag_child_pivot_offset = r_off

                # ---- validate/repair the evolved range itself ----
                # Nothing in the blueprint loader (main.py) or anywhere else
                # checks that lower_limit <= upper_limit. Mutation perturbs
                # the two bounds independently, so an evolved genome can
                # (and, per a real 80-generation "floating" run, does)
                # produce lower_limit > upper_limit. That inversion is not a
                # harmless no-op: PyBullet's own changeDynamics convention
                # treats an inverted (lower > upper) pair as "unbounded" (it
                # is literally how PyBullet marks a joint as having no
                # limit -- see getJointInfo on a freshly created joint), and
                # separately, step()'s own per-frame target clamp
                # `max(min(motor_command, upper), lower)` *degenerates* when
                # lower > upper: min(x, upper) is always <= upper < lower,
                # so max(..., lower) always returns exactly `lower` --
                # meaning the ANN's actual output is silently thrown away
                # and this joint is driven toward the SAME fixed angle every
                # single step, forever, regardless of what the network
                # computes. Reproduced directly against this codebase (see
                # joint-explosion-investigation.md, "floating" investigation,
                # 2026-09-13): with an inverted range straight from a real
                # evolved genome, the joint never receives an ANN-driven
                # command again and instead chases a permanently-wrong,
                # constant target -- unable to ever settle the way a
                # correctly-bounded joint does, which reads exactly like the
                # non-stop "shaking"/floating that was reported. Repair it
                # here, at the single choke point every joint blueprint
                # passes through, by treating the two evolved numbers as an
                # *interval* regardless of which arrived first: sort them
                # rather than discarding either, so the genome's own
                # (otherwise valid) range keeps mutating and recombining
                # normally instead of this joint being silently bricked.
                joint.is_rigid = float(joint.lower_limit) == float(joint.upper_limit)
                joint.genome_limits_were_inverted = joint.lower_limit > joint.upper_limit
                if joint.genome_limits_were_inverted:
                    joint.lower_limit, joint.upper_limit = joint.upper_limit, joint.lower_limit
                    print(
                        f"WARNING: joint {joint.id} (parent {parent_id} -> "
                        f"child {child_id}) had an inverted evolved range "
                        f"(lower={joint.upper_limit:.4f} > upper="
                        f"{joint.lower_limit:.4f} before repair) -- sorted "
                        f"into [{joint.lower_limit:.4f}, {joint.upper_limit:.4f}]. "
                        f"Left unrepaired, this joint would ignore its ANN "
                        f"input entirely (see the comment above this print)."
                    )

                original_lower, original_upper = joint.lower_limit, joint.upper_limit
                clamped_lower, clamped_upper = _clamp_range_to_safe_swing(
                    original_lower, original_upper, theta_max
                )

                if (clamped_lower, clamped_upper) != (original_lower, original_upper):
                    # Keep the evolved values around for debugging/analysis
                    # (see the joint-mapping debug print at the end of
                    # create_robot) without losing them outright.
                    joint.geometric_theta_max = theta_max
                    joint.evolved_lower_limit = original_lower
                    joint.evolved_upper_limit = original_upper
                    joint.lower_limit = clamped_lower
                    joint.upper_limit = clamped_upper
                    if theta_max < MIN_USABLE_SWING_RAD:
                        print(
                            f"WARNING: joint {joint.id} (parent {parent_id} -> "
                            f"child {child_id}) has essentially no geometrically "
                            f"safe range of motion (theta_max={theta_max:.4f} rad "
                            f"given parent_radius={parent_radius:.3f}, "
                            f"child_radius={child_radius:.3f}); it will sit "
                            f"effectively locked near its rest angle instead of "
                            f"its evolved range [{original_lower:.3f}, "
                            f"{original_upper:.3f}]."
                        )

                if joint.is_rigid:
                    # zero-width range: the clamp above maps the lock angle L
                    # to clamp(L, -theta_max, theta_max), the same angle the
                    # old motor "snap" drove toward
                    joint.fixed_angle = float(joint.lower_limit)

                visited[child_id] = accepted_center
                placed_siblings.append((accepted_center, child_radius))
                queue.append(child_id)

        # return the pruned list
        final_body_blueprints = [b for b in body_blueprints if b.id in visited]
        final_joint_blueprints = [
            j for j in joint_blueprints
            if j.base_body in visited and j.other_body in visited and j.id not in pruned_joint_ids
        ]
        report = {
            "pruned_joint_count": len(pruned_joint_ids),
            "pruned_body_count": len(body_blueprints) - len(final_body_blueprints),
            "pruned_details": pruned_details,
        }
        return final_body_blueprints, final_joint_blueprints, report

    

    def create_robot(self, body_blueprints, joint_blueprints, sensor_blueprints=[]):
        """
        Assembles a single robot structure out of individual 
        body and joint blueprints using reduced-coordinate multibodies.
        """

        # ----------- The base body ------------

        # end if there is no base
        if not body_blueprints:
            return None
        
        # trying something new here... graph tree
        # making a dict of body id's which have values of each body + a similar dict which uses empty lists as the value
        body_map = {b.id: b for b in body_blueprints}
        if len(body_map) != len(body_blueprints):
            raise ValueError("Body blueprint IDs must be unique")


        # ----------- Overlaps -----------

        # overlap handling (initial use of _initial_body_overlaps)
        body_blueprints, joint_blueprints, sibling_report = (
            self._resolve_body_placements_and_prune(body_blueprints, joint_blueprints)
        )
        # >>> debugging check
        '''
        if sibling_report["pruned_joint_count"]:
            print(
                f"INFO: pruned {sibling_report['pruned_joint_count']} joint(s) / "
                f"subtree(s) ({sibling_report['pruned_body_count']} body part(s)) "
                "due to unresolved sibling overlap:"
            )
            for detail in sibling_report["pruned_details"]:
                print(
                    f"       joint {detail['joint_id']}: "
                    f"parent {detail['parent_id']} -> child {detail['child_id']} "
                    f"({detail['reason']})"
                )
        '''
 
        # deal with parts (sensors) that were eliminated
        kept_body_ids = {b.id for b in body_blueprints}
        sensor_blueprints = [s for s in sensor_blueprints if s.body_id in kept_body_ids]
 
        if not body_blueprints:
            return None
 
        body_map = {b.id: b for b in body_blueprints}
        self.bodies_by_id = body_map


        # overlap handling (elimination of residual overlaps)
        overlaps = self._initial_body_overlaps(body_blueprints)
        if overlaps:
            preview = ", ".join(
                f"{body_a}/{body_b} ({penetration:.4f})"
                for body_a, body_b, penetration in overlaps[:5]
            )
            remaining = "" if len(overlaps) <= 5 else f"; +{len(overlaps) - 5} more"
            raise InvalidBodyPlanError(
                "Rejected body blueprint with intersecting spheres: "
                f"{preview}{remaining}"
            )


        blueprint_joint_index_by_id = {joint.id: index for index, joint in enumerate(joint_blueprints)}
        if len(blueprint_joint_index_by_id) != len(joint_blueprints):
            raise ValueError("Joint blueprint IDs must be unique")
        adjacency_list = {b.id: [] for b in body_blueprints}

        # if a base body is in the adjacency list, add the attached joint to the dict value list
        for joint in joint_blueprints:
            if joint.base_body in adjacency_list:
                adjacency_list[joint.base_body].append(joint)


        # map out all children to find the root
        child_ids = {joint.other_body for joint in joint_blueprints}
        # find at least one body that is never a child
        base_blueprint = None
        for b in body_blueprints:
            if b.id not in child_ids:
                base_blueprint = b
                break    
        # fallback to the first body if no child is found
        if base_blueprint is None:
            base_blueprint = body_blueprints[0]

        
        # calculate base body mass/volume (sphere = 4/3 * size^3 * pi)
        base_size = base_blueprint.size
        base_volume = (4.0 / 3.0) * base_size * base_size * base_size * math.pi
        base_mass = base_volume * DENSITY

        # >>> debug
        '''
        print(f"DEBUG: Selected Base ID: {base_blueprint.id} (Type: {type(base_blueprint.id)})")
        print(f"DEBUG: Adjacency list keys: {list(adjacency_list.keys())}")
        print(f"DEBUG: Children of Base: {adjacency_list[base_blueprint.id]}")
        '''

        # create a collision shape and visual shape for the base body
        base_col_id = p.createCollisionShape(
            p.GEOM_SPHERE, 
            radius = base_size * COLLISION_RADIUS_SCALE,
            physicsClientId = self.client
        )
        base_vis_id = p.createVisualShape(
            p.GEOM_SPHERE, 
            radius = base_size,
            physicsClientId = self.client
        )
        
        # set the base body to position 0,0,0
        base_pos = [base_blueprint.x, base_blueprint.y, base_blueprint.z]
        base_orn = [0, 0, 0, 1]

        # shift the entire robot up so the lowest sphere clears the ground (z=0)
        # (only adjusting the base since all other positions are relative to the base)
        min_z = min(b.z - b.size for b in body_blueprints)
        if min_z < 0.01:
            base_pos[2] += -min_z + 0.01


        # ----------- The non-bass bodies ------------

        # preparing body lists
        link_masses = []
        link_collision_shapes = []
        link_visual_shapes = []
        link_positions = []        # (local offset relative to parent frame)
        link_orientations = []     # (local orientation relative to parent frame)
        link_parent_indices = [] 
        link_joint_types = []    # all are just p.JOINT_REVOLUTE, but we need a fricken list man
        link_joint_axes = []     # Hinge axis vector
        link_inertial_positions = []      # inertial tracking and orientations
        link_inertial_orientations = []

        # defining the self variables
        self.bodies = {base_blueprint.id: -1} 
        self.joint_indices_map = {}
        self.joint_parts = []
        self.body_parts = body_blueprints
        self.sensors = sensor_blueprints 

        # used to track world coordinates
        body_frame_world = {
            base_blueprint.id: np.array([base_blueprint.x, base_blueprint.y, base_blueprint.z])
        }

        # using a queue to iterate through the link tree
        queue = deque([base_blueprint.id])

        while queue:
            # removes the first item from the queue (the parent)
            parent_id = queue.popleft()
            
            # find the adjancy list of the parent to find the nearby bodies
            for joint in adjacency_list[parent_id]:
                child_id = joint.other_body
                if child_id in self.bodies:
                    continue 
                
                # find the blueprint of the unencountered child body
                child_blueprint = body_map[child_id]
                parent_blueprint = body_map[parent_id]
                
                # Set the body id to the last value in the self.bodies / self.joints lists
                self.bodies[child_id] = len(link_masses)
                self.joint_indices_map[joint.id] = len(link_masses)
                joint.blueprint_idx = blueprint_joint_index_by_id[joint.id]
                self.joint_parts.append(joint)
                
                # finding the pivot locations
                child_com = np.array([child_blueprint.x, child_blueprint.y, child_blueprint.z])

                # use blueprint joint pivot (world coords) and convert to local offsets
                pivot_world = np.array([joint.px, joint.py, joint.pz])
                parent_local_pivot = pivot_world - body_frame_world[parent_id] # AAA - parent_com
                child_local_pivot = child_com - pivot_world
                # storing world position
                body_frame_world[child_id] = pivot_world

                # add physics values
                child_volume = (4.0 / 3.0) * (child_blueprint.size ** 3) * math.pi
                link_masses.append(child_volume * DENSITY)

                # offset from joint pivot to child body center
                # (to determine where to place collision and visual shapes relative to the joint)
                child_offset = (child_com - pivot_world).tolist()

                # adding collision shapes and graphics shapes
                col_id = p.createCollisionShape(
                    p.GEOM_SPHERE, 
                    radius=child_blueprint.size * COLLISION_RADIUS_SCALE,
                    collisionFramePosition = child_offset,
                    physicsClientId = self.client
                )
                vis_id = p.createVisualShape(
                    p.GEOM_SPHERE, 
                    radius = child_blueprint.size,
                    visualFramePosition = child_offset,
                    physicsClientId = self.client
                )

                # adding the physics values to the body lists
                link_collision_shapes.append(col_id)
                link_visual_shapes.append(vis_id)

                # defining the link orientation and center of mass
                # Use the parent-local pivot as the link position so the joint aligns at the blueprint pivot
                link_positions.append(parent_local_pivot.tolist())
                link_orientations.append([0, 0, 0, 1])
                link_inertial_positions.append(child_local_pivot.tolist())
                link_inertial_orientations.append([0.0, 0.0, 0.0, 1.0])
                
                # shifting body indexes since we start at index -1 for the basee
                parent_link_idx = self.bodies[parent_id]
                if parent_link_idx == -1:
                    link_parent_indices.append(0)  
                else:
                    link_parent_indices.append(parent_link_idx + 1)

                # free joints are revolute; genome-rigid joints are fixed (their
                # lock angle is baked into link_orientations below)
                link_joint_types.append(p.JOINT_FIXED if getattr(joint, 'is_rigid', False) else p.JOINT_REVOLUTE)
                # Axis specified in blueprint is in world coords; since we initialize with identity orientations, use it directly
                joint_axis = [joint.ax, joint.ay, joint.az]
                if np.linalg.norm(joint_axis) == 0:
                    raise ValueError(f"Joint {joint.id} has a zero-length hinge axis")
                link_joint_axes.append(joint_axis)

                queue.append(child_id)


        # create the entire robot multibody
        # Genome-rigid joints: pre-rotate each fixed link (and therefore its
        # whole subtree) to its clamped lock angle, keeping a pose only if it
        # doesn't overlap any other body; then re-apply the ground clearance
        # shift to the posed structure.
        base_center = np.array([base_blueprint.x, base_blueprint.y, base_blueprint.z])
        link_body_sizes = [self.bodies_by_id[j.other_body].size for j in self.joint_parts]
        fixed_angles = [0.0] * len(self.joint_parts)
        for link_i, joint in enumerate(self.joint_parts):
            if not getattr(joint, 'is_rigid', False) or abs(joint.fixed_angle) < 1e-12:
                continue
            fixed_angles[link_i] = joint.fixed_angle
            centers = self._posed_link_centers(base_center, link_positions, link_inertial_positions,
                                               link_parent_indices, link_joint_axes, fixed_angles)
            if self._posed_overlap(base_center, base_size, centers, link_body_sizes):
                fixed_angles[link_i] = 0.0
                joint.fixed_angle_fell_back = True
                print(
                    f"WARNING: rigid joint {joint.id} -> body {joint.other_body}: holding its "
                    f"lock angle {joint.fixed_angle:.3f} rad would overlap another body; "
                    f"fixed at its spawn angle (0) instead."
                )
                joint.fixed_angle = 0.0
        for link_i, joint in enumerate(self.joint_parts):
            if getattr(joint, 'is_rigid', False):
                link_orientations[link_i] = list(
                    p.getQuaternionFromAxisAngle(_unit(link_joint_axes[link_i]), fixed_angles[link_i])
                )
        centers = self._posed_link_centers(base_center, link_positions, link_inertial_positions,
                                           link_parent_indices, link_joint_axes, fixed_angles)
        posed_min_z = min([base_center[2] - base_size] +
                          [c[2] - r for c, r in zip(centers, link_body_sizes)])
        base_pos = [base_blueprint.x, base_blueprint.y, base_blueprint.z]
        if posed_min_z < 0.01:
            base_pos[2] += -posed_min_z + 0.01

        self.robot_id = p.createMultiBody(
            # base properties
            baseMass = base_mass,
            baseCollisionShapeIndex = base_col_id,
            baseVisualShapeIndex = base_vis_id,
            basePosition = base_pos,
            baseOrientation = base_orn,

            # link properties (with child objects attached)
            linkMasses = link_masses,
            linkCollisionShapeIndices = link_collision_shapes,
            linkVisualShapeIndices = link_visual_shapes,
            linkPositions = link_positions,
            linkOrientations = link_orientations,
            linkInertialFramePositions = link_inertial_positions, 
            linkInertialFrameOrientations = link_inertial_orientations,
            linkParentIndices = link_parent_indices,
            linkJointTypes = link_joint_types,
            linkJointAxis = link_joint_axes,

            # enable self-collision between all links (base + every link), matching
            # legacy Bullet's addConstraint(..., false) behavior of colliding everything.
            # createMultiBody disables self-collision entirely by default otherwise.
            flags = p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_INCLUDE_PARENT,

            # client again
            physicsClientId = self.client
        )

        # NOTE (2026-09-14, "joints move for ~1s then freeze" investigation):
        # legacy's CreateSphere calls
        # m_bodyparts[index]->setActivationState(DISABLE_DEACTIVATION) on
        # EVERY body part at creation (NoiseWorld.h) -- bodies there never
        # enter Bullet's automatic sleep state, for the whole simulation.
        # This sim never carried that over: PyBullet's own default
        # sleep/deactivation behavior (a body -- or here, a whole multibody
        # island -- below a velocity threshold for a couple of seconds stops
        # integrating forces, including gravity AND motor torque, until
        # something wakes it) has been silently in effect the entire time.
        # Direct synthetic testing did not reproduce a sleep-induced freeze
        # for a single driven joint (motion continued correctly for 10+
        # simulated seconds either way, with or without this), so it is not
        # confirmed to be the cause of the specific "stops after ~1s"
        # symptom -- the leading explanation for that is architectural (see
        # the project doc: the ANN is a stateless, per-step function of only
        # the current binary contact sensors, so once a body's contact
        # pattern stops changing, its output -- and every joint's commanded
        # target -- is mathematically frozen, with nothing to unstick it).
        # But this is a real, unambiguous, zero-risk gap from legacy
        # regardless of whether it's contributing here, and a larger/more
        # complex real evolved body (many links, many self-collisions) is a
        # very different regime from the two-body synthetic tests this was
        # checked against -- so it's fixed defensively rather than left as an
        # open, untested difference from legacy.
        for _link_index in range(-1, p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            p.changeDynamics(
                self.robot_id, _link_index,
                activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING,
                physicsClientId=self.client
            )

        # record parent-link mapping for diagnostics (see _record_diagnostics):
        # link_parent_indices uses createMultiBody's convention (0 = base is
        # parent, k = link k-1 is parent); convert to plain pybullet link
        # indices (-1 = base) indexed by this link's own pybullet index.
        self.link_parent_index = [idx - 1 for idx in link_parent_indices]

        mapped_joint_ids = set(self.joint_indices_map)
        expected_joint_ids = set(blueprint_joint_index_by_id)
        if mapped_joint_ids != expected_joint_ids:
            missing = sorted(expected_joint_ids - mapped_joint_ids)
            raise ValueError(
                "Every joint blueprint must be reachable from the selected root; "
                f"unmapped joint IDs: {missing}"
            )
        if p.getNumJoints(self.robot_id, physicsClientId=self.client) != len(joint_blueprints):
            raise RuntimeError("PyBullet joint count does not match the joint blueprint count")


        # setting up joint limits on the created body (iterating over robot's list of joints)
        #
        # maxJointVelocity is set explicitly here rather than left at
        # PyBullet's own default (100 rad/s -- an unconfigured global that
        # has nothing to do with this sim's scale or biology). Without this,
        # a joint whose torque badly outpaces its own rotational inertia
        # (see torque_cap_for_joint below, and Mechanism 5 in
        # joint-explosion-investigation.md) can reach 100 rad/s in a single
        # 1/60s step, overshoot any realistic target by 100*dt =~ 1.667 rad,
        # and settle into a stable wall-to-wall bang-bang limit cycle at
        # that speed every step. Capping it at MAX_MOTOR_SPEED instead bounds
        # the worst-case single-step overshoot to MAX_MOTOR_SPEED*dt, and
        # keeps peak joint speed in a biologically plausible range regardless
        # of how any individual torque_cap/inertia pairing works out.
        for joint in self.joint_parts:
            if getattr(joint, 'is_rigid', False):
                continue  # JOINT_FIXED: no DOF, nothing to limit
            pybullet_idx = self.joint_indices_map[joint.id]
            child_size = self.bodies_by_id[joint.other_body].size
            limit_force = JOINT_LIMIT_FORCE_STIFFNESS * _biological_torque_cap(child_size)
            # NOTE: jointLowerLimit/jointUpperLimit/jointLimitForce and
            # maxJointVelocity MUST be set in separate changeDynamics calls.
            # Confirmed directly against this sim's pybullet build: setting
            # maxJointVelocity in the SAME changeDynamics call as
            # jointLimitForce silently disables the joint-limit constraint
            # entirely (a joint configured with e.g. a +/-0.2 rad limit and
            # jointLimitForce=100 sails straight through to an unrelated 2.0
            # rad target under a 1000 N push when the two are combined in
            # one call; splitting into two calls with otherwise identical
            # arguments holds it at exactly 0.2 as expected). This is a
            # separate, independent gotcha from jointLimitForce itself being
            # required at all (see JOINT_LIMIT_FORCE_STIFFNESS above) -- both
            # were needed to get a real, holding joint limit. See
            # claude/pybullet-architecture-review.md for the reproduction.
            p.changeDynamics(
                self.robot_id,
                pybullet_idx,
                jointLowerLimit=float(joint.lower_limit),
                jointUpperLimit=float(joint.upper_limit),
                jointLimitForce=limit_force,
                physicsClientId=self.client
            )
            p.changeDynamics(
                self.robot_id,
                pybullet_idx,
                maxJointVelocity=MAX_MOTOR_SPEED,
                physicsClientId=self.client
            )

        # disabling default motors to allow full motor control YIPEE (this was to resolve an error where joints 
        # could not be actuated and would just swing freely)
        for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            if getattr(self.joint_parts[i], 'is_rigid', False):
                continue
            p.setJointMotorControl2(
                self.robot_id, 
                i,
                controlMode = p.VELOCITY_CONTROL,
                targetVelocity = 0, # initially stationary
                force = 0,  # non-free-swinging
                physicsClientId = self.client
            )

        
        # surface properties for every sub-link
        for link_idx in range(-1, len(link_masses)):
            p.changeDynamics(
                self.robot_id, link_idx,
                lateralFriction = FRICTION,
                rollingFriction = ROLLING_FRICTION,
                physicsClientId = self.client
            )
        # for debugging (print mapping from blueprint joint id to pybullet joint index,
        # plus whether the geometric range-of-motion clamp had to narrow this
        # joint's evolved [lower_limit, upper_limit] -- see
        # _max_safe_swing_angle / the clamp in _resolve_body_placements_and_prune)
        try:
            for joint in self.joint_parts:
                py_idx = self.joint_indices_map.get(joint.id, None)
                line = (
                    f"DEBUG: joint blueprint id={joint.id} -> pybullet_index={py_idx}, "
                    f"blueprint_idx={getattr(joint, 'blueprint_idx', None)}, "
                    f"motor={getattr(joint, 'motor', False)}, "
                    f"range=[{joint.lower_limit:.3f}, {joint.upper_limit:.3f}]"
                )
                evolved_lower = getattr(joint, 'evolved_lower_limit', None)
                evolved_upper = getattr(joint, 'evolved_upper_limit', None)
                if evolved_lower is not None:
                    line += (
                        f" (geometry-clamped from evolved "
                        f"[{evolved_lower:.3f}, {evolved_upper:.3f}]; "
                        f"theta_max={getattr(joint, 'geometric_theta_max', float('nan')):.3f})"
                    )
                if getattr(joint, 'genome_limits_were_inverted', False):
                    line += " [REPAIRED: evolved range arrived inverted (lower>upper)]"

                # Raw clamp-geometry breadcrumb (see JointPart.__init__ and
                # the clamp block in _resolve_body_placements_and_prune):
                # printed for every joint that reached that computation,
                # clamped or not, so an unexpectedly narrow evolved range
                # (e.g. the (-0.0, -0.0) case in
                # joint-explosion-investigation.md) can be told apart from a
                # clamp artifact just by reading this line, instead of
                # reverse-engineering it after the fact.
                pr = getattr(joint, 'clamp_diag_parent_radius', None)
                cr = getattr(joint, 'clamp_diag_child_radius', None)
                dot = getattr(joint, 'clamp_diag_axis_dot_mount', None)
                cdtm = getattr(joint, 'clamp_diag_theta_max', None)
                if pr is not None:
                    dot_str = f"{dot:.3f}" if dot is not None else "n/a (zero-length axis)"
                    line += (
                        f" [clamp geometry: parent_radius={pr:.3f}, "
                        f"child_radius={cr:.3f}, axis_dot_mount={dot_str}, "
                        f"computed_theta_max={cdtm:.3f}]"
                    )
                print(line)
        except Exception as e:
            print("DEBUG: failed to print joint mappings:", e)
            
        self._init_muscles()
        return self.robot_id
    
    
    @staticmethod
    def _posed_link_centers(base_center, link_positions, link_inertial_positions,
                            link_parent_indices, link_joint_axes, joint_angles):
        """World sphere centres of every link with joint i rotated by
        joint_angles[i] about its axis (forward kinematics over the same
        link-frame data passed to createMultiBody). Revolute joints are at 0."""
        frames = []   # (origin, rotation) of each link frame
        centers = []
        for i in range(len(link_positions)):
            parent = link_parent_indices[i] - 1          # -1 = base
            if parent < 0:
                p_origin, p_rot = np.asarray(base_center, dtype=float), np.eye(3)
            else:
                p_origin, p_rot = frames[parent]
            origin = p_origin + p_rot @ np.asarray(link_positions[i], dtype=float)
            q = p.getQuaternionFromAxisAngle(_unit(link_joint_axes[i]), joint_angles[i])
            rot = p_rot @ np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
            frames.append((origin, rot))
            centers.append(origin + rot @ np.asarray(link_inertial_positions[i], dtype=float))
        return centers

    @staticmethod
    def _posed_overlap(base_center, base_size, link_centers, link_sizes):
        """True if any two spheres of the posed robot interpenetrate."""
        spheres = [(np.asarray(base_center, dtype=float), base_size)] + list(zip(link_centers, link_sizes))
        for a in range(len(spheres)):
            for b in range(a + 1, len(spheres)):
                if PyBulletWorld._spheres_overlap(spheres[a][0], spheres[a][1], spheres[b][0], spheres[b][1]):
                    return True
        return False

    def add_sensor(self, sensor_part): #<----------------------------------------------------------DO I NEED
        """
        Add a touch sensor to a body
        """
        self.sensors.append(sensor_part)
    

    def PointWorldToLocal(self, bodyIndex, point): ###
        """
        Convert a point from world coordinates to local coordinates for a given body
        """
        if bodyIndex in self.bodies:
            # find the body index
            link_idx = self.bodies[bodyIndex]

            # if the body is the base body
            if link_idx == -1:
                position, orientation = p.getBasePositionAndOrientation(
                    self.robot_id, 
                    physicsClientId=self.client
                )
            # if the body is a child body
            else:
                state = p.getLinkState(
                    self.robot_id, 
                    link_idx, 
                    physicsClientId=self.client
                )
                position, orientation = state[4], state[5] # worldLinkFramePosition, worldLinkFrameOrientation
            
            # invert the transform (gets inverse position and orientation)
            inv_pos, inv_orn = p.invertTransform(position, orientation)

            # apply inverse transform to the point (includes both rotation and translation)
            point_local = np.array(p.multiplyTransforms(inv_pos, inv_orn, point, [0, 0, 0, 1])[0])
            return point_local
        
        return np.array([0.0, 0.0, 0.0]) # surely returning zeros like this in null cases will have no unintended consequences


    

    def AxisWorldToLocal(self, bodyIndex, axis): ###
        """
        Convert an axis from world coordinates to local coordinates for a given body
        """
        if bodyIndex in self.bodies:
            # find the link index
            link_idx = self.bodies[bodyIndex]

            # for the base body
            if link_idx == -1:
                _, orientation = p.getBasePositionAndOrientation(
                    self.robot_id, 
                    physicsClientId = self.client
                )
            
            # for all child bodies
            else:
                state = p.getLinkState(
                    self.robot_id, 
                    link_idx, 
                    physicsClientId = self.client
                )
                orientation = state[5]

            # invert the vector to get the inverse rotation
            inv_orientation = p.invertTransform([0, 0, 0], orientation)[1]

            # apply inverse rotation to convert from world to local coordinates
            axis_local = p.rotateVector(inv_orientation, axis)
            return axis_local
        return axis


    def _init_muscles(self):
        """Activation time constants and (+, -) activation state for every
        motorized free joint (see MUSCLE_ACTIVATION_ENABLED)."""
        self.muscle_params = {}
        self.muscle_activation = {}
        if self.robot_id is None:
            return
        for joint in self.joint_parts:
            if getattr(joint, 'is_rigid', False) or not getattr(joint, 'motor', False):
                continue
            idx = self.joint_indices_map[joint.id]
            size = min(self.bodies_by_id[joint.other_body].size, self.bodies_by_id[joint.base_body].size)
            tau_act, tau_deact = muscle_time_constants(size)
            self.muscle_params[idx] = {"tau_act": tau_act, "tau_deact": tau_deact}
            self.muscle_activation[idx] = [0.0, 0.0]

    def torque_cap_for_joint(self, joint):
        """Return a biologically scaled maximum joint torque.

        Muscle force scales with cross-sectional area (size^2), while the
        tangential moment arm scales linearly with body size.  Therefore,
        maximum joint torque scales with size^3.

        This is scaled off the CHILD body's size (joint.other_body) -- the
        link this joint actually rotates -- not off whichever of the pair
        happens to be bigger. A joint's usable muscle force should reflect
        the limb it has to move, the same way a real joint's torque is
        limited by the muscles anchored to and moving that limb, not by the
        size of whatever it's attached to on the other side.

        Using max(parent_size, child_size) here previously let a joint
        between a large and a much smaller body get a torque cap sized for
        the LARGE body while that torque was actually applied to accelerate
        the SMALL body's own (much smaller) rotational inertia -- inertia
        scales as size^5, so this was not a small mismatch. In the worst
        cases this was enough to reach PyBullet's global default
        maxJointVelocity in a single step and settle into a stable
        wall-to-wall bang-bang limit cycle every step regardless of the
        joint's own configured range (see Mechanism 5 in
        joint-explosion-investigation.md, reproduced directly against this
        codebase). Scaling off the child alone fixes that at the source;
        MAX_MOTOR_SPEED (see create_robot's changeDynamics call) remains as
        a second, independent backstop against any other torque/inertia
        mismatch this doesn't anticipate.

        Mechanism 6 (see joint-explosion-investigation.md, 2026-09-13
        continued) found a gap when the *parent* is the lighter side of the
        joint -- a large child gets a large biological cap regardless of how
        little inertia its (tiny) parent has to resist the reaction torque
        with -- and fixed it with an inertia-safety multiplier on top of this
        cap. That multiplier was REMOVED in the 2026-09-13 architecture
        review after switching actuate_joint from an explicit TORQUE_CONTROL
        PD to PyBullet's native, implicit POSITION_CONTROL (see
        claude/pybullet-architecture-review.md): re-testing the exact
        Mechanism-6 reproduction (parent radius 0.5, child radius 6.4) with
        this plain biological cap and NO multiplier, under POSITION_CONTROL,
        showed clean convergence to a held target with zero drift over a
        1000-step run -- the multiplier existed only to protect the old
        explicit-force controller from overshooting, and an implicit
        position constraint (solved with both bodies' actual inertia already
        in the same step) doesn't have that failure mode.
        """
        # 2026-10-13: sized from the SMALLER of the two segments the joint
        # spans (see claude/vibration-exploit-tests.md). Muscle cross-section
        # is limited by the segments it attaches to and moves; sizing off the
        # child alone gave evolved 2-body robots, whose child was the heavy
        # anchor (median size 2.4 vs 1.6), ~3.4x the torque a muscle sized
        # for the light moving segment could make. When the child is the
        # smaller segment (the case Mechanism 5 addressed) this is
        # identical to the old child-sized rule.
        child_size = self.bodies_by_id[joint.other_body].size
        parent_size = self.bodies_by_id[joint.base_body].size
        return _biological_torque_cap(min(child_size, parent_size))

    def actuate_joint(self, joint_id, desired_angle, dt, torque_cap=BASE_TORQUE_CONSTANT): ###
        """
        Drive a joint toward `desired_angle` using PyBullet's native, implicit
        POSITION_CONTROL constraint (2026-09-13 architecture review; replaces
        a hand-rolled TORQUE_CONTROL PD -- see the POSITION_GAIN/VELOCITY_GAIN
        comment near the top of this file and
        claude/pybullet-architecture-review.md for the full rationale).

        Short version: PyBullet's own Quickstart Guide states that
        POSITION_CONTROL/VELOCITY_CONTROL are implemented "as a constraint" --
        solved implicitly, in the same linear system as every contact and
        joint limit this same step -- while TORQUE_CONTROL is implemented "as
        an external force," decoupled from that solve. A hand-written PD
        computed in Python and applied via TORQUE_CONTROL has no way to know
        it is about to overshoot into a rigid stop or a much-lighter
        neighboring body; that blind spot was the root cause of Mechanisms 3,
        5, and 6 in joint-explosion-investigation.md (bang-bang saturation,
        torque/inertia mismatches, and the light-parent "floating" bug), each
        of which needed its own hand-built safety net (a slew-rate limiter,
        an inertia-safety multiplier) to work around. POSITION_CONTROL is
        solved with both bodies' actual inertia already in the same step, so
        it cannot overshoot the same way -- removing the need for those
        safety nets rather than adding another one.

        `desired_angle` is exactly the same ANN-derived, range-clamped target
        step() already computes; nothing upstream of this function changes.
        `torque_cap` (from torque_cap_for_joint's biological size^3 law)
        becomes the motor's maximum force, and MAX_MOTOR_SPEED remains the
        hard joint-velocity backstop -- both unchanged from before.
        """
        # Hill force-velocity scaling (see HILL_* above). The push direction
        # is the sign of the PD drive PyBullet's position constraint will
        # request this step (position-error term minus velocity damping),
        # so a motor braking an overshoot is treated as eccentric (strong)
        # and one chasing its target as concentric (weaker with speed).
        position, velocity = p.getJointState(
            self.robot_id, joint_id, physicsClientId=self.client
        )[:2]

        drive = POSITION_GAIN * (desired_angle - position) / dt - VELOCITY_GAIN * velocity
        push_direction = (drive > 0) - (drive < 0)

        if MUSCLE_ACTIVATION_ENABLED and joint_id in self.muscle_params:
            # Antagonistic muscle pair with activation dynamics (see
            # MUSCLE_ACTIVATION_ENABLED above).
            mp_ = self.muscle_params[joint_id]
            a_pos, a_neg = self.muscle_activation[joint_id]
            a_pos = activation_step(a_pos, 1.0 if push_direction > 0 else 0.0, dt, mp_["tau_act"], mp_["tau_deact"])
            a_neg = activation_step(a_neg, 1.0 if push_direction < 0 else 0.0, dt, mp_["tau_act"], mp_["tau_deact"])
            self.muscle_activation[joint_id] = [a_pos, a_neg]
            if push_direction == 0:
                hill_fraction = 0.0
            else:
                a_push, a_opp = (a_pos, a_neg) if push_direction > 0 else (a_neg, a_pos)
                hill_fraction = max(0.0, a_push * hill_force_fraction(push_direction, velocity)
                                    - a_opp * hill_force_fraction(-push_direction, velocity))
        else:
            hill_fraction = hill_force_fraction(push_direction, velocity)
        effective_force = torque_cap * hill_fraction
        self.last_hill_fraction[joint_id] = hill_fraction

        p.setJointMotorControl2(
            bodyUniqueId=self.robot_id,
            jointIndex=joint_id,
            controlMode=p.POSITION_CONTROL,
            targetPosition=desired_angle,
            targetVelocity=0.0,
            positionGain=POSITION_GAIN,
            velocityGain=VELOCITY_GAIN,
            force=effective_force,
            maxVelocity=MAX_MOTOR_SPEED,
            physicsClientId=self.client
        )

        # Save requested target/control values for post-step diagnostics.
        # There is no separate "commanded torque" under this control mode --
        # the constraint solver decides the actual torque jointly with
        # contacts/limits this same step; _record_diagnostics reads the
        # *applied* torque back from p.getJointState instead (same as
        # before), and last_motor_commands now holds the target angle.
        self.last_motor_targets[joint_id] = desired_angle
        self.last_target_velocities[joint_id] = 0.0
        self.last_torque_caps[joint_id] = torque_cap
        self.last_motor_commands[joint_id] = desired_angle


    def _zero_vector_for_matrix(self, weights, fallback_length=0):
        """Return a zero-filled output vector matching the matrix width, or the fallback length if provided."""
        if not weights:
            return []

        width = max((len(row) for row in weights), default=0)
        if width == 0 and fallback_length > 0:
            return [0.0] * fallback_length
        if width == 0:
            return []
        if fallback_length > width:
            width = fallback_length
        return [0.0] * width


    @staticmethod
    def _output_at(output, index):
        """Return one ANN contribution, treating an absent pathway as zero."""
        return float(output[index]) if 0 <= index < len(output) else 0.0


    def _neuron_params(self, num_neurons):
        """Per-neuron (biases, time constants) for the first num_neurons
        neurons, falling back to NEURON_BIAS / NEURON_TIME_CONSTANT where no
        evolved value exists, and clamping tau to NEURON_TAU_MIN_STEPS*dt."""
        tau_floor = NEURON_TAU_MIN_STEPS * self.dt
        biases, taus = [], []
        for i in range(num_neurons):
            b = self.neuron_bias[i] if i < len(self.neuron_bias) else NEURON_BIAS
            t = self.neuron_tau[i] if i < len(self.neuron_tau) else NEURON_TIME_CONSTANT
            biases.append(float(b))
            taus.append(max(float(t), tau_floor))
        return biases, taus

    def _ensure_neuron_state(self, num_neurons):
        """Initialise the neuron state once per episode (or if the neuron
        count changes). With NEURON_NOISE_SD > 0 each neuron starts at a draw
        from the noise process's stationary distribution N(0, NEURON_NOISE_SD);
        with no noise, the deterministic +/-1e-3 symmetry-breaking seed."""
        if len(self.neuron_state) == num_neurons:
            return
        if NEURON_NOISE_SD > 0.0:
            self.neuron_state = [
                float(v) for v in self._noise_rng.normal(0.0, NEURON_NOISE_SD, num_neurons)
            ]
        else:
            self.neuron_state = [
                (1e-3 if i % 2 == 0 else -1e-3) for i in range(num_neurons)
            ]

    def _update_ctrnn_neurons(self, sensor_drive, noise=True):
        """
        CTRNN-style leaky-integrator update for the neuron population.

        Replaces the old one-shot feedforward n2n layer
        (calculate_layer(weights_n2n, output_s2n)) with a persistent
        recurrent integration:

            tau * dy_i/dt = -y_i + sum_j(W_ij * sigma(y_j + bias)) + input_i

        Euler-stepped at self.dt. `sensor_drive` is output_s2n (the
        existing sensor->neuron weighted sum, unchanged) -- the external
        input current into each neuron. `weights_n2n` is used exactly as
        evolved; see NEURON_TIME_CONSTANT's comment above for why no genome
        change was required for this to support real recurrent dynamics.

        Returns the neuron population's output activation (sigma(y+bias)),
        i.e. what previously came out of the feedforward n2n layer and what
        the n2j pathway downstream in step() consumes -- that call site is
        unchanged.
        """
        num_neurons = len(sensor_drive)
        if num_neurons == 0:
            self.neuron_state = []
            return []

        # Initial state (see _ensure_neuron_state): drawn from the noise
        # process's stationary distribution, or -- with NEURON_NOISE_SD = 0 --
        # the tiny deterministic +/-1e-3 symmetry-breaking seed (exact 0.0 is a
        # fixed point of this system and a silent network would never leave it).
        self._ensure_neuron_state(num_neurons)

        # Recurrent drive uses last step's activation (sigma of the OLD
        # state), consistent with proper Euler integration order -- the
        # new state hasn't been computed yet.
        biases, taus = self._neuron_params(num_neurons)
        activations = [self.tanh(y + b) for y, b in zip(self.neuron_state, biases)]
        recurrent_drive = self.calculate_layer(self.weights_n2n, activations)

        new_state = [0.0] * num_neurons
        for i in range(num_neurons):
            total_input = sensor_drive[i] if i < len(sensor_drive) else 0.0
            if i < len(recurrent_drive):
                total_input += recurrent_drive[i]
            y = self.neuron_state[i]
            new_state[i] = y + (self.dt / taus[i]) * (-y + total_input)

        if noise and NEURON_NOISE_SD > 0.0:
            # Euler-Maruyama noise increment: (sigma_n / tau) * sqrt(dt) * xi
            # per neuron: sigma_n = SD*sqrt(2*tau), increment (sigma_n/tau)*sqrt(dt)*xi,
            # so every neuron's stationary SD is NEURON_NOISE_SD whatever its tau
            xi = self._noise_rng.standard_normal(num_neurons)
            new_state = [
                y + (NEURON_NOISE_SD * math.sqrt(2.0 * tau) / tau) * math.sqrt(self.dt) * float(x)
                for y, x, tau in zip(new_state, xi, taus)
            ]

        self.neuron_state = new_state
        return [self.tanh(y + b) for y, b in zip(new_state, biases)]


    def calculate_layer(self, weights, data_in): ###
        """
        Neural network layer calculation 
        output[j] = sum_i(data_in[i] * weights[i][j])
        """
        if not weights:
            return []

        num_outputs = max((len(row) for row in weights), default=0)
        if num_outputs == 0:
            return []

        if not data_in:
            return [0.0] * num_outputs

        output = [0.0] * num_outputs
        num_inputs = min(len(data_in), len(weights))

        for i in range(num_inputs):
            row = weights[i]
            for j in range(min(len(row), num_outputs)):
                output[j] += float(data_in[i]) * float(row[j])

        return output


    def tanh(self, x):
        """
        Used in steps to adjust the neural network
        Tanh activation: 2/(1+exp(-x)) - 1
        """
        try:
            return 2.0 / (1.0 + math.exp(-x)) - 1.0
        except OverflowError:
            return 1.0 if x > 0 else -1.0
    


    def _body_center_frame(self, body_id):
        """World (position, orientation) of a body part's sphere CENTRE.

        For the base this is the base frame. For a link it is the link's
        centre-of-mass frame (getLinkState[0:2]) -- the sphere centre, since
        every link's inertial frame sits at its sphere centre with identity
        orientation. NOT getLinkState[4:6] (the URDF link/joint frame), which
        sits on the pivot, about one radius away from the centre; reading
        contacts in that frame displaced every child-body sensor by ~1 radius.
        """
        link_idx = self.bodies[body_id]
        if link_idx == -1:
            return p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        state = p.getLinkState(self.robot_id, link_idx, computeForwardKinematics=1,
                               physicsClientId=self.client)
        return state[0], state[1]

    def _sensor_contact_states(self):
        """Per sensor: 1 if ANY contact point on its body (ground or the
        robot's own parts, within SENSOR_CONTACT_MARGIN) lies inside its
        angular receptive field, else 0. Uses every contact point on the
        body this step, not just the last one reported."""
        states = [0] * len(self.sensors)
        frames = {}
        for sensor_idx, sensor in enumerate(self.sensors):
            if sensor.body_id not in self.bodies:
                continue
            link_idx = self.bodies[sensor.body_id]
            points = self.contact_callback.contact_points.get((self.robot_id, link_idx), [])
            points = [pt for pt, dist in points if dist <= SENSOR_CONTACT_MARGIN]
            if not points:
                continue
            direction = np.array([sensor.x, sensor.y, sensor.z], dtype=float)
            norm = np.linalg.norm(direction)
            if norm < 1e-9:
                continue
            direction /= norm
            if sensor.body_id not in frames:
                pos, orn = self._body_center_frame(sensor.body_id)
                rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
                frames[sensor.body_id] = (np.array(pos), rot)
            centre, rot = frames[sensor.body_id]
            for pt in points:
                local = rot.T @ (np.asarray(pt) - centre)   # world -> body frame
                local_norm = np.linalg.norm(local)
                if local_norm < 1e-12:
                    continue
                if float(np.dot(local / local_norm, direction)) >= SENSOR_RECEPTIVE_COS:
                    states[sensor_idx] = 1
                    break
        return states

    def prime_sensors(self):
        """Record the current contact state as the 'previous' state without
        emitting any output. settle() calls this once the body has come to
        rest, so resting contacts aren't reported as a fresh touch onset on
        the first scored step."""
        self.sensor_contact_state = self._sensor_contact_states()
        self._sensor_prev_contact = list(self.sensor_contact_state)
        self._sensor_pulse_left = [0] * len(self.sensors)

    def detect_sensor_touches(self):
        """
        Update self.sensor_touches (the 0/1 inputs to the ANN/CTRNN).

        Contact-in-field is computed by _sensor_contact_states(). In
        SENSOR_MODE "tonic" that state is the output directly. In "phasic"
        (default) the output is a SENSOR_PULSE_STEPS-long 1-pulse whenever a
        sensor's contact state changes (touch onset or release).
        """
        current = self._sensor_contact_states()
        self.sensor_contact_state = current
        if SENSOR_MODE == "tonic":
            self.sensor_touches = list(current)
            return

        prev = getattr(self, '_sensor_prev_contact', None)
        if prev is None or len(prev) != len(current):
            # never primed (e.g. run without settle()): treat the robot as
            # having started out of contact, so first ground contact is an onset
            prev = [0] * len(current)
            self._sensor_pulse_left = [0] * len(current)
        pulses = self._sensor_pulse_left
        for i, (now, before) in enumerate(zip(current, prev)):
            if now != before:
                pulses[i] = SENSOR_PULSE_STEPS
        self.sensor_touches = [1 if left > 0 else 0 for left in pulses]
        self._sensor_pulse_left = [max(0, left - 1) for left in pulses]
        self._sensor_prev_contact = list(current)


    def settle(self, max_steps=SETTLE_MAX_STEPS,
               linear_velocity_threshold=SETTLE_LINEAR_VELOCITY_THRESHOLD,
               angular_velocity_threshold=SETTLE_ANGULAR_VELOCITY_THRESHOLD,
               stable_steps_required=SETTLE_STABLE_STEPS_REQUIRED):
        """
        Passive pre-episode settle ("0-potential-energy start"; see
        claude/joint-explosion-investigation.md). Call once, after
        create_robot() and before the scored step() loop begins.

        Runs up to max_steps of physics (gravity + contacts + joint limits).
        With SETTLE_HOLDS_POSTURE (default, 2026-10-04) every motorized free
        joint is also driven to, and held at, the controller's opening
        command -- the target scored step 0 would issue -- computed without
        advancing the CTRNN. The one-time move from spawn angle 0 to that
        target (the "snap") therefore happens here and is not scored: the
        animal takes up its stance before the trial. Unmotorized joints
        swing passively; genome-rigid joints are JOINT_FIXED. With
        SETTLE_HOLDS_POSTURE = False this is the original fully passive
        settle (no motor ever enabled). This is deliberately the same
        physics engine and the same gravity/contact/joint-limit settings
        used for the scored episode -- settling is not a kinematic estimate,
        it's the structure actually falling and coming to rest.

        Stops early once the base's linear and angular speed, AND every
        joint's own angular velocity, have all stayed under their
        thresholds for `stable_steps_required` consecutive steps, or after
        `max_steps` if that never happens.  Either way, base and joint
        velocities are then explicitly zeroed (p.resetBaseVelocity /
        p.resetJointState) so the scored episode always starts from exact
        rest -- including when max_steps was hit before true mechanical
        equilibrium, so no residual settle-phase momentum can be banked
        into the scored distance.

        Re-anchors self.origin_x/self.origin_y to the base's horizontal
        position once settling ends, so save_position() measures the scored
        episode's displacement from where the robot actually came to rest,
        not from world (0, 0) -- otherwise any horizontal drift during the
        fall (a lopsided structure tipping as it settles) would still be
        banked into the fitness score for free, defeating the point of
        settling before scoring begins.

        Returns (settled: bool, steps_taken: int).
        """
        if self.robot_id is None:
            self.origin_x, self.origin_y = 0.0, 0.0
            return True, 0

        velocity_threshold = max(linear_velocity_threshold, angular_velocity_threshold)
        stable_count = 0
        settled = False
        settle_step = 0

        for settle_step in range(1, max_steps + 1):
            if SETTLE_HOLDS_POSTURE:
                # Posture hold: drive motorized joints to the controller's
                # opening command (what scored step 0 will command for the
                # same input) so the one-time move from spawn angle 0 to that
                # command happens here, before the origin is re-anchored.
                # Phasic sensors would report nothing new at scored step 0
                # (prime_sensors), so they read as zeros here; tonic sensors
                # report their current contacts. The CTRNN is not advanced.
                if SENSOR_MODE == "tonic" and self.contact_callback.contact_points:
                    posture_input = self._sensor_contact_states()
                else:
                    posture_input = [0] * len(self.sensors)
                self._run_controller(posture_input, advance=False)
            p.stepSimulation(physicsClientId=self.client)

            # Self/ground contact bookkeeping only (no detect_sensor_touches
            # and no CTRNN update; see the posture hold above for the only
            # control that runs during settling).
            self.contact_callback.check_collisions(self.client)
            self._update_last_joint_states()

            base_linear_velocity, base_angular_velocity = p.getBaseVelocity(
                self.robot_id, physicsClientId=self.client
            )
            max_speed = max(
                float(np.linalg.norm(base_linear_velocity)),
                float(np.linalg.norm(base_angular_velocity)),
            )
            for joint in self.joint_parts:
                pybullet_idx = self.joint_indices_map[joint.id]
                state = self.last_joint_states.get(joint.id, {})
                joint_velocity = state.get("velocity")
                if joint_velocity is not None:
                    max_speed = max(max_speed, abs(joint_velocity))

            if self._diag_writer is not None:
                self._record_diagnostics(step_label=-settle_step, phase="settle")

            if max_speed < velocity_threshold:
                stable_count += 1
                if stable_count >= stable_steps_required:
                    settled = True
                    break
            else:
                stable_count = 0

        # Force exact rest before the scored episode begins, whether
        # settling converged naturally or was cut off by max_steps (see
        # docstring above).
        p.resetBaseVelocity(
            self.robot_id,
            linearVelocity=[0.0, 0.0, 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.client,
        )
        for joint in self.joint_parts:
            if getattr(joint, 'is_rigid', False):
                continue  # JOINT_FIXED has no joint state to reset
            pybullet_idx = self.joint_indices_map[joint.id]
            position, _, _, _ = p.getJointState(
                self.robot_id, pybullet_idx, physicsClientId=self.client
            )
            p.resetJointState(
                self.robot_id, pybullet_idx,
                targetValue=position, targetVelocity=0.0,
                physicsClientId=self.client,
            )

        base_position, _ = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.client
        )
        self.origin_x = float(base_position[0])
        self.origin_y = float(base_position[1])

        # resting contacts at the end of settling are the baseline, not a
        # new touch (phasic sensors would otherwise all pulse on step 0)
        self.prime_sensors()

        print(
            f"SETTLE: {'converged' if settled else 'timed out'} after "
            f"{settle_step} step(s); origin re-anchored to "
            f"({self.origin_x:.4f}, {self.origin_y:.4f})"
        )
        return settled, settle_step


    def _run_controller(self, sensor_vector, advance=True):
        """Compute the network outputs for `sensor_vector` and drive every
        motorized, non-rigid joint toward its (range-clamped) target.

        advance=True is the normal per-step path (step()): the CTRNN state
        is updated and the outputs are kept on self.output_*.
        advance=False (settle()'s posture hold) computes exactly what the
        next advance=True call would command for the same sensor input, but
        leaves the CTRNN state and self.output_* untouched, so the scored
        episode's first command equals the posture settle() held.
        """
        output_s2n = self.calculate_layer(self.weights_s2n, sensor_vector)
        # Initialise the neuron state for real (even when advance=False), so
        # settle()'s posture hold and scored step 0 start from the same state.
        if output_s2n:
            self._ensure_neuron_state(len(output_s2n))
        saved_state = list(self.neuron_state)
        # CTRNN update (see NEURON_TIME_CONSTANT above): persistent,
        # recurrent, replaces the old one-shot calculate_layer(weights_n2n,
        # output_s2n).
        # noise only on real (advancing) steps: the posture hold stays noise-free
        output_n2n = self._update_ctrnn_neurons(output_s2n, noise=advance)
        output_s2j = self.calculate_layer(self.weights_s2j, sensor_vector)
        output_n2j = self.calculate_layer(self.weights_n2j, output_n2n)
        if advance:
            self.output_s2n, self.output_n2n = output_s2n, output_n2n
            self.output_s2j, self.output_n2j = output_s2j, output_n2j
            expected_outputs = len(self.joint_parts)
            if self.weights_s2j and len(output_s2j) < expected_outputs:
                print(
                    "WARNING: s2j output length does not match the number of joints: "
                    f"got {len(output_s2j)}, expected at least {expected_outputs}"
                )
            if self.weights_n2j and len(output_n2j) < expected_outputs:
                print(
                    "WARNING: n2j output length does not match the number of joints: "
                    f"got {len(output_n2j)}, expected at least {expected_outputs}"
                )
        else:
            self.neuron_state = saved_state

        for joint in self.joint_parts:
            if joint.id not in self.joint_indices_map or not getattr(joint, 'motor', False):
                continue
            if getattr(joint, 'is_rigid', False):
                continue  # JOINT_FIXED: the motor gene has nothing to drive
            pybullet_joint_idx = self.joint_indices_map[joint.id]
            nn_index = getattr(joint, 'blueprint_idx', None)
            if nn_index is None:
                raise RuntimeError(f"Joint {joint.id} has no ANN blueprint index")
            # The legacy controller sums the pathways. A missing pathway
            # contributes zero; it must not erase the other pathway's signal.
            motor_command = (
                self._output_at(output_s2j, nn_index)
                + self._output_at(output_n2j, nn_index)
            )
            motor_command = self.tanh(motor_command) * UNITS_TO_RADS
            try:
                low = float(joint.lower_limit)
                high = float(joint.upper_limit)
                motor_command = max(min(motor_command, high), low)
            except Exception:
                pass
            torque_cap = self.torque_cap_for_joint(joint)
            self.last_motor_commands[pybullet_joint_idx] = motor_command
            self.actuate_joint(pybullet_joint_idx, motor_command, self.dt, torque_cap)


    def step(self, headless=True):
        """Advance simulation by one timestep and process control"""
        # move camera if in GUI mode
        if (not headless) and (len(self.bodies) > 0):
            
            # Get first body position (same as what I did for save position)
            pos, _ = p.getBasePositionAndOrientation(
                self.robot_id,
                physicsClientId=self.client
            )
            
            p.resetDebugVisualizerCamera(
                cameraDistance = 30,      
                cameraYaw = 50,            
                cameraPitch = -35,         
                cameraTargetPosition = pos 
            )
        
        # Step physics
        p.stepSimulation(physicsClientId=self.client)

        # Query contacts after the step.  This matches the legacy callback:
        # contacts and their local points belong to the pose used for sensing.
        self.contact_callback.check_collisions(self.client)
        
        # Detect sensor touches
        self.detect_sensor_touches()
        
        # Controller: ANN/CTRNN layers -> joint targets -> actuation
        self._run_controller(self.sensor_touches, advance=True)

        # Record states after physics, so callers can verify that targets are
        # producing changing joint angles over successive calls to step().
        self._update_last_joint_states()

        # Optional structured diagnostics (see _record_diagnostics): written
        # to diagnostics_path if the world was constructed with one, to help
        # pin down whether a given step's instability is coming from a
        # saturated motor, a joint-limit hit, or a parent/child self-contact.
        if self._diag_writer is not None:
            self._record_diagnostics()

        self.time_step += 1


    def _update_last_joint_states(self):
        """
        Read every joint's current position/velocity/applied-torque back
        from PyBullet into self.last_joint_states, keyed by blueprint joint
        id. Previously inlined at the end of step(); factored out so
        settle() (see below) can populate the same structure -- and
        therefore feed the same _record_diagnostics() -- without running
        step()'s ANN/CTRNN/actuation block at all.

        During settle(), last_motor_targets/last_torque_caps are never
        populated (actuate_joint is never called), so "target"/"torque_cap"
        correctly come back as None for every joint -- the same blank
        reading _record_diagnostics already gives a motor=False joint
        during the scored phase, which is the right semantics: no motor
        command was given.
        """
        self.last_joint_states = {}
        for joint in self.joint_parts:
            pybullet_joint_idx = self.joint_indices_map[joint.id]
            position, velocity, _, applied_torque = p.getJointState(
                self.robot_id, pybullet_joint_idx, physicsClientId=self.client
            )
            target = self.last_motor_targets.get(pybullet_joint_idx)
            target_velocity = self.last_target_velocities.get(pybullet_joint_idx)
            torque_cap = self.last_torque_caps.get(pybullet_joint_idx)
            motor_command = self.last_motor_commands.get(pybullet_joint_idx)

            self.last_joint_states[joint.id] = {
                "position": position,
                "velocity": velocity,
                "applied_torque": applied_torque,
                "target": target,
                "angle_error": (
                    target - position
                    if target is not None
                    else None
                ),
                "target_velocity": target_velocity,
                "actual_velocity": velocity,
                "torque_cap": torque_cap,
                "motor_command": motor_command,
            }


    def _record_diagnostics(self, step_label=None, phase="scored"):
        """
        Write one CSV row per joint for the step that just ran, to
        self.diagnostics_path. Meant to answer, for a known "explosive"
        genome, which failure mode is actually firing at the moment things
        blow up:

          - torque_saturated: the *applied* torque (read back from PyBullet
            after the step; see actuate_joint / torque_cap_for_joint) is
            at/near the motor's force limit. Under POSITION_CONTROL (see the
            2026-09-13 architecture-review note above actuate_joint) this
            reflects the constraint solver's own decision, not a
            Python-computed PD output hitting a clamp.
          - at_lower_limit / at_upper_limit: the joint is sitting on its
            changeDynamics jointLowerLimit/jointUpperLimit stop.
          - parent_contact_penetration_m: how deep (in meters) this link is
            currently interpenetrating its own parent link, from
            p.getContactPoints self-collision data -- nonzero here is the
            other hypothesized cause (the child sphere swinging back through
            its parent because nothing bounds the joint's range of motion
            to the geometry -- see the θ_max clamp this file is moving
            towards).
          - max_self_contact_penetration_m: worst self-contact penetration
            anywhere on the robot this step (adjacent or not), so a chain
            folding on itself further down shows up too even before that
            link's own parent pair is checked.
          - base_linear_speed / base_angular_speed: lets you scan the log
            for the step index where the base suddenly launches, then look
            at what every joint's columns say on that same step (and the
            few steps before it, since the triggering contact/saturation
            event usually precedes the visible launch by a step or two).
          - base_z: the base link's world height. Added 2026-09-13 (the
            "floating" investigation) -- none of the columns above can
            distinguish "settled on the ground" from "hovering", only
            base_z can. Read alongside ground_contact_penetration_m /
            max_ground_contact_penetration_m (also added then) to tell
            "still touching the ground while shaking" apart from "airborne".
          - genome_limits_were_inverted: True if this joint's raw evolved
            lower_limit/upper_limit arrived with lower > upper and had to be
            sorted back into a valid interval (see the "validate/repair the
            evolved range itself" comment in
            _resolve_body_placements_and_prune). An inverted range, left
            unrepaired, would silently freeze this joint's ANN input to a
            constant, permanently-wrong target every step -- logged here so
            a run that still behaves strangely can be checked against this
            column directly instead of reverse-engineered from lower_limit/
            upper_limit alone.

        Does nothing (and step() does not call this) unless the world was
        constructed with diagnostics_path set.

        step_label: overrides the "step" column (defaults to self.time_step,
            the existing scored-episode counter). settle() passes its own
            negative, settle-local counter here so settle-phase rows never
            collide with scored-phase step numbers.
        phase: written as the final "phase" column -- "scored" (default,
            what step() has always logged) or "settle" (see settle()).
        """
        # Per-link (parent-adjacent) and global self-contact penetration
        # depths for this step. contact[8] is contactDistance; negative
        # means the two shapes are currently interpenetrating by that many
        # meters, which is what we want to log, not just "touching".
        parent_contact_penetration = {
            idx: 0.0 for idx in range(len(self.link_parent_index))
        }
        max_self_contact_penetration = 0.0

        self_contacts = p.getContactPoints(
            bodyA=self.robot_id, bodyB=self.robot_id, physicsClientId=self.client
        )
        for contact in self_contacts:
            link_a, link_b = contact[3], contact[4]
            contact_distance = contact[8]
            if contact_distance >= -CONTACT_PENETRATION_EPS:
                continue  # not actually penetrating, just touching/near

            penetration = -contact_distance
            max_self_contact_penetration = max(max_self_contact_penetration, penetration)

            # Is this specific contact between a link and its own immediate
            # parent (the case the θ_max range-of-motion clamp targets)?
            parent_of_a = self.link_parent_index[link_a] if link_a >= 0 else -1
            parent_of_b = self.link_parent_index[link_b] if link_b >= 0 else -1
            if link_a >= 0 and parent_of_a == link_b:
                parent_contact_penetration[link_a] = max(
                    parent_contact_penetration[link_a], penetration
                )
            if link_b >= 0 and parent_of_b == link_a:
                parent_contact_penetration[link_b] = max(
                    parent_contact_penetration[link_b], penetration
                )

        # Ground contact penetration, per link (keyed the same way as
        # parent_contact_penetration above; -1 is the base) and globally.
        # Added for the "floating" investigation -- lets a future run show
        # directly whether a shaking segment is still touching the ground
        # (penetrating/re-penetrating it every step) or has actually left it.
        ground_contact_penetration = {
            idx: 0.0 for idx in range(len(self.link_parent_index))
        }
        base_ground_contact_penetration = 0.0
        max_ground_contact_penetration = 0.0
        ground_contacts = p.getContactPoints(
            bodyA=self.robot_id, bodyB=self.ground_id, physicsClientId=self.client
        )
        for contact in ground_contacts:
            link_a = contact[3]  # link index on self.robot_id (bodyA); -1 = base
            contact_distance = contact[8]
            if contact_distance >= -CONTACT_PENETRATION_EPS:
                continue
            penetration = -contact_distance
            max_ground_contact_penetration = max(max_ground_contact_penetration, penetration)
            if link_a >= 0:
                ground_contact_penetration[link_a] = max(
                    ground_contact_penetration[link_a], penetration
                )
            else:
                base_ground_contact_penetration = max(base_ground_contact_penetration, penetration)

        base_position, _ = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.client
        )
        base_z = float(base_position[2])

        base_linear_velocity, base_angular_velocity = p.getBaseVelocity(
            self.robot_id, physicsClientId=self.client
        )
        base_linear_speed = float(np.linalg.norm(base_linear_velocity))
        base_angular_speed = float(np.linalg.norm(base_angular_velocity))

        # CTRNN neuron-state summary (see NEURON_TIME_CONSTANT above) --
        # one scalar pair per step, repeated on every joint row that step,
        # same convention as base_z/base_linear_speed above. Lets a run be
        # scanned directly for "still integrating/oscillating" (nonzero,
        # varying rms) vs. "frozen" (flat) neuron activity.
        if self.neuron_state:
            neuron_state_rms = float(np.sqrt(np.mean(np.square(self.neuron_state))))
            neuron_state_max_abs = float(np.max(np.abs(self.neuron_state)))
        else:
            neuron_state_rms = 0.0
            neuron_state_max_abs = 0.0

        for joint in self.joint_parts:
            pybullet_joint_idx = self.joint_indices_map[joint.id]
            state = self.last_joint_states.get(joint.id, {})

            position = state.get("position")
            velocity = state.get("velocity")
            applied_torque = state.get("applied_torque")
            target_angle = state.get("motor_command")
            torque_cap = state.get("torque_cap")

            # Under POSITION_CONTROL there is no separate "commanded torque"
            # to read back before the solver acts (see actuate_joint) --
            # "saturated" now means the *applied* torque (read back from
            # PyBullet after the step) is at/near the motor's force limit,
            # not that a Python-computed PD output hit its own clamp.
            torque_saturated = (
                applied_torque is not None
                and torque_cap is not None
                and torque_cap > 0
                and abs(applied_torque) >= 0.99 * torque_cap
            )

            try:
                lower_limit = float(joint.lower_limit)
                upper_limit = float(joint.upper_limit)
            except (TypeError, ValueError):
                lower_limit = upper_limit = None

            at_lower_limit = (
                lower_limit is not None
                and position is not None
                and position <= lower_limit + JOINT_LIMIT_EPS
            )
            at_upper_limit = (
                upper_limit is not None
                and position is not None
                and position >= upper_limit - JOINT_LIMIT_EPS
            )

            self._diag_writer.writerow([
                step_label if step_label is not None else self.time_step,
                joint.id, pybullet_joint_idx,
                position, velocity, applied_torque,
                target_angle, torque_cap, torque_saturated,
                lower_limit, upper_limit, at_lower_limit, at_upper_limit,
                getattr(joint, 'genome_limits_were_inverted', False),
                parent_contact_penetration.get(pybullet_joint_idx, 0.0),
                max_self_contact_penetration,
                ground_contact_penetration.get(pybullet_joint_idx, 0.0),
                max_ground_contact_penetration,
                base_z, base_linear_speed, base_angular_speed,
                neuron_state_rms, neuron_state_max_abs,
                phase,
                int(sum(self.sensor_contact_state)), int(sum(self.sensor_touches)),
                "fixed" if getattr(joint, 'is_rigid', False) else "revolute",
                getattr(joint, 'fixed_angle', 0.0) if getattr(joint, 'is_rigid', False) else "",
            ])

        self._diag_file.flush()


    def get_body_position(self, body_id):
        """Get position of a body inside the robot multibody"""
        if body_id in self.bodies:
            # find the body index
            index = self.bodies[body_id]

            # if the body is the base body
            if index == -1:
                position, _ = p.getBasePositionAndOrientation(
                    self.robot_id, 
                    physicsClientId=self.client
                )

            # if the body is a child body
            else:
                link_state = p.getLinkState(
                    self.robot_id,
                    index,
                    physicsClientId=self.client
                )
                position = link_state[0]

            # return the position
            return position
        return None
    


    def save_position(self, output_file, completed): ###
        """
        Save final position of first body
        Only calculates distance if completed flag is True

        Distance is measured from (self.origin_x, self.origin_y), not from
        world (0, 0). settle() re-anchors that reference point to wherever
        the robot actually came to rest after its passive pre-episode
        settle, so this is the scored episode's displacement from its real
        starting point. If settle() was never called, origin_x/origin_y
        stay at their __init__ default of (0.0, 0.0), so this is identical
        to the old world-origin behavior -- no change for any caller that
        doesn't use settle().
        """
        distance = 0.0
        if self.robot_id is not None and completed:
            # Get first body position
            pos, _ = p.getBasePositionAndOrientation(
                self.robot_id,
                physicsClientId=self.client
            )

            # Calculate distance from the (possibly settle-re-anchored)
            # origin (A^2 + B^2 = C^2)
            distance = math.sqrt(
                (pos[0] - self.origin_x) ** 2 + (pos[1] - self.origin_y) ** 2
            )
        
        output_path = Path(output_file)

        # create the file if it doesn't exist, otherwise overwrite
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Write to file
        with open(output_path, 'w') as f:
            f.write(f"{distance}\n")
        
        return distance
    



    def disconnect(self):
        """
        Clean up PyBullet connection
        """
        if self._diag_file is not None:
            self._diag_file.close()
            self._diag_file = None
            self._diag_writer = None
        p.disconnect(physicsClientId=self.client)