"""
PyBullet physics engine for the EvoDevo robots: body building, muscles, touch sensors,
CTRNN controller, settle and fitness. 

Author: James Hatch
"""

# ---- Imports ----
from pathlib import Path

import pybullet as p
import pybullet_data
import numpy as np
import math
import csv
from collections import deque
import os as _os_s


# ---- CONSTANTS ----

# -- SENSOR VARIABLES [Phasic (action potential) sensors; cone-shaped; graded output clipped between [0,1]]
SENSOR_RECEPTIVE_HALF_ANGLE = math.radians(float(_os_s.environ.get("SENSOR_HALF_ANGLE_DEG", "30")))  # sensor angle (30 as default)
SENSOR_RECEPTIVE_COS = math.cos(SENSOR_RECEPTIVE_HALF_ANGLE)                                         # sensor cone radius / hypotenuse
SENSOR_CONTACT_MARGIN = 0.005                                                                        # margin needed for contact
SENSOR_MODE = _os_s.environ.get("SENSOR_MODE", "phasic")                                             # sensor mode (phasic (pulsing action-potential) as default over tonic (on/off))
SENSOR_PULSE_STEPS = 3                                                                               # sensor pulse steps (defined here for graded load sensing over time)

# -- BODIES [spheres with scaling limits/constants]
DENSITY = 1.9098593171      
BODY_MASS_SCALE = float(_os_s.environ.get("BODY_MASS_SCALE", "1.0"))         # mass multiplier, scales with intertia (default of 1.0)
SEGMENT_SIZE_RATIO = float(_os_s.environ.get("SEGMENT_SIZE_RATIO", "0"))     # body size ratio (prevents child size from varying drastically from the parent during development) (default of off, 0.0)
FRICTION = 0.8                                                               # (sliding) friction                          
ROLLING_FRICTION = 0.5                                                       # rolling friction

# -- MOTORS/JOINTS [DT Impulse; max speed clamps]
MOTOR_MAX_IMPULSE = 0.4                                                                         # max motor impulse (max change in momentum)
DT = 1.0 / 60.0                                                                                 # discrete time (sectioned on instances where impulse is calculated)
BASE_TORQUE_CONSTANT = MOTOR_MAX_IMPULSE / DT                                                   # base rotational force
MAX_MOTOR_SPEED = 6.0                                                                           # maximum speed at which a motor can turn in rad/s
JOINT_DAMPING = 0.5                                                                             # resistive force applied to a joint in motion
JOINT_SPEED_BACKSTOP = float(_os_s.environ.get("JOINT_SPEED_BACKSTOP", str(MAX_MOTOR_SPEED)))   # a joint speed backstop that defauts to the max motor speed

# -- CONTROLLER [CTRNN]
NEURON_TIME_CONSTANT = 0.1                                                  # neuron change in weights over time
NEURON_BIAS = 0.0                                                           # neuron bias (centered around 0)
# Neuron Noise Variables - neural noise (Ornstein-Uhlenbeck - random walks converging on a value); resulting Diff EQs are solved using Euler-Maruyama
NEURON_NOISE_SD = float(_os_s.environ.get("NEURON_NOISE_SD", "0.1"))        # noise differences (defaults to 0.1)
NEURON_NOISE_TAU = float(_os_s.environ.get("NEURON_NOISE_TAU", "0"))        # noise time constant (kept low; defaults to 0)
NOISE_STREAM_ID = 1                                                         # used in conjunction with seeds to keep runs of the same seed identical
NEURON_TAU_MIN_STEPS = 2.0                                                  # ___
NEURON_SELF_GAIN = float(_os_s.environ.get("NEURON_SELF_GAIN", "1.0"))            # neuron self-connection used for slow-neuron creation
NEURON_SUBSTEPS = _os_s.environ.get("NEURON_SUBSTEPS", "1").strip().lower()       # neural integration substeps (defaults to '1'); also allows 'auto' (smallest substep value that keeps the learning rate below 0.2)
NEURON_SUBSTEP_TARGET = 0.2                                                       # the target learning rate (dt/neuron_substeps * ) ___
NEURON_SUBSTEP_MAX = 64                                                           # the maximum number of substeps (to cap NEURON_SUBSTEPS) ___
NEURON_TAU_CYCLE = [float(x) for x in _os_s.environ.get("NEURON_TAU_CYCLE", "").split(",") if x.strip()]     # ___

# -- MOTOR FUNCTION [hill-force compliant, passive stiffness, position-controlled]
JOINT_LIMIT_FORCE_STIFFNESS = 20.0                                                              # the passive limit force of a joint's muscle (a multiple of the torque cap)
POSITION_GAIN = 0.7  # max position gain in one time step
VELOCITY_GAIN = 1.0 # max velocity gain in one time step

# Muscle activation: each motorised joint has an antagonist pair whose activation follows
# excitation with tau_act / tau_deact (size-scaled).
MUSCLE_ACTIVATION_ENABLED = True
# MUSCLE_EXCITATION: 'binary' (default) excites the pushing muscle fully; 'graded' sets
# excitation = clip(drive / max speed, -1, 1).
MUSCLE_EXCITATION = _os_s.environ.get("MUSCLE_EXCITATION", "binary").strip().lower()
EXCITATION_SAT_SPEED = MAX_MOTOR_SPEED
# SERVO_GAIN_IN_TIME=1 scales PyBullet's per-step positionGain with dt so the servo time
# constant is fixed in seconds (identical at 1/60 s).
SERVO_GAIN_IN_TIME = _os_s.environ.get("SERVO_GAIN_IN_TIME", "0") == "1"



# ------------ HILL FORCE ------------
# Hill force-velocity: calcualtes velocity depending on either concentric (contracting) force (1-u)/(1+u/k) or 
# eccentric (expanding) force rising to HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO where u = speed / HILL_VMAX
# (muscles bonus when lengthening, muscle penalty when contracting, )
HILL_ENABLED = _os_s.environ.get("HILL_FV", "1") != "0"     # whether the motors use hill force (default) or not
HILL_VMAX = 6.0                                 # max velocity of muscle contraction
HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO = 1.5    # the ratio of forces indicating the max force when a muscle is expanded is 50% more powerful than at rest
HILL_K = 0.25                                   # the ratio indicating the rate at which the contraction penalties build
HILL_ECCENTRIC_HALF_V_RATIO = 0.05              # the ratio indicating the rate at which the eccentric bonus builds (point at which a muscle has half of its eccentric bonus relative to VMAX)
# HILL_IMPLICIT=1: the force ceiling solves F = T*g(w_end), w_end = w + dt*(F - L)/I (backward
# Euler), using the joint's effective inertia I and estimated load L.
HILL_IMPLICIT = _os_s.environ.get("HILL_IMPLICIT", "0") == "1"
HILL_LIMIT_TOL = 0.01   # rad: within this of a joint limit counts as at the limit

def muscle_time_constants(
        body_size,                                              # float: size of body
        reference_body_size = 1.0,                              # float: unaltered size of the standard body (no +/- codons)
        muscle_activation_time_constant_reference = 0.030,      # float: how quickly bodies of the reference size switch on (ms)
        muscle_deactivation_time_constant_reference = 0.060,    # float: how quickly bodies of the reference size relaxes (ms)
        activation_size_exponent = 0.5                          # float: exponent used to determine how size slows a muscle
        ):
    """returns (tau_activation, tau_deactivation) in seconds for a muscle of the given size."""
    scale = (body_size / reference_body_size) ** activation_size_exponent
    return (muscle_activation_time_constant_reference * scale), (muscle_deactivation_time_constant_reference * scale)


def activation_step(
        activation,         # float: current muscle activation value [0,1]
        excitation,         # float: muscle controller command [0,1]
        tau_activation,     # float: time constant of muscle activation
        tau_deactivation,   # float: time constant for muscle deactivation
        dt = (1/60)         # float: the time step (defaults to 1/60)
        ):  
    """Uses either activation or deactivation time constant to return a new neuron activation that moves towards a controller's goal across 1 time step; range of [0,1]"""
    tau = tau_activation if (excitation > activation) else tau_deactivation 
    return excitation + ((activation - excitation) * math.exp(-dt / tau))


def hill_force_fraction(
        push_direction,             # int: +1/-1 to indicate direction of movement; 0 for no preferred direction
        current_joint_velocity      # float: current (angular) velocity of a joint in rad/s 
        ):
    """Returns the fraction of the torque cap a muscle can produce given a current velocity and direction."""
    # allows the full force to be used when not using hill force or when push direction is 0
    if not HILL_ENABLED or push_direction == 0:
        return 1.0
    # otherwise calculate the fraction using the hill force calculation
    speeding_or_slowing = push_direction * current_joint_velocity   
    current_velocity_relative_to_max = abs(current_joint_velocity) / HILL_VMAX
    if speeding_or_slowing >= 0.0:
        if current_velocity_relative_to_max >= 1.0:
            # if speeding up, prevent any additional force if beyond the maximum hill force velocity
            return 0.0 
        # otherwise, return a muscle contraction calculation (concentric)
        return (1.0 - current_velocity_relative_to_max) / (1.0 + current_velocity_relative_to_max / HILL_K)
    # if slowing down, use the muscle stretch calculation (eccentric)
    return 1.0 + (HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO - 1.0) * current_velocity_relative_to_max / (current_velocity_relative_to_max + HILL_ECCENTRIC_HALF_V_RATIO)


def hill_force_slope(
        push_direction,         # int: +1/-1 to indicate direction of movement; 0 for no preferred direction
        current_joint_velocity  # float: current (angular) velocity of a joint in rad/s 
        ):
    """Returns the slope (rad/s) produced by hill force - reduces as contraction speed rises, increases as lengthening speed rises."""
    # see comments from hill_force_fraction
    if not HILL_ENABLED or push_direction == 0:
        return 0.0
    speeding_or_slowing = push_direction * current_joint_velocity
    current_velocity_relative_to_max = abs(current_joint_velocity) / HILL_VMAX
    if speeding_or_slowing >= 0.0:
        if current_velocity_relative_to_max >= 1.0:
            return 0.0
        return -(1.0 + 1.0 / HILL_K) / (HILL_VMAX * (1.0 + current_velocity_relative_to_max / HILL_K) ** 2)
    return -(HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO - 1.0) * HILL_ECCENTRIC_HALF_V_RATIO / (HILL_VMAX * (current_velocity_relative_to_max + HILL_ECCENTRIC_HALF_V_RATIO) ** 2)


def implicit_hill_force(
        activation_push,                       # float: activation of the pushing muscle returned by activation_step()
        activation_opp,                        # float: activation of the opposing muscle returned by activation_step()
        w0,                                    # float: directional velocity of the muscle at the start of the step
        load,                                  # float: how much forces are effecting the joint (determined by distance the joint moved on the previous step relative to torque)
        inertia,                               # float: effective inertia of the joint 
        torque_cap = BASE_TORQUE_CONSTANT,     # float: max amount of rotational force in 1 time step; defaults to the base torque constant
        dt = (1/60)                            # float: the time step (defaults to 1/60)
        ):
    """Calculates the muscle torque produced during a time step in the range [0, T * a_push * HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO] using backwards-euler 
    where [allowed muscle force = Time * net hill force fraction * (velocity at the end of the step)]"""
    # finding out how much torque should effect speed with the current inertia
    k = dt / inertia

    def net_hill_force_fraction(w):
        # calculating net hill force fraction at a given speed (speeding up - slowing down)
        return (activation_push * hill_force_fraction(1, w)) - (activation_opp * hill_force_fraction(-1, w))
    def residual(F):
        # calculates the difference between a guessed force and its hill-force-constrained forward calculation
        # uses the guessed force to estimate the change in velocity --> use change in velocity and hill curve to see the force produced at that speed --> subtract the original guess from that force
        return torque_cap * net_hill_force_fraction(w0 + k * (F - load)) - F

    # calculating the low and upper bounds of the force (the force must be between 0 and the full eccentric force)
    force_low = 0.0
    force_high = (torque_cap * activation_push * HILL_ECCENTRIC_MAX_FORCE_TO_REST_RATIO)
    # return the min or max force bounds if the end-of-step speed produced by the activation push is already enough to overpower inertia-conscious load
    if residual(force_low) <= 0.0:
        return force_low
    if residual(force_high) >= 0.0:
        return force_high

    # bounds the force for the start of step speed 
    F = min(max(torque_cap * net_hill_force_fraction(w0), force_low), force_high)
    # 60 steps of inching closer to the most optimal force value
    for _ in range(60):
        new_residual = residual(F)
        if new_residual > 0.0:
            force_low = F
        else:
            force_high = F
        if force_high - force_low <= 1e-10 * torque_cap:
            break
        w = w0 + k * (F - load)
        new_residual_slope = torque_cap * k * ((activation_push * hill_force_slope(1, w)) + (activation_opp * hill_force_slope(-1, w))) - 1.0
        F_new = F - (new_residual / new_residual_slope)
        F = F_new if (force_low < F_new < force_high) else 0.5 * (force_low + force_high)
    # return the average of the whittled down upper and lower bounds (or just the last working F if the gap is too big)
    return (0.5 * (force_low + force_high)) if (force_high - force_low <= 1e-10 * torque_cap) else F

# ------------ HILL FORCE ------------



# <___________________________________________________________

# motor reference
REFERENCE_SIZE = 1.0
REFERENCE_MOMENT_ARM = REFERENCE_SIZE

# Muscle strength calibration: 8x the legacy reference force lets a joint hold a same-size limb
# against gravity up to about size 2.3.
MUSCLE_STRENGTH_SCALE = 8.0
REFERENCE_MUSCLE_FORCE = MUSCLE_STRENGTH_SCALE * BASE_TORQUE_CONSTANT / REFERENCE_MOMENT_ARM

# spawn overlap handling
BODY_OVERLAP_TOLERANCE = 1e-4
SIBLING_MIN_GAP_FRACTION = 0.03   # clearance epsilon, as a fraction of the smaller radius in a pair
# Joint gap between parent and child surfaces, as a fraction of the smaller radius.
JOINT_GAP_FRACTION = 0.12
SIBLING_OFFSET_STEP = 0.1        # how much the offset multiplier grows per retry
MAX_SIBLING_OFFSET_MULT = 3.0    # cap; beyond this the joint/subtree is pruned instead

# Limb overlap policy: 'remove' prunes a limb that would overlap an already-placed body;
# 'push_siblings' moves it outward first.
LIMB_OVERLAP_POLICY = "remove"
# NEW (2026-11-11): LIMB_OVERLAP_POLICY is switchable by env var. 'relocate': a limb whose
# requested mount direction would overlap an already-placed body is moved to the nearest
# free direction on its parent instead of being pruned (pruned only if none is free).
# Candidate directions must (a) lie at least RELOCATE_EXCLUSION_RAD from the parent's other
# limb mounts and from the parent's own attachment point (the limb-bud lateral-inhibition
# rule of multi_evodevo/subpart.py, 45 deg) and (b) keep the limb at least
# RELOCATE_CLEARANCE_FRACTION x the smaller radius away from every placed body at rest.
# The relocated limb is rotated rigidly (its sub-limbs, hinge axes and sensor directions
# turn with it), so its own shape and the perpendicular-hinge rule are kept. Limbs that fit
# at their requested direction are placed exactly as under 'remove'.
# Biological reading: a limb bud cannot grow into occupied space; it forms at the nearest
# site where lateral inhibition and space allow.
LIMB_OVERLAP_POLICY = _os_s.environ.get("LIMB_OVERLAP_POLICY", LIMB_OVERLAP_POLICY)
RELOCATE_EXCLUSION_RAD = math.pi / 4
RELOCATE_CLEARANCE_FRACTION = JOINT_GAP_FRACTION
# NEW (2026-11-11b): RELOCATE_CLEARANCE='swept' requires a relocated limb (and every limb in a
# relocated subtree) to keep that clearance across its whole hinge range, not only at rest:
# its sphere is sampled at RELOCATE_SWEEP_SAMPLES angles over the (clamped) range plus 0, and
# every sample must clear every other placed body's samples (ancestors' rest positions only).
# Limbs that were never moved are checked only against moved ones, so robots without
# relocation are built exactly as under 'remove'. Default 'swept'; 'rest' = the first version
# (2026-11-11), kept only for comparison: it lets limbs press together and inject energy.
RELOCATE_CLEARANCE = _os_s.environ.get("RELOCATE_CLEARANCE", "swept").strip().lower()
RELOCATE_SWEEP_SAMPLES = 7
RELOCATE_MAX_TRIES = 400


def _sweep_centers(pivot, center, axis, lo, hi, n=RELOCATE_SWEEP_SAMPLES):
    """NEW (2026-11-11b): centres of a limb's sphere rotated about its hinge (through pivot)
    to n angles spanning [lo, hi], plus its rest angle 0."""
    axis = np.asarray(axis, float); norm = np.linalg.norm(axis)
    v = np.asarray(center, float) - np.asarray(pivot, float)
    if norm < 1e-9:
        return np.asarray(center, float)[None, :]
    a = axis / norm
    out = []
    for t in np.unique(np.concatenate([np.linspace(lo, hi, n), [0.0]])):
        c, s_ = math.cos(t), math.sin(t)
        out.append(np.asarray(pivot, float) + v * c + np.cross(a, v) * s_ + a * np.dot(a, v) * (1 - c))
    return np.array(out)


def _limb_swing_range(joint, mount_dir, parent_radius, child_radius, joint_gap, gap):
    """NEW (2026-11-11b): the hinge range the engine will allow this limb (the same
    range-of-motion clamp create_robot applies), for sweep sampling."""
    lo, hi = sorted((float(joint.lower_limit), float(joint.upper_limit)))
    axis = np.array([joint.ax, joint.ay, joint.az], float); n = np.linalg.norm(axis)
    if n < 1e-9:
        return lo, hi
    safe = COLLISION_RADIUS_SCALE * (parent_radius + child_radius) + gap
    tm = _max_safe_swing_angle(parent_radius, child_radius + joint_gap, float(np.dot(axis / n, mount_dir)), safe)
    return _clamp_range_to_safe_swing(lo, hi, tm)


def _fibonacci_dirs(n=2000):
    """NEW (2026-11-11): n near-uniform unit directions (candidate limb mounts)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


_RELOCATE_DIRS = _fibonacci_dirs()


def _rotation_between(a, b):
    """NEW (2026-11-11): rotation matrix taking unit vector a onto unit vector b."""
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if c < -1.0 + 1e-9:
        # antiparallel: rotate pi about any axis perpendicular to a
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6: perp = np.cross(a, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return 2.0 * np.outer(perp, perp) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)

# diagnostics (see step()/_record_diagnostics): tolerances used only for
# flagging "at limit" / "in contact" in the log, not for any physics
JOINT_LIMIT_EPS = 1e-3          # rad; within this of lower/upper_limit counts as "at limit"
CONTACT_PENETRATION_EPS = 1e-6  # m; contact distances more negative than -this count as penetrating

# Passive pre-episode settle: run until the robot is at rest before scoring, so it starts from a
# low-potential-energy pose.
SETTLE_MAX_STEPS = 400                  # hard cap; ~1.3-2x the ~100-300 steps a
                                         # fall was observed to take empirically
SETTLE_LINEAR_VELOCITY_THRESHOLD = 0.02   # m/s; base linear speed below this counts as "at rest"
SETTLE_ANGULAR_VELOCITY_THRESHOLD = 0.02  # rad/s; base angular speed and every joint's own
                                           # angular velocity below this counts as "at rest"
SETTLE_STABLE_STEPS_REQUIRED = 30       # consecutive steps under threshold before
                                         # Settle holds the opening posture with the motors;
                                         # optional perturb-and-re-settle and penetration
                                         # rejection (experiment switches).
SETTLE_HOLDS_POSTURE = True
SETTLE_PERTURB = _os_s.environ.get("SETTLE_PERTURB", "0") == "1"   # experiment switch, see settle()
SETTLE_KICK_MAX_STEPS = int(_os_s.environ.get("SETTLE_KICK_MAX_STEPS", "900"))  # cap per re-settle pass
SETTLE_REJECT_PENETRATION = _os_s.environ.get("SETTLE_REJECT_PENETRATION", "0") == "1"
SETTLE_PENETRATION_FRACTION = float(_os_s.environ.get("SETTLE_PENETRATION_FRACTION", "0.05"))  # of the smaller radius
SETTLE_DRIFT_TOL = float(_os_s.environ.get("SETTLE_DRIFT_TOL", "0.02"))  # max base movement per 1 s chunk counted as rest
SETTLE_TILT_RAD = math.radians(float(_os_s.environ.get("SETTLE_TILT_DEG", "3")))  # rigid tilt before re-settling

# Collision radius = body size (the old 0.95 margin let spheres swing through each other).
COLLISION_RADIUS_SCALE = 1.0  # collision spheres match true body size (was 0.95)

# A joint whose geometrically safe swing is smaller than this (rad) is locked at its rest angle.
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

        # Set when the geometric range-of-motion clamp narrowed the evolved range (for
        # diagnostics).
        self.geometric_theta_max = None
        self.evolved_lower_limit = None
        self.evolved_upper_limit = None

        # Set when the evolved range arrived inverted (lower > upper) and was sorted.
        self.genome_limits_were_inverted = False

        # Genome-rigid joint (lower == upper): built as JOINT_FIXED at its clamped lock angle.
        self.is_rigid = False
        self.fixed_angle = 0.0
        self.fixed_angle_fell_back = False

        # Raw geometry recorded by the range-of-motion clamp, for diagnostics.
        self.clamp_diag_parent_radius = None
        self.clamp_diag_child_radius = None
        self.clamp_diag_axis_dot_mount = None  # None when the hinge axis was zero-length
        self.clamp_diag_theta_max = None

        # Pivot-to-child-centre distance recorded by the clamp, for diagnostics.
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


# Rolling resistance (ROLL_MODE): 'legacy' constant, 'crr' mu_r = ROLL_CRR*R (size-invariant),
# 'hertz' mu_r = ROLL_CRR*R^(4/3); SPIN_FRAC adds torsional friction.
import os as _os
ROLL_MODE = _os.environ.get("ROLL_MODE", "legacy")
ROLL_CRR = float(_os.environ.get("ROLL_CRR", "0.25"))
SPIN_FRAC = float(_os.environ.get("SPIN_FRAC", "0"))
GROUND_LATERAL_DEFAULT = 0.5   # PyBullet plane default; enters the product

def _rolling_length(radius):
    if ROLL_MODE == "crr":
        return ROLL_CRR * radius
    if ROLL_MODE == "hertz":
        return ROLL_CRR * radius ** (4.0 / 3.0)
    return ROLLING_FRICTION * GROUND_LATERAL_DEFAULT

def _rolling_friction_for_radius(radius):
    """Per-link rollingFriction so that the ground-contact torque limit is
    _rolling_length(radius) * N."""
    if ROLL_MODE == "legacy":
        return ROLLING_FRICTION
    return _rolling_length(radius) / GROUND_LATERAL_DEFAULT

def _spinning_friction_for_radius(radius):
    return SPIN_FRAC * _rolling_length(radius) / GROUND_LATERAL_DEFAULT


def _biological_torque_cap(size):
    """Size^3 muscle torque law: force ~ size^2 (cross-section) times moment arm ~ size."""
    scale = size / REFERENCE_SIZE
    muscle_force = REFERENCE_MUSCLE_FORCE * (scale ** 2)
    moment_arm = REFERENCE_MOMENT_ARM * scale
    return muscle_force * moment_arm


def _clamp_range_to_safe_swing(lower, upper, theta_max):
    """Fit an evolved [lower, upper] range inside the safe window [-theta_max, theta_max],
    preserving as much width as possible."""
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
    """Largest symmetric hinge swing that keeps the child sphere's centre at least
    safe_distance from the parent's centre."""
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
        # Contact points this step, per (body, link): list of (world point, contact distance).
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
        """Initialise the PyBullet world (gravity, timestep, GUI/headless, optional
        diagnostics CSV, neural-noise seed)."""
        # Connect to PyBullet (GUI or DIRECT mode... we need headless for most cases)
        # Most information taken from: https://docs.google.com/document/d/10sXEhzFRSnvFcl3XxNGhnD4N2SedqwdAvK3dsihxVUA/edit?tab=t.0
        if headless:
            self.client = p.connect(p.DIRECT)
        else:
            self.client = p.connect(p.GUI)

        # Solver settings: more iterations, and split impulse so penetration recovery doesn't
        # leak into body velocity.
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

        # Persistent CTRNN neuron state.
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
        self._hill_prev_velocity = {}
        self._mm_movable = None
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

        # Horizontal reference point that save_position() measures distance from (re-anchored
        # after settle).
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
        # NEW (2026-11-11, 'relocate'): rigid rotation applied to each body's limb (None =
        # unrotated), the mount directions already used on each parent, the direction from
        # each body to its own attachment pivot, and which mounts were relocated
        body_rot = {b.id: None for b in body_blueprints}
        placed_dirs = {b.id: [] for b in body_blueprints}
        relocated_dirs = {b.id: [] for b in body_blueprints}
        attach_dir = {}
        relocated_count = 0
        # NEW (2026-11-11b, swept clearance): swing samples of placed limbs, each body's
        # ancestors, and the bodies whose position relocation changed
        sweep_samples = {}
        ancestors = {}
        moved_ids = set()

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
                if SEGMENT_SIZE_RATIO > 0:
                    # developmental size bound (see SEGMENT_SIZE_RATIO)
                    lo, hi = parent_radius / SEGMENT_SIZE_RATIO, parent_radius * SEGMENT_SIZE_RATIO
                    if not lo <= child_blueprint.size <= hi:
                        child_blueprint.evolved_size = child_blueprint.size
                        child_blueprint.size = min(max(child_blueprint.size, lo), hi)
                child_radius = child_blueprint.size

                mount_dir = original_positions[child_id] - original_positions[parent_id]
                # NEW (2026-11-11): a limb inherits its parent limb's relocation rotation
                parent_rot = body_rot[parent_id]
                if parent_rot is not None:
                    mount_dir = parent_rot @ mount_dir
                    joint.ax, joint.ay, joint.az = (parent_rot @ np.array([joint.ax, joint.ay, joint.az], float)).tolist()
                body_rot[child_id] = parent_rot
                norm = np.linalg.norm(mount_dir)
                if norm < 1e-9:
                    # Degenerate blueprint (child coincides with parent): fall back to the joint
                    # axis as the mount direction.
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
 
                if LIMB_OVERLAP_POLICY in ("remove", "relocate"):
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
 
                # NEW (2026-11-11, 'relocate'): the requested direction must also respect the
                # 45-deg limb-bud zone of any sibling that was relocated next to it
                if (LIMB_OVERLAP_POLICY == "relocate" and accepted_center is not None
                        and relocated_dirs[parent_id]
                        and max(float(np.dot(mount_dir, d)) for d in relocated_dirs[parent_id])
                        > math.cos(RELOCATE_EXCLUSION_RAD)):
                    accepted_center = None
                # NEW (2026-11-11b): swept clearance (see RELOCATE_CLEARANCE)
                swept = LIMB_OVERLAP_POLICY == "relocate" and RELOCATE_CLEARANCE == "swept"
                relocated_this = False
                if swept:
                    ancestors.setdefault(parent_id, set())
                    lo_s, hi_s = _limb_swing_range(joint, mount_dir, parent_radius, child_radius, joint_gap, gap)
                    anc = ancestors[parent_id] | {parent_id}
                    def _sweep_ok(center, pivot_, axis_, only_moved):
                        S = _sweep_centers(pivot_, center, axis_, lo_s, hi_s)
                        for oid, opos in visited.items():
                            if oid == parent_id or (only_moved and oid not in moved_ids):
                                continue
                            orad = body_map[oid].size
                            O = opos[None, :] if oid in anc else sweep_samples.get(oid, opos[None, :])
                            need = child_radius + orad + RELOCATE_CLEARANCE_FRACTION * min(child_radius, orad)
                            if np.min(np.linalg.norm(S[:, None, :] - O[None, :, :], axis=2)) < need:
                                return False
                        return True
                    if accepted_center is not None and not _sweep_ok(
                            accepted_center, parent_center + mount_dir * parent_radius,
                            np.array([joint.ax, joint.ay, joint.az], float),
                            only_moved=(parent_rot is None)):
                        accepted_center = None
                # NEW (2026-11-11, 'relocate'): search the nearest free direction
                if LIMB_OVERLAP_POLICY == "relocate" and accepted_center is None:
                    C = _RELOCATE_DIRS
                    ok = np.ones(len(C), dtype=bool)
                    excluded = placed_dirs[parent_id] + ([attach_dir[parent_id]] if parent_id in attach_dir else [])
                    if excluded:
                        ok &= (C @ np.array(excluded).T).max(axis=1) <= math.cos(RELOCATE_EXCLUSION_RAD)
                    centers = parent_center + C * base_distance
                    for obs_center, obs_radius in obstacles:
                        need = child_radius + obs_radius + RELOCATE_CLEARANCE_FRACTION * min(child_radius, obs_radius)
                        ok &= np.linalg.norm(centers - np.asarray(obs_center), axis=1) >= need
                    chosen = None
                    if ok.any():
                        cand = np.flatnonzero(ok)
                        order = cand[np.argsort(-(C[cand] @ mount_dir), kind='stable')]
                        axis0 = np.array([joint.ax, joint.ay, joint.az], float)
                        for idx in (order[:RELOCATE_MAX_TRIES] if swept else order[:1]):
                            Qc = _rotation_between(mount_dir, C[idx])
                            if swept and not _sweep_ok(centers[idx], parent_center + C[idx] * parent_radius,
                                                       Qc @ axis0, only_moved=False):
                                continue
                            chosen = (idx, Qc)
                            break
                    if chosen is not None:
                        best, Q = chosen
                        new_dir = C[best]
                        relocated_this = True
                        body_rot[child_id] = Q if parent_rot is None else Q @ parent_rot
                        joint.ax, joint.ay, joint.az = (Q @ np.array([joint.ax, joint.ay, joint.az], float)).tolist()
                        joint.relocated_by_rad = float(math.acos(max(-1.0, min(1.0, float(np.dot(mount_dir, new_dir))))))
                        mount_dir = new_dir
                        accepted_center = centers[best]
                        relocated_dirs[parent_id].append(new_dir)
                        relocated_count += 1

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

                # Range-of-motion clamp: limit the hinge range so the child sphere can never
                # swing into its parent.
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

                # Record the clamp geometry on the joint (diagnostics).
                joint.clamp_diag_parent_radius = parent_radius
                joint.clamp_diag_child_radius = child_radius
                joint.clamp_diag_axis_dot_mount = cos_axis_mount
                joint.clamp_diag_theta_max = theta_max
                joint.clamp_diag_child_pivot_offset = r_off

                # Repair inverted evolved ranges (lower > upper) by sorting them, and mark zero-
                # width ranges as rigid joints.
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
                placed_dirs[parent_id].append(mount_dir)      # NEW (2026-11-11, 'relocate')
                if swept:                                     # NEW (2026-11-11b, swept clearance)
                    lo_f, hi_f = _limb_swing_range(joint, mount_dir, parent_radius, child_radius, joint_gap, gap)
                    sweep_samples[child_id] = _sweep_centers(pivot, accepted_center,
                                                             np.array([joint.ax, joint.ay, joint.az], float), lo_f, hi_f)
                    ancestors[child_id] = ancestors[parent_id] | {parent_id}
                    if relocated_this or parent_rot is not None:
                        moved_ids.add(child_id)
                attach_dir[child_id] = -mount_dir            # NEW (2026-11-11, 'relocate')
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
            # NEW (2026-11-11, 'relocate')
            "relocated_count": relocated_count,
            "body_rotations": {bid: R for bid, R in body_rot.items() if R is not None and bid in visited},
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
 
        # deal with parts (sensors) that were eliminated
        kept_body_ids = {b.id for b in body_blueprints}
        sensor_blueprints = [s for s in sensor_blueprints if s.body_id in kept_body_ids]
        # NEW (2026-11-11, 'relocate'): sensors turn with a relocated limb
        self.relocated_limb_count = sibling_report.get("relocated_count", 0)
        self.pruned_limb_count = sibling_report.get("pruned_joint_count", 0)
        for sensor in sensor_blueprints:
            R = sibling_report.get("body_rotations", {}).get(sensor.body_id)
            if R is not None:
                sensor.x, sensor.y, sensor.z = (R @ np.array([sensor.x, sensor.y, sensor.z], float)).tolist()
 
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
        base_mass = base_volume * DENSITY * BODY_MASS_SCALE

        # >>> debug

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

        # Links are created depth-first (PyBullet's own link order) over the breadth-first tree,
        # so recorded joint indices match PyBullet's.
        tree_children = {b.id: [] for b in body_blueprints}
        _seen = {base_blueprint.id}
        _bfs = deque([base_blueprint.id])
        while _bfs:
            _pid = _bfs.popleft()
            for joint in adjacency_list[_pid]:
                if joint.other_body in _seen:
                    continue
                _seen.add(joint.other_body)
                tree_children[_pid].append(joint)
                _bfs.append(joint.other_body)
        link_order = []
        _stack = [iter(tree_children[base_blueprint.id])]
        _parent_of_iter = [base_blueprint.id]
        while _stack:
            joint = next(_stack[-1], None)
            if joint is None:
                _stack.pop(); _parent_of_iter.pop()
                continue
            link_order.append((_parent_of_iter[-1], joint))
            _stack.append(iter(tree_children[joint.other_body]))
            _parent_of_iter.append(joint.other_body)

        for parent_id, joint in link_order:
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
            link_masses.append(child_volume * DENSITY * BODY_MASS_SCALE)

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


        # Create the multibody; genome-rigid joints are pre-rotated to their lock angle if that
        # pose doesn't overlap another body.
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

        # Link-order check (see "Link creation order" above): PyBullet's link
        # k must be the link created k-th here, or every per-index lookup
        # (joint_indices_map, self.bodies) addresses the wrong link.
        for _k, _parent in enumerate(link_parent_indices):
            _info = p.getJointInfo(self.robot_id, _k, physicsClientId=self.client)
            if _info[16] != _parent - 1 or _info[2] != link_joint_types[_k]:
                raise RuntimeError(
                    f"PyBullet re-ordered the robot's links (link {_k}: parent {_info[16]}, "
                    f"expected {_parent - 1}); per-index joint/body maps would be wrong")

        # Disable sleeping on every link (PyBullet's sleep state would freeze motors and
        # gravity).
        for _link_index in range(-1, p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            p.changeDynamics(
                self.robot_id, _link_index,
                activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING,
                physicsClientId=self.client
            )

        # Record parent-link mapping for diagnostics.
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


        # Joint limits, limit force and the velocity backstop for every free joint.
        for joint in self.joint_parts:
            if getattr(joint, 'is_rigid', False):
                continue  # JOINT_FIXED: no DOF, nothing to limit
            pybullet_idx = self.joint_indices_map[joint.id]
            child_size = self.bodies_by_id[joint.other_body].size
            limit_force = JOINT_LIMIT_FORCE_STIFFNESS * _biological_torque_cap(child_size)
            # Limits and maxJointVelocity must be set in separate changeDynamics calls
            # (combined, the limit is silently disabled).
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
                maxJointVelocity=JOINT_SPEED_BACKSTOP,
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
                rollingFriction = _rolling_friction_for_radius(
                    base_size if link_idx < 0 else link_body_sizes[link_idx]),
                spinningFriction = _spinning_friction_for_radius(
                    base_size if link_idx < 0 else link_body_sizes[link_idx]),
                physicsClientId = self.client
            )
        # Debug print: blueprint joint id -> PyBullet index, motor flag and any range clamping.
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

                # Clamp geometry for the debug print.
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
        self._hill_prev_velocity = {}   # HILL_IMPLICIT load estimate
        self._mm_movable = None         # mass-matrix cache (_joint_free_inertia)
        self._limits_by_idx = None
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
            tau_act, tau_deact = muscle_time_constants(size, 1.0)
            self.muscle_params[idx] = {"tau_act": tau_act, "tau_deact": tau_deact}
            self.muscle_activation[idx] = [0.0, 0.0]

    def _joint_limits_by_index(self):
        """{pybullet joint index: (lower, upper)} of the motorised free joints (cached)."""
        if getattr(self, '_limits_by_idx', None) is None:
            self._limits_by_idx = {
                self.joint_indices_map[j.id]: (float(j.lower_limit), float(j.upper_limit))
                for j in self.joint_parts
                if j.id in self.joint_indices_map and not getattr(j, 'is_rigid', False)}
        return self._limits_by_idx

    def _joint_free_inertia(self, joint_id):
        """Effective inertia of a joint with the rest of the robot free: 1/(M^-1)_jj of the
        floating-base mass matrix, assembled from body Jacobians (cached per pose)."""
        rid, c = self.robot_id, self.client
        if getattr(self, '_mm_movable', None) is None:
            n = p.getNumJoints(rid, physicsClientId=c)
            info = [p.getJointInfo(rid, i, physicsClientId=c) for i in range(n)]
            self._mm_links = list(range(n))
            self._mm_parent = [inf[16] for inf in info]
            self._mm_axis = [np.array(inf[13], dtype=float) for inf in info]
            self._mm_movable = [i for i, inf in enumerate(info) if inf[3] > -1]
            self._mm_col = {i: k for k, i in enumerate(self._mm_movable)}
            dyn = [p.getDynamicsInfo(rid, i, physicsClientId=c) for i in [-1] + self._mm_links]
            self._mm_mass = np.array([d[0] for d in dyn])
            self._mm_inertia = np.array([d[2][0] for d in dyn])   # spheres: isotropic
            self._mm_nbase = 6 if self._mm_mass[0] > 0 else 0       # mass 0 = static base
            self._mm_key = None
        states = p.getJointStates(rid, self._mm_movable, physicsClientId=c) if self._mm_movable else []
        q = tuple(st[0] for st in states)
        if q != self._mm_key:
            nb, cols = self._mm_nbase, self._mm_col
            N = nb + len(self._mm_movable)
            base_pos = np.array(p.getBasePositionAndOrientation(rid, physicsClientId=c)[0])
            ls = p.getLinkStates(rid, self._mm_links, computeForwardKinematics=1,
                                 physicsClientId=c) if self._mm_links else []
            com = [base_pos] + [np.array(s_[0]) for s_ in ls]
            pivot = [np.array(s_[4]) for s_ in ls]
            axis = [np.array(p.getMatrixFromQuaternion(s_[5])).reshape(3, 3) @ self._mm_axis[i]
                    for i, s_ in enumerate(ls)]
            M = np.zeros((N, N))
            for b in range(len(com)):            # b = 0: base, b = i + 1: link i
                Jv = np.zeros((3, N)); Jw = np.zeros((3, N))
                if nb:
                    r = com[b] - com[0]
                    Jv[:, 0:3] = np.eye(3)
                    Jv[:, 3:6] = np.array([[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]])
                    Jw[:, 3:6] = np.eye(3)
                link = b - 1
                while link >= 0:
                    if link in cols:
                        k = nb + cols[link]
                        Jv[:, k] = np.cross(axis[link], com[b] - pivot[link]); Jw[:, k] = axis[link]
                    link = self._mm_parent[link]
                M += self._mm_mass[b] * Jv.T @ Jv + self._mm_inertia[b] * Jw.T @ Jw
            self._mm_inv_diag = np.diag(np.linalg.inv(M))
            self._mm_key = q
        return 1.0 / self._mm_inv_diag[self._mm_nbase + self._mm_col[joint_id]]

    def torque_cap_for_joint(self, joint):
        """Maximum joint torque: size^3 law of the smaller adjacent segment times the genome
        strength gene."""
        # Torque cap sized from the smaller of the two segments the joint spans, times the
        # genome strength gene.
        child_size = self.bodies_by_id[joint.other_body].size
        parent_size = self.bodies_by_id[joint.base_body].size
        # EXPERIMENT (muscled_limbs_exp): genome-set muscle strength
        # (JR_AP+/- balance, 0.1-1.0); 1.0 when absent.
        return getattr(joint, 'strength', 1.0) * _biological_torque_cap(min(child_size, parent_size))

    def actuate_joint(self, joint_id, desired_angle, dt, torque_cap=BASE_TORQUE_CONSTANT): ###
        """Drive a joint toward desired_angle with POSITION_CONTROL; the force ceiling comes
        from activation dynamics and the Hill force-velocity rule."""
        # Push direction = sign of the servo drive (target error minus velocity damping);
        # braking is eccentric, chasing is concentric.
        position, velocity, _, applied_torque = p.getJointState(
            self.robot_id, joint_id, physicsClientId=self.client
        )[:4]

        kp_step = min(1.0, POSITION_GAIN * dt / DT) if SERVO_GAIN_IN_TIME else POSITION_GAIN
        drive = kp_step * (desired_angle - position) / dt - VELOCITY_GAIN * velocity
        push_direction = (drive > 0) - (drive < 0)

        if MUSCLE_ACTIVATION_ENABLED and joint_id in self.muscle_params:
            # Antagonistic muscle pair with activation dynamics (see
            # MUSCLE_ACTIVATION_ENABLED above).
            mp_ = self.muscle_params[joint_id]
            a_pos, a_neg = self.muscle_activation[joint_id]
            if MUSCLE_EXCITATION == "graded":
                e = max(-1.0, min(1.0, drive / EXCITATION_SAT_SPEED))
                e_pos, e_neg = max(e, 0.0), max(-e, 0.0)
            else:
                e_pos = 1.0 if push_direction > 0 else 0.0
                e_neg = 1.0 if push_direction < 0 else 0.0
            a_pos = activation_step(a_pos, e_pos, mp_["tau_act"], mp_["tau_deact"], dt)
            a_neg = activation_step(a_neg, e_neg, mp_["tau_act"], mp_["tau_deact"], dt)
            self.muscle_activation[joint_id] = [a_pos, a_neg]
            if push_direction == 0:
                hill_fraction = 0.0
            else:
                a_push, a_opp = (a_pos, a_neg) if push_direction > 0 else (a_neg, a_pos)
                hill_fraction = max(0.0, a_push * hill_force_fraction(push_direction, velocity)
                                    - a_opp * hill_force_fraction(-push_direction, velocity))
        else:
            a_push, a_opp = 1.0, 0.0
            hill_fraction = hill_force_fraction(push_direction, velocity)
        if HILL_IMPLICIT:
            # Backward-Euler force-velocity (see HILL_IMPLICIT above).
            v_prev = self._hill_prev_velocity.get(joint_id)
            self._hill_prev_velocity[joint_id] = velocity
            if push_direction != 0 and HILL_ENABLED and torque_cap > 0.0:
                lo, hi = self._joint_limits_by_index().get(joint_id, (-math.inf, math.inf))
                at_hi, at_lo = position >= hi - HILL_LIMIT_TOL, position <= lo + HILL_LIMIT_TOL
                if (push_direction > 0 and at_hi) or (push_direction < 0 and at_lo):
                    pass   # pushing into a joint limit: the joint is pinned, w_end = w (explicit is exact)
                else:
                    inertia = self._joint_free_inertia(joint_id)
                    w0 = push_direction * velocity
                    dw_prev = 0.0 if v_prev is None else push_direction * (velocity - v_prev)
                    if (push_direction > 0 and at_lo) or (push_direction < 0 and at_hi):
                        load = 0.0   # pulling away from a limit: its reaction to the old push is gone
                    else:
                        load = push_direction * applied_torque - inertia * dw_prev / dt
                    force = implicit_hill_force(a_push, a_opp, w0, load, inertia, torque_cap, dt)
                    hill_fraction = force / torque_cap
        effective_force = torque_cap * hill_fraction
        self.last_hill_fraction[joint_id] = hill_fraction

        p.setJointMotorControl2(
            bodyUniqueId=self.robot_id,
            jointIndex=joint_id,
            controlMode=p.POSITION_CONTROL,
            targetPosition=desired_angle,
            targetVelocity=0.0,
            positionGain=kp_step,
            velocityGain=VELOCITY_GAIN,
            force=effective_force,
            maxVelocity=MAX_MOTOR_SPEED,
            physicsClientId=self.client
        )

        # Save requested target/control values for post-step diagnostics.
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
            if i < len(self.neuron_tau):
                t = self.neuron_tau[i]
            elif NEURON_TAU_CYCLE:
                t = NEURON_TAU_CYCLE[i % len(NEURON_TAU_CYCLE)]
            else:
                t = NEURON_TIME_CONSTANT
            biases.append(float(b))
            taus.append(max(float(t), tau_floor))
        return biases, taus

    def _ensure_neuron_state(self, num_neurons):
        """Initialise the neuron state once per episode (or if the neuron count changes)."""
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

    def _ctrnn_substeps(self, num_neurons):
        """Number of neural sub-steps per physics step (NEURON_SUBSTEPS)."""
        if NEURON_SUBSTEPS != 'auto':
            return max(1, int(NEURON_SUBSTEPS))
        if num_neurons == 0 or not self.weights_n2n:
            return 1
        _, taus = self._neuron_params(num_neurons)
        incoming = [0.0] * num_neurons
        for i, row in enumerate(self.weights_n2n[:num_neurons]):
            for j in range(min(len(row), num_neurons)):
                w = float(row[j])
                if i == j and NEURON_SELF_GAIN != 1.0:
                    w *= NEURON_SELF_GAIN
                incoming[j] += abs(w)
        rate = max((1.0 + 0.5 * incoming[j]) / taus[j] for j in range(num_neurons))
        return min(NEURON_SUBSTEP_MAX, max(1, math.ceil(self.dt * rate / NEURON_SUBSTEP_TARGET)))

    def _update_ctrnn_neurons(self, sensor_drive, noise=True):
        """One physics step of neural integration (K Euler sub-steps, sensor input held for
        the step)."""
        k = self._ctrnn_substeps(len(sensor_drive))
        if k <= 1:
            return self._ctrnn_euler_step(sensor_drive, noise)
        dt0 = self.dt
        self.dt = dt0 / k
        try:
            for _ in range(k):
                out = self._ctrnn_euler_step(sensor_drive, noise)
        finally:
            self.dt = dt0
        return out

    def _ctrnn_euler_step(self, sensor_drive, noise=True):
        """One Euler (-Maruyama) sub-step of the CTRNN: leaky integration of recurrent,
        sensor and noise input."""
        num_neurons = len(sensor_drive)
        if num_neurons == 0:
            self.neuron_state = []
            return []

        # Initial state: a draw from the noise's stationary distribution, or the deterministic
        # +/-1e-3 seed when noise is off.
        self._ensure_neuron_state(num_neurons)

        # Recurrent drive uses last step's activation (sigma of the OLD
        # state), consistent with proper Euler integration order -- the
        # new state hasn't been computed yet.
        biases, taus = self._neuron_params(num_neurons)
        activations = [self.tanh(y + b) for y, b in zip(self.neuron_state, biases)]
        recurrent_drive = self.calculate_layer(self.weights_n2n, activations)
        if NEURON_SELF_GAIN != 1.0 and self.weights_n2n:
            recurrent_drive = list(recurrent_drive)
            for i in range(min(num_neurons, len(self.weights_n2n), len(recurrent_drive))):
                row = self.weights_n2n[i]
                if i < len(row) and row[i]:
                    recurrent_drive[i] += (NEURON_SELF_GAIN - 1.0) * row[i] * activations[i]

        colored = noise and NEURON_NOISE_SD > 0.0 and NEURON_NOISE_TAU > 0.0
        if colored:
            eta = getattr(self, '_noise_current', None)
            if eta is None or len(eta) != num_neurons:
                eta = [0.0] * num_neurons
            a = math.exp(-self.dt / NEURON_NOISE_TAU)
            xi_c = self._noise_rng.standard_normal(num_neurons)
            eta = [e * a + NEURON_NOISE_SD * math.sqrt((tau + NEURON_NOISE_TAU) / NEURON_NOISE_TAU)
                   * math.sqrt(1.0 - a * a) * float(x)
                   for e, x, tau in zip(eta, xi_c, taus)]
            self._noise_current = eta

        new_state = [0.0] * num_neurons
        for i in range(num_neurons):
            total_input = sensor_drive[i] if i < len(sensor_drive) else 0.0
            if i < len(recurrent_drive):
                total_input += recurrent_drive[i]
            if colored:
                total_input += eta[i]
            y = self.neuron_state[i]
            new_state[i] = y + (self.dt / taus[i]) * (-y + total_input)

        if noise and NEURON_NOISE_SD > 0.0 and not colored:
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
        """World position and orientation of a body part's sphere centre."""
        link_idx = self.bodies[body_id]
        if link_idx == -1:
            return p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        state = p.getLinkState(self.robot_id, link_idx, computeForwardKinematics=1,
                               physicsClientId=self.client)
        return state[0], state[1]

    def _sensor_contact_states(self):
        """Per sensor: 1 if any contact on its body lies inside its receptive field, else 0."""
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

    def _sensor_load_states(self):
        """Graded load per sensor: normal force of contacts inside the
        receptive field / total robot weight, clipped to 1."""
        if not hasattr(self, '_robot_weight'):
            m = sum(p.getDynamicsInfo(self.robot_id, li, physicsClientId=self.client)[0]
                    for li in range(-1, p.getNumJoints(self.robot_id, physicsClientId=self.client)))
            self._robot_weight = max(1e-9, m * abs(self.gravity if hasattr(self, 'gravity') else 10.0))
        out = [0.0] * len(self.sensors)
        frames = {}
        for si, sensor in enumerate(self.sensors):
            if sensor.body_id not in self.bodies:
                continue
            li = self.bodies[sensor.body_id]
            cps = p.getContactPoints(bodyA=self.robot_id, linkIndexA=li, physicsClientId=self.client)
            if not cps:
                continue
            d = np.array([sensor.x, sensor.y, sensor.z], dtype=float); n = np.linalg.norm(d)
            if n < 1e-9:
                continue
            d /= n
            if sensor.body_id not in frames:
                pos, orn = self._body_center_frame(sensor.body_id)
                frames[sensor.body_id] = (np.array(pos), np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3))
            centre, rot = frames[sensor.body_id]
            f = 0.0
            for cp in cps:
                if cp[8] > SENSOR_CONTACT_MARGIN:
                    continue
                local = rot.T @ (np.asarray(cp[5]) - centre); ln = np.linalg.norm(local)
                if ln > 1e-12 and float(np.dot(local / ln, d)) >= SENSOR_RECEPTIVE_COS:
                    f += cp[9]
            out[si] = min(1.0, f / self._robot_weight)
        return out

    def max_self_penetration(self):
        """Deepest current contact between two of the robot's own bodies, as a
        fraction of the smaller body's radius (0 if none)."""
        if self.robot_id is None:
            return 0.0
        size_of_link = {}
        for bp in self.body_parts:
            if bp.id in self.bodies:
                size_of_link[self.bodies[bp.id]] = float(bp.size)
        worst = 0.0
        for cp in p.getContactPoints(bodyA=self.robot_id, bodyB=self.robot_id, physicsClientId=self.client):
            if cp[8] >= 0.0:
                continue
            r = min(size_of_link.get(cp[3], 1e9), size_of_link.get(cp[4], 1e9))
            if r < 1e8:
                worst = max(worst, -cp[8] / r)
        return worst

    def prime_sensors(self):
        """Record the current contact state as the previous state without emitting output."""
        self.sensor_contact_state = self._sensor_contact_states()
        self._sensor_prev_contact = list(self.sensor_contact_state)
        self._sensor_pulse_left = [0] * len(self.sensors)
        self._sensor_filt = [float(c) for c in self.sensor_contact_state]

    def detect_sensor_touches(self):
        """Update self.sensor_touches (the ANN inputs) according to SENSOR_MODE."""
        current = self._sensor_contact_states()
        self.sensor_contact_state = current
        if SENSOR_MODE == "load":
            raw = self._sensor_load_states()
            tau = float(_os_s.environ.get("SENSOR_TAU", "0"))
            if tau > 0:
                # receptor/afferent low-pass (first order, time constant tau s)
                prev = getattr(self, '_sensor_filt', None)
                if prev is None or len(prev) != len(raw):
                    prev = list(raw)
                k = min(1.0, self.dt / tau)
                raw = [a + k * (b - a) for a, b in zip(prev, raw)]
                self._sensor_filt = list(raw)
            self.sensor_touches = raw
            return
        if SENSOR_MODE == "tonic":
            tau = float(_os_s.environ.get("SENSOR_TAU", "0"))
            if tau > 0:
                # Optional afferent low-pass on the 0/1 contact signal (SENSOR_TAU).
                prev = getattr(self, '_sensor_filt', None)
                if prev is None or len(prev) != len(current):
                    prev = [float(c) for c in current]
                k = 1.0 - math.exp(-self.dt / tau)
                out = [a + k * (float(b) - a) for a, b in zip(prev, current)]
                self._sensor_filt = list(out)
                self.sensor_touches = out
            else:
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
        """Passive pre-episode settle: hold the opening posture until the robot is at rest,
        then re-anchor the fitness origin."""
        if self.robot_id is None:
            self.origin_x, self.origin_y = 0.0, 0.0
            return True, 0

        velocity_threshold = max(linear_velocity_threshold, angular_velocity_threshold)
        def _one_pass(max_steps=max_steps, stable_steps_required=stable_steps_required):
            stable_count = 0
            settled = False
            settle_step = 0

            for settle_step in range(1, max_steps + 1):
                if SETTLE_HOLDS_POSTURE:
                    # Posture hold: drive motorised joints to the controller's opening command
                    # (CTRNN not advanced).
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
            return settled, settle_step

        def _zero_velocities():
            p.resetBaseVelocity(self.robot_id, linearVelocity=[0.0, 0.0, 0.0],
                                angularVelocity=[0.0, 0.0, 0.0], physicsClientId=self.client)
            for joint in self.joint_parts:
                if getattr(joint, 'is_rigid', False):
                    continue
                idx = self.joint_indices_map[joint.id]
                q = p.getJointState(self.robot_id, idx, physicsClientId=self.client)[0]
                p.resetJointState(self.robot_id, idx, targetValue=q, targetVelocity=0.0,
                                  physicsClientId=self.client)
            self._hill_prev_velocity = {}   # velocities were reset: no valid last step

        settled, settle_step = _one_pass()
        # Optional perturb-and-re-settle: tilt the settled robot and re-settle, rejecting
        # postures balanced on an unstable equilibrium.
        self.settle_kick_shift = 0.0
        if SETTLE_PERTURB:
            # Tilt the whole robot rigidly about a horizontal axis through the ground point
            # below its centre of mass.
            for ax_vec in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
                _zero_velocities()
                pos0, orn0 = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
                nlinks = p.getNumJoints(self.robot_id, physicsClientId=self.client)
                masses = [p.getDynamicsInfo(self.robot_id, li, physicsClientId=self.client)[0] for li in range(-1, nlinks)]
                coms = [np.array(pos0)] + [np.array(p.getLinkState(self.robot_id, li, physicsClientId=self.client)[0]) for li in range(nlinks)]
                com = sum(m * c for m, c in zip(masses, coms)) / max(1e-9, sum(masses))
                pivot = np.array([com[0], com[1], 0.0])
                q_tilt = p.getQuaternionFromAxisAngle(ax_vec, SETTLE_TILT_RAD)
                new_pos = pivot + np.array(p.rotateVector(q_tilt, (np.array(pos0) - pivot).tolist()))
                _, new_orn = p.multiplyTransforms([0, 0, 0], q_tilt, [0, 0, 0], orn0)
                p.resetBasePositionAndOrientation(self.robot_id, new_pos.tolist(), new_orn, physicsClientId=self.client)
                zmin = min(p.getAABB(self.robot_id, li, physicsClientId=self.client)[0][2] for li in range(-1, nlinks))
                if zmin < 0.0:
                    new_pos = new_pos + np.array([0.0, 0.0, -zmin])
                    p.resetBasePositionAndOrientation(self.robot_id, new_pos.tolist(), new_orn, physicsClientId=self.client)
                # Re-settle until three consecutive 1 s chunks move the base less than
                # SETTLE_DRIFT_TOL, or the cap is reached.
                quiet_chunks, used = 0, 0
                last = np.array(p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)[0])
                while used < SETTLE_KICK_MAX_STEPS and quiet_chunks < 3:
                    _, n2 = _one_pass(60, 10 ** 9)
                    used += n2
                    now = np.array(p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)[0])
                    quiet_chunks = quiet_chunks + 1 if np.linalg.norm(now - last) < SETTLE_DRIFT_TOL else 0
                    last = now
                settled = quiet_chunks >= 3
                settle_step += used
                pos1 = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)[0]
                self.settle_kick_shift = max(self.settle_kick_shift,
                                             math.hypot(pos1[0] - pos0[0], pos1[1] - pos0[1]))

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

        # Optionally reject a settled posture in which two of the robot's bodies interpenetrate.
        self.settle_max_self_penetration = self.max_self_penetration()
        if SETTLE_REJECT_PENETRATION and self.settle_max_self_penetration > SETTLE_PENETRATION_FRACTION:
            raise InvalidBodyPlanError(
                f"settled posture has self-penetration {self.settle_max_self_penetration:.3f} "
                f"of the smaller radius (limit {SETTLE_PENETRATION_FRACTION})")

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
        """Compute the network outputs for sensor_vector and drive every motorised, non-rigid
        joint toward its range-clamped target."""
        output_s2n = self.calculate_layer(self.weights_s2n, sensor_vector)
        # Initialise the neuron state for real (even when advance=False), so
        # settle()'s posture hold and scored step 0 start from the same state.
        if output_s2n:
            self._ensure_neuron_state(len(output_s2n))
        saved_state = list(self.neuron_state)
        # CTRNN update (persistent, recurrent).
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
            motor_command = self.tanh(motor_command) * math.pi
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

        # Optional per-step diagnostics.
        if self._diag_writer is not None:
            self._record_diagnostics()

        self.time_step += 1


    def _update_last_joint_states(self):
        """Read every joint's position, velocity and applied torque into
        self.last_joint_states."""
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
        """Write one diagnostics CSV row per joint for the step that just ran."""
        # Per-link and global self-contact penetration depths this step.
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

        # Ground-contact penetration per link.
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

        # CTRNN neuron-state summary per step.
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

            # 'saturated' = the applied torque read back from PyBullet is at the force ceiling.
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
    


    def mark_fitness_origin(self):
        """FITNESS_MODE=sustained: re-anchor the scored origin to the base's current
        horizontal position and double the distance save_position reports, so the
        score is the second-half displacement on the full-trial scale."""
        if self.robot_id is None:
            return
        pos, _ = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        self.origin_x, self.origin_y = float(pos[0]), float(pos[1])
        self._fitness_scale = 2.0

    def save_position(self, output_file, completed): ###
        """Write the distance travelled from the fitness origin (0 if the run did not
        complete)."""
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
            ) * getattr(self, '_fitness_scale', 1.0)
        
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