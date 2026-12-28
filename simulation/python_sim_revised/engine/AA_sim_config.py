"""
Python file that defines various constants used for pybullet simulation items, including:
- SensorConfig
- BodyConfig
- FrictionConfig
- MotorConfig
- NeuronConfig
- MuscleConfig
- HillConfig
- PlacementConfig
- SettleConfig
- DiagnosticsConfig
- WiringConfig (development wiring, read by multi_evodevo/develop.py)
- DevelopmentConfig (development body rules, read by multi_evodevo/subpart.py)
- FitnessConfig
- SimConfig - combines previous sections into 1 importable

General Simulation constants and helper functions are defined at the top and bottom of the file respectively.
Constants are defined first within their respective config classes, then derived values

Usage
    from engine.sim_config import SimConfig
    cfg = SimConfig.from_env()      # once, at the entry point (experiments/main.py)
    cfg.sensor.mode                 # an input
    cfg.sensor.receptive_cos        # a derived value
    cfg.base_torque                 # a derived value that spans sections

    python sim_config.py            # prints the effective config (inputs + derived) as JSON

KJH
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from functools import cached_property



# ---- General Simulation Constants ----

# body standards for motors
REFERENCE_SIZE = 1.0
REFERENCE_MOMENT_ARM = REFERENCE_SIZE

GROUND_LATERAL_DEFAULT = 0.5    # simulation plane default
NOISE_STREAM_ID = 1             # paired with random seeds for consistent runs



# ---- Config Classes ----

@dataclass(frozen=True)
class SensorConfig:
    """sensor variables - Phasic (action potential) sensors; cone-shaped; graded output clipped between [0,1]]"""
    half_angle_deg: float = 30.0    # sensor half angle stored in degrees, default of 30.0
    contact_margin: float = 0.005   # margin needed for contact, default of 0.005
    mode: str = "phasic"            # sensor mode with a default of "phasic" (options: tonic (on/off), phasic (pulsing action-potential), load (___))
    pulse_steps: int = 3            # sensor pulse steps for graded load sensing (defined here for graded load sensing over time)
    time_constant: float = 0.0      # sensor time constant for tonic and load sensor modes ___

    @cached_property
    def half_angle_rad(self) -> float:
        """sensor half angle in radians"""
        return math.radians(self.half_angle_deg)
    @cached_property
    def receptive_cos(self) -> float:
        """sensor cone radius / hypotenuse ___"""
        return math.cos(self.half_angle_rad)

    @classmethod
    def from_env(cls) -> SensorConfig:
        '''identify already defined sensor variables from the environment (otherwise use defaults)'''
        return cls(
            half_angle_deg = _env("SENSOR_HALF_ANGLE_DEG", float, cls.half_angle_deg),
            mode = _env("SENSOR_MODE", str, cls.mode),
            time_constant = _env("SENSOR_TAU", float, cls.time_constant),
        )


@dataclass(frozen=True)
class BodyConfig:
    """body variables - spheres with scaling limits/constants"""
    density: float = 1.9098593171       # body density
    mass_scale: float = 1.0             # mass multiplier, scales with intertia, default of 1.0
    body_size_ratio: float = 0.0        # body size ratio (prevents child size from varying drastically from the parent during development), default of 0.0 (off)

    @classmethod
    def from_env(cls) -> BodyConfig:
        return cls(
            mass_scale = _env("BODY_MASS_SCALE", float, cls.mass_scale),
            body_size_ratio = _env("SEGMENT_SIZE_RATIO", float, cls.body_size_ratio),
        )


@dataclass(frozen=True)
class FrictionConfig:
    """friction variables - ___ resistance (ROLL_MODE): 'legacy' constant, 'crr' mu_r = ROLL_CRR*R (size-invariant),
    'hertz' mu_r = ROLL_CRR*R^(4/3); SPIN_FRAC adds torsional friction."""
    friction: float = 0.8           # sliding friction
    rolling_friction: float = 0.5   # rolling friction
    mode: str = "legacy"            # rolling mode (legacy, crr, hertz), default of "legacy" ___
    roll_crr: float = 0.25          # ROLL_CRR ___
    spin_frac: float = 0.0          # torsional friction ___

    @classmethod
    def from_env(cls) -> FrictionConfig:
        return cls(
            mode = _env("ROLL_MODE", str, cls.mode),
            roll_crr = _env("ROLL_CRR", float, cls.roll_crr),
            spin_frac = _env("SPIN_FRAC", float, cls.spin_frac),
        )


@dataclass(frozen=True)
class MotorConfig:
    """motor variables - DT Impulse (discrete time - sectioned on instances where impulse is calculated), max speed clamps"""
    max_impulse: float = 0.4                        # max motor impulse (max change in momentum)
    max_speed: float = 6.0                          # maximum speed at which a motor can turn in rad/s (HILL_VMAX also sets this; see HillConfig.vmax)
    joint_damping: float = 0.5                      # resistive force applied to a joint in motion
    speed_backstop_override: float | None = None    # a joint speed backstop, default of None (use max_speed)

    @cached_property
    def speed_backstop(self) -> float:
        """find the backstop override if one is set, otherwise return max_speed."""
        return self.max_speed if self.speed_backstop_override is None else self.speed_backstop_override

    @classmethod
    def from_env(cls) -> MotorConfig:
        return cls(
            speed_backstop_override = _env("JOINT_SPEED_BACKSTOP", float, cls.speed_backstop_override),
            # NEW (2026-12-14): HILL_VMAX moves the whole muscle speed scale together: the Hill curve's end, the servo's
            # maxVelocity and the speed at which graded excitation saturates (all 6 rad/s by default).
            max_speed = _env("HILL_VMAX", float, cls.max_speed),
        )


@dataclass(frozen=True)
class NeuronConfig:
    """controller variables - CTRNN"""
    # basic neuron variables
    time_constant: float = 0.1              # neuron change in weights over time, default of 0.1
    bias: float = 0.0                       # neuron bias (centered around 0)
    # neuron noise variables - calculated using (Ornstein-Uhlenbeck - random walks converging on a value); resulting Diff EQs are solved using Euler-Maruyama
    noise_sd: float = 0.1                   # noise differences (sd), default of 0.1)
    noise_tau: float = 0.0                  # noise time constant (kept low), defaults of 0.0
    time_constant_min_steps: float = 2.0    # ___
    self_gain: float = 1.0                  # neuron self-connection used for slow-neuron creation ___
    substeps: str = "1"                     # neural integration substeps, defaults to "1" ___, also allows 'auto' (smallest substep value that keeps the learning rate below 0.2 ___)
    substep_target: float = 0.2             # the target learning rate (dt/neuron_substeps * ) ___
    substep_max: int = 64                   # the maximum number of substeps (to cap substeps), default of 64
    tau_cycle: tuple[float, ...] = ()       # ___, empty = global defaults

    @classmethod
    def from_env(cls) -> NeuronConfig:
        return cls(
            noise_sd = _env("NEURON_NOISE_SD", float, cls.noise_sd),
            noise_tau = _env("NEURON_NOISE_TAU", float, cls.noise_tau),
            self_gain = _env("NEURON_SELF_GAIN", float, cls.self_gain),
            substeps = _env("NEURON_SUBSTEPS", _lower, cls.substeps),
            tau_cycle = _env("NEURON_TAU_CYCLE", _float_tuple, cls.tau_cycle),
        )


@dataclass(frozen=True)
class MuscleConfig:
    """motor variables - hill-force compliant, passive stiffness, position-controlled"""
    joint_limit_force_stiffness: float = 20.0   # the passive limit force of a joint's muscle (a multiple of the torque cap)
    position_gain: float = 0.7                  # max position gain in one time step <----- proportion?
    velocity_gain: float = 1.0                  # max velocity gain in one time step <----- proportion?
    activation_enabled: bool = True             # allow muscle antagonist pair activations (for hill force; tau_act / tau_deact) ___
    excitation: str = "binary"                  # muscle exitation type ('binary' excites the pushing muscle fully; 'graded' sets excitation = clip(drive / max speed, -1, 1)
    servo_gain_in_time: bool = False            # scales PyBullet's per-step positionGain with dt so the servo time constant is fixed in seconds (identical at 1/60 s) ___
    strength_scale: float = 8.0                 # multiplier used to scale strength from the C++ reference; currently lets a joint hold a same-size limb against gravity up to about size 2.3 at full body mass (about size 14 at BODY_MASS_SCALE=1/6). Env MUSCLE_STRENGTH_SCALE (2026-12-14).
    # NEW (2026-12-13): how a joint's summed network input x becomes its target angle.
    # 'pi' (default, legacy): tanh(x/2) * pi, then clipped to the joint's range (most ranges are about +/-0.55 rad, so |x| > ~0.35 pins the joint at a limit)
    # 'range' (2026-12-14): low + (high - low) * max(0, tanh(x/2)) over the joint's clamped range: the joint rests at its minimum angle,
    #     excitation pulls it up, negative input leaves it at rest, and a joint blocked on the way down by another of the robot's bodies
    #     rests on that body (holds its angle) instead of pressing into it
    # 'range_mid': entry 35's version (2026-12-13, then called 'range'): mid + half * tanh(x/2), resting mid-range
    output_map: str = "pi"
    # NEW (2026-12-21): series-elastic tendon. Off (default) = the muscle drives the joint as a position servo.
    # On: each muscle has its own contractile angle; the joint is driven only by the tendon spring between them,
    # torque = k * (contractile angle - joint angle), k = torque cap / tendon_strain (the joint-angle stretch at full
    # isometric force). The contractile element moves under the Hill force-velocity law (backward Euler, solved
    # together with the tendon), so the tendon stores and returns energy and a relaxed muscle lets the limb swing.
    tendon: bool = False
    tendon_strain: float = 0.2
    # NEW (2026-12-27) TENDON_STRAIN_MODE: 'fixed' (default) = every tendon uses tendon_strain; 'gene' = each joint uses
    # the strain its genome set (joint blueprint column 14, written with FREE_RIGID_RULE=threshold; DevelopmentConfig),
    # falling back to tendon_strain for a joint without one.
    tendon_strain_mode: str = "fixed"

    @classmethod
    def from_env(cls) -> MuscleConfig:
        return cls(
            tendon = _env("TENDON", _flag_on, cls.tendon),
            tendon_strain = _env("TENDON_STRAIN", float, cls.tendon_strain),
            tendon_strain_mode = _env("TENDON_STRAIN_MODE", _lower, cls.tendon_strain_mode),
            excitation = _env("MUSCLE_EXCITATION", _lower, cls.excitation),
            servo_gain_in_time = _env("SERVO_GAIN_IN_TIME", _flag_on, cls.servo_gain_in_time),
            output_map = _env("OUTPUT_MAP", _lower, cls.output_map),
            strength_scale = _env("MUSCLE_STRENGTH_SCALE", float, cls.strength_scale),
        )


@dataclass(frozen=True)
class HillConfig:
    """hill force velocity variables - calcualtes velocity depending on either concentric (contracting) force
    (1-u)/(1+u/k) or eccentric (expanding) force rising to eccentric_max_force_to_rest_ratio
    where u = speed / HILL_VMAX (muscles bonus when lengthening, muscle penalty when contracting)"""
    enabled: bool = True                            # whether the motors use hill force (default) or not
    vmax: float = 6.0                               # max velocity of muscle contraction
    eccentric_max_force_to_rest_ratio: float = 1.5  # the ratio of forces indicating the max force when a muscle is expanded is 50% more powerful than at rest
    k: float = 0.25                                 # the ratio indicating the rate at which the contraction penalties build
    eccentric_half_v_ratio: float = 0.05            # the ratio indicating the rate at which the eccentric bonus builds (point at which a muscle has half of its eccentric bonus relative to VMAX)
    # HILL_IMPLICIT=1: the force ceiling solves F = T*g(w_end), w_end = w + dt*(F - L)/I (backward
    # Euler), using the joint's effective inertia I and estimated load L.
    implicit: bool = False                          # ___
    limit_tol: float = 0.01                         # ___

    @classmethod
    def from_env(cls) -> HillConfig:
        return cls(
            enabled = _env("HILL_FV", _flag_not_off, cls.enabled),
            implicit = _env("HILL_IMPLICIT", _flag_on, cls.implicit),
            vmax = _env("HILL_VMAX", float, cls.vmax),  # NEW (2026-12-14); also sets MotorConfig.max_speed
        )


@dataclass(frozen=True)
class PlacementConfig:
    """placement variables - spawn overlap handling, limb overlap policy / relocation, collision geometry."""
    # spawn overlap handling
    body_overlap_tolerance: float = 1e-4    # body overlap tolerance
    sibling_min_gap_fraction: float = 0.03  # clearance epsilon (as a fraction of the smaller radius in the pair)
    joint_gap_fraction: float = 0.12        # joint gap between parent and child surfaces (as a fraction of the smaller radius in the pair)
    sibling_offset_step: float = 0.1        # how much the offset multiplier grows per retry
    max_sibling_offset_mult: float = 3.0    # MAX_SIBLING_OFFSET_MULT: cap; beyond this the joint/subtree is pruned instead ___
    collision_radius_scale: float = 1.0     # collision radius scale for sphere bodies (size-relative)
    min_usable_swing_rad: float = 1e-3      # a minimum swinging radius (in radians) to determine whether a joint should be moveable (prevent jitterring)
    limb_overlap_mode: str = "remove"       # the manner in which limb overlaps are handled ('remove' the new limb, 'push_siblings' moves joinst outward before pruning, 'relocate' limb to the nearest non-overlapping direction)
    # relocation variables
    relocate_exclusion_rad: float = math.pi / 4         # the minimum distance needed when relocating 1 limb in radians (45 degree min by default)
    relocate_clearance_fraction_override: float | None = None  # An override for joint_gap_fraction used to multiply the smaller radius for size-relative limb minimum separation (None = same as joint_gap_fraction)
    relocate_clearance: str = "swept"       # changes the relocation direct to prevent relocated limbs from ever being able to collide with neighbors using multi-direction sampling ('swept' prevents collision,'rest' allows it)
    relocate_sweep_samples: int = 7         # samples taken to ensure non-collisions
    relocate_max_tries: int = 400           # RELOCATE_MAX_TRIES

    @cached_property
    def relocate_clearance_fraction(self) -> float:
        """return the relocation clearance override fraction if one is set, otherwise joint_gap_fraction."""
        if self.relocate_clearance_fraction_override is None:
            return self.joint_gap_fraction
        return self.relocate_clearance_fraction_override

    @classmethod
    def from_env(cls) -> PlacementConfig:
        return cls(
            limb_overlap_mode = _env("LIMB_OVERLAP_POLICY", str, cls.limb_overlap_mode),
            # NEW (2026-12-21): distance from the pivot (on the parent's surface) to the child's surface, as a fraction of
            # the smaller radius (longer joints = wider safe swing); relocation clearance stays at the original 0.12
            joint_gap_fraction = _env("JOINT_GAP_FRACTION", float, cls.joint_gap_fraction),
            relocate_clearance_fraction_override = _env("RELOCATE_CLEARANCE_FRACTION", float, 0.12),
            relocate_clearance = _env("RELOCATE_CLEARANCE", _lower, cls.relocate_clearance),
        )


@dataclass(frozen=True)
class SettleConfig:
    """settle variables - runs until the robot is at rest before starting the sim"""
    max_steps: int = 400                        # runs the settle for 400 steps max
    linear_velocity_threshold: float = 0.02     # speed needed to qualify for "at rest"
    angular_velocity_threshold: float = 0.02    # base angular speed (rad/s) needed to qualify for "at rest"
    stable_steps_required: int = 30             # at-rest steps needed before ending the settle

    # Settle holds the opening posture with the motors; optional perturb-and-re-settle and
    # penetration rejection (experiment switches).
    holds_posture: bool = True                  # SETTLE_HOLDS_POSTURE
    perturb: bool = False                       # SETTLE_PERTURB (env): experiment switch, see settle()
    kick_max_steps: int = 900                   # SETTLE_KICK_MAX_STEPS (env): cap per re-settle pass
    reject_penetration: bool = False            # SETTLE_REJECT_PENETRATION (env)
    penetration_fraction: float = 0.05          # SETTLE_PENETRATION_FRACTION (env): of the smaller radius
    drift_tol: float = 0.02                     # SETTLE_DRIFT_TOL (env): max base movement per 1 s chunk counted as rest
    tilt_deg: float = 3.0                       # SETTLE_TILT_RAD (env SETTLE_TILT_DEG): rigid tilt before re-settling; stored in degrees, radians are derived below

    @cached_property
    def tilt_rad(self) -> float:
        """SETTLE_TILT_RAD: rigid tilt before re-settling, in radians."""
        return math.radians(self.tilt_deg)

    @classmethod
    def from_env(cls) -> SettleConfig:
        return cls(
            perturb=_env("SETTLE_PERTURB", _flag_on, cls.perturb),
            kick_max_steps=_env("SETTLE_KICK_MAX_STEPS", int, cls.kick_max_steps),
            reject_penetration=_env("SETTLE_REJECT_PENETRATION", _flag_on, cls.reject_penetration),
            penetration_fraction=_env("SETTLE_PENETRATION_FRACTION", float, cls.penetration_fraction),
            drift_tol=_env("SETTLE_DRIFT_TOL", float, cls.drift_tol),
            tilt_deg=_env("SETTLE_TILT_DEG", float, cls.tilt_deg),
        )


@dataclass(frozen=True)
class DiagnosticsConfig:
    """diagnostics (see step()/_record_diagnostics): tolerances used only for flagging
    "at limit" / "in contact" in the log, not for any physics"""

    joint_limit_eps: float = 1e-3           # within this (in rads) of lower/upper_limit counts as "at limit"
    contact_penetration_eps: float = 1e-6   # contact distances (in m) more negative than -this count as penetrating

    @classmethod
    def from_env(cls) -> DiagnosticsConfig:
        return cls()    # no environment switches




# ---- Simulation Config ----

@dataclass(frozen=True)
class WiringConfig:
    """development wiring variables - read by multi_evodevo/develop.py when it deals wires (not by the physics engine).
    NEW (2026-12-13)."""
    # RECIPROCAL_WIRING=1: when a wire forms from neuron A to neuron B, B "owes" A a return. B's next wire that would go
    # to a neuron goes back to A instead (if A still has a free input slot); the return wire takes the weight of the wire
    # gene being dealt at that moment, and does not itself create a new debt. No gene controls it (a fixed developmental rule).
    reciprocal: bool = False
    # NEW (2026-12-14) WIRING_MODE: how a wire picks which source and which target part it connects.
    # 'rotation' (default, legacy): shared round-robin rotations over each part type's free slots.
    # 'affinity' (chemoaffinity): each wire carries receptor levels and each part ligand levels, read from regulators that
    #     every gene already carries but only body genes otherwise use: the BR_S location balances (x, y, z) mark sources
    #     (sensors, neurons) and the BR_J location balances mark targets (joints, neurons). A wire connects to the free
    #     source / target whose ligand best matches its receptor (cosine similarity; ties -> lowest index).
    mode: str = "rotation"
    # NEW (2026-12-14) PART_WIRES=1: after the wire genes are dealt, every sensor and every neuron brings one wire of its own,
    #     in genome order. A sensor's wire is an output; neurons alternate output, input, output, ... Weight and joint/neuron
    #     preference come from the part's own gene (its WR_W and WR_D regulators, as for a wire gene), its partner is picked
    #     by the same rule as other wires (WIRING_MODE), slot limits hold, and a neuron's wire never connects it to itself.
    part_wires: bool = False
    # NEW (2026-12-14) PART_WIRE_DIRECTION (only used with PART_WIRES=1): how a neuron's own wire is oriented.
    # 'gene' (default): from the neuron's own gene -- an output if its output slots >= its input slots (NR_O vs NR_I
    #     regulators), otherwise an input; if that slot is full it tries the other direction.
    # 'alternate': entry 37's rule -- neurons alternate output, input, output, ... in genome order (gaining or losing a
    #     neuron gene flips every later neuron's direction).
    part_wire_direction: str = "gene"
    # NEW (2026-12-14) BUILT_ONLY_WIRING=1: development runs the physics builder's own limb-overlap check first, so sensors,
    #     neurons and wires are dealt only to bodies and joints that will be built (sensor and neuron mounts on a pruned body
    #     go to the remaining bodies). The builder then maps network columns by each joint's blueprint position, so a pruned
    #     joint no longer shifts the joints after it onto its wires.
    built_only: bool = True   # default on since 2026-12-14 (entry 38); BUILT_ONLY_WIRING=0 restores the legacy builder mapping

    @classmethod
    def from_env(cls) -> WiringConfig:
        return cls(
            reciprocal = _env("RECIPROCAL_WIRING", _flag_on, cls.reciprocal),
            mode = _env("WIRING_MODE", _lower, cls.mode),
            part_wires = _env("PART_WIRES", _flag_on, cls.part_wires),
            part_wire_direction = _env("PART_WIRE_DIRECTION", _lower, cls.part_wire_direction),
            built_only = _env("BUILT_ONLY_WIRING", _flag_on, cls.built_only),
        )



@dataclass(frozen=True)
class DevelopmentConfig:
    """development body variables - read by multi_evodevo/subpart.py (not by the physics engine). NEW (2026-12-14)."""
    # MUSCLED_FREE_JOINTS=1: every free (non-rigid) joint gets a muscle, and the JR_AP+/JR_AP- regulator balance sets the
    # muscle's strength (STRENGTH_MIN..STRENGTH_MAX) instead of switching the motor on or off. Off = the motor gene decides.
    # (Was a module constant in subpart.py; same default.)
    muscled_free_joints: bool = False
    # NEW (2026-12-27) FREE_RIGID_RULE: how the JR_FR+/JR_FR- regulators decide a free or rigid joint.
    # 'sign' (default, legacy): free if FR+ > FR-, otherwise rigid (a tie or no FR regulators = rigid).
    # 'threshold': the signed balance b = (FR+ - FR-) / (FR+ + FR- + 2 * c * updates) decides, where c (FR_PSEUDOCOUNT)
    #     acts as c virtual FR codons on each side over the part's development updates. b = 0 (no FR codons, or equal
    #     amounts) is a free joint; the joint is rigid only when b <= -FR_RIGID_THRESHOLD (enough net FR-). A free joint's
    #     tendon compliance is set by the same balance on a log scale centred on the default (see tendon_strain_min/max):
    #     b -> -threshold: stiffest, b = 0: the geometric middle, b >= +threshold: springiest (capped). The thresholds
    #     are symmetric, so neither stiffness nor springiness is the default.
    free_rigid_rule: str = "sign"
    fr_rigid_threshold: float = 0.5
    fr_pseudocount: float = 1.0
    # tendon strain (rad of joint stretch at full isometric force) at the stiff and springy ends of the FR balance;
    # the default (b = 0) is their geometric mean, sqrt(0.05 * 0.8) = 0.2 = MuscleConfig.tendon_strain's default.
    # Used by the physics engine only with TENDON=1 and TENDON_STRAIN_MODE=gene.
    tendon_strain_min: float = 0.05
    tendon_strain_max: float = 0.8

    @classmethod
    def from_env(cls) -> DevelopmentConfig:
        return cls(
            muscled_free_joints = _env("MUSCLED_FREE_JOINTS", _flag_on, cls.muscled_free_joints),
            free_rigid_rule = _env("FREE_RIGID_RULE", _lower, cls.free_rigid_rule),
            fr_rigid_threshold = _env("FR_RIGID_THRESHOLD", float, cls.fr_rigid_threshold),
            fr_pseudocount = _env("FR_PSEUDOCOUNT", float, cls.fr_pseudocount),
            tendon_strain_min = _env("TENDON_STRAIN_MIN", float, cls.tendon_strain_min),
            tendon_strain_max = _env("TENDON_STRAIN_MAX", float, cls.tendon_strain_max),
        )


@dataclass(frozen=True)
class FitnessConfig:
    """fitness variables. NEW (2026-12-14)."""
    # FITNESS_POINT: the point whose horizontal displacement is scored. 'base' (default, legacy) = the base body's centre;
    # 'com' = the robot's mass-weighted centre of mass, so turning a robot on the spot (swinging an off-centre base around
    # its centre of mass) earns nothing.
    point: str = "base"

    @classmethod
    def from_env(cls) -> FitnessConfig:
        return cls(
            point = _env("FITNESS_POINT", _lower, cls.point),
        )

@dataclass(frozen=True)
class SimConfig:
    """All config settings for the simulation - Create one with SimConfig.from_env() at the entry point and pass
    it (or the section a component needs) down to the simulation code."""

    dt: float = 1.0 / 60.0      
    sensor: SensorConfig = field(default_factory=SensorConfig)      
    body: BodyConfig = field(default_factory=BodyConfig)
    friction: FrictionConfig = field(default_factory=FrictionConfig)
    motor: MotorConfig = field(default_factory=MotorConfig)
    neuron: NeuronConfig = field(default_factory=NeuronConfig)
    muscle: MuscleConfig = field(default_factory=MuscleConfig)
    hill: HillConfig = field(default_factory=HillConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    settle: SettleConfig = field(default_factory=SettleConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    wiring: WiringConfig = field(default_factory=WiringConfig)
    development: DevelopmentConfig = field(default_factory=DevelopmentConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)

    # -- derived values that need more than one section --

    @cached_property
    def base_torque(self) -> float:
        """base rotational force."""
        return self.motor.max_impulse / self.dt

    @cached_property
    def reference_muscle_force(self) -> float:
        """force of a reference muscle"""
        return self.muscle.strength_scale * self.base_torque / REFERENCE_MOMENT_ARM

    @cached_property
    def excitation_sat_speed(self) -> float:
        """the drive speed at which graded excitation saturates (aka max motor speed by default)"""
        return self.motor.max_speed

    # -- construction and recording --

    @classmethod
    def from_env(cls) -> SimConfig:
        """build the sim config from the defaults above plus any environment switches that are set."""
        return cls(
            sensor=SensorConfig.from_env(),
            body=BodyConfig.from_env(),
            friction=FrictionConfig.from_env(),
            motor=MotorConfig.from_env(),
            neuron=NeuronConfig.from_env(),
            muscle=MuscleConfig.from_env(),
            hill=HillConfig.from_env(),
            placement=PlacementConfig.from_env(),
            settle=SettleConfig.from_env(),
            diagnostics=DiagnosticsConfig.from_env(),
            wiring=WiringConfig.from_env(),
            development=DevelopmentConfig.from_env(),
            fitness=FitnessConfig.from_env(),
        )

    def to_dict(self) -> dict:
        """inputs (non-derived) for printing/logging/testing"""
        return asdict(self)

    def derived(self) -> dict:
        """all derived values for printing/logging/testing"""
        return {
            "base_torque": self.base_torque,
            "reference_muscle_force": self.reference_muscle_force,
            "excitation_sat_speed": self.excitation_sat_speed,
            "sensor.half_angle_rad": self.sensor.half_angle_rad,
            "sensor.receptive_cos": self.sensor.receptive_cos,
            "motor.speed_backstop": self.motor.speed_backstop,
            "placement.relocate_clearance_fraction": self.placement.relocate_clearance_fraction,
            "settle.tilt_rad": self.settle.tilt_rad,
        }




# ---- Helper Functions ----

# convert environment variables from strings (default storage type) to their needed type
def _env(name, cast, default):
    """Return cast(os.environ[name]) if the variable is set, otherwise return default."""
    raw = os.environ.get(name)
    return default if raw is None else cast(raw)

def _lower(string):
    """Removes leading/trailing characters from a string and lowercases the characters"""
    return string.strip().lower()

def _flag_on(string):
    """Returns if a on/off flag is on"""
    return string == "1"

def _flag_not_off(s):
    """Returns if a on/off flag is not on"""
    return s != "0"

def _float_tuple(s):
    """Original rule for NEURON_TAU_CYCLE: comma-separated floats; blanks skipped."""
    return tuple(float(x) for x in s.split(",") if x.strip())




# ---- Shared Config ----

# the general config global
CONFIG = SimConfig.from_env()

if __name__ == "__main__":
    # print the config variables that are set to be logged
    _cfg = SimConfig.from_env()
    print(json.dumps({"inputs": _cfg.to_dict(), "derived": _cfg.derived()}, indent=2))
