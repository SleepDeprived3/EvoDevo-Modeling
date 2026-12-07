"""
PyBulletWorld: 
connects to PyBullet, owns the step loop and combines the mixins from the other engine modules.

KJH
"""

import pybullet as p
import pybullet_data
import numpy as np
import math
import csv

from sim_config import CONFIG, NOISE_STREAM_ID

from .muscle_actuation import ActuationMixin
from .AA_builder import BuilderMixin
from .AA_ctrnn import ControllerMixin
from .AA_diagnostics import DiagnosticsMixin
from .fitness import FitnessMixin
from .ground import GroundMixin
from .AA_placement import PlacementMixin
from .AA_sensing import ContactCallback, SensingMixin
from .AA_settle import SettleMixin


class PyBulletWorld(GroundMixin, PlacementMixin, BuilderMixin, SensingMixin, ActuationMixin, ControllerMixin, SettleMixin, DiagnosticsMixin, FitnessMixin):
    """
    A class that defines the world using the previously defined bodies and collision properties
    """
    
    def __init__(self, gravity=-9.81, dt=CONFIG.dt, headless=True, diagnostics_path=None,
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
    


    def disconnect(self):
        """
        Clean up PyBullet connection
        """
        if self._diag_file is not None:
            self._diag_file.close()
            self._diag_file = None
            self._diag_writer = None
        p.disconnect(physicsClientId=self.client)
