"""
Muscle Actuation: 
Uses the Config and muscle_behavior.py to provide muscle actuation methods for the simulation

Includes muscle state, joint limits and inertia, torque cap, actuate_joint

KJH
"""

import pybullet as p
import numpy as np
import math

from .AA_sim_config import CONFIG
from .muscle_behavior import biological_torque_cap, activation_step, hill_force_fraction, implicit_hill_force, muscle_time_constants


class ActuationMixin:
    """PyBulletWorld methods that drive motor joints."""

    def _init_muscles(self):
        """Retrieves and sets time constants and states for each movable joint"""
        # retrieve muscle parameters from the world
        self.muscle_params = {}
        self.muscle_activation = {}
        # if no robot exists, quit out of actuation
        if self.robot_id is None:
            return
        # loop through joints that can be actuated
        for joint in self.joint_parts:
            if getattr(joint, 'is_rigid', False) or not getattr(joint, 'motor', False):
                continue
            # reading joint info
            idx = self.joint_indices_map[joint.id]
            size = min(self.bodies_by_id[joint.other_body].size, self.bodies_by_id[joint.base_body].size)
            tau_act, tau_deact = muscle_time_constants(size, 1.0)
            # writing joint info
            self.muscle_params[idx] = {"tau_act": tau_act, "tau_deact": tau_deact}
            # NEW (2026-12-27): genome-set tendon strain (TENDON_STRAIN_MODE=gene; else every tendon uses TENDON_STRAIN)
            gene_strain = getattr(joint, 'tendon_strain', None)
            if CONFIG.muscle.tendon_strain_mode == "gene" and gene_strain:
                self.muscle_params[idx]["tendon_strain"] = gene_strain
            self.muscle_activation[idx] = [0.0, 0.0]

    def _joint_limits_by_index(self):
        """Sets the limits of nonrigid joints if limits do not already exist"""
        if getattr(self, '_limits_by_idx', None) is None:
            self._limits_by_idx = {
                self.joint_indices_map[joint.id]: (float(joint.lower_limit), float(joint.upper_limit))
                for joint in self.joint_parts
                if joint.id in self.joint_indices_map and not getattr(joint, 'is_rigid', False)
            }
        return self._limits_by_idx

    def _joint_free_inertia(self, joint_id):
        """finds the effective inertia of a joint with the rest of the robot free; used during backwards euler hill force calcs to predict external load and end-of-step joint speed 
        1/(M^-1)_jj of the floating-base mass matrix, assembled from body Jacobians (cached per pose)."""
        # for each new robot
        robot_id, client = self.robot_id, self.client
        if getattr(self, '_mm_movable', None) is None:
            # set joint info for each joint
            joint_count = p.getNumJoints(robot_id, physicsClientId=client)
            info = [p.getJointInfo(robot_id, i, physicsClientId=client) for i in range(joint_count)]
            self._mm_links = list(range(joint_count))
            self._mm_parent = [inf[16] for inf in info]
            self._mm_axis = [np.array(inf[13], dtype=float) for inf in info]
            self._mm_movable = [i for i, inf in enumerate(info) if inf[3] > -1]                                 # all movable joints
            self._mm_col = {i: k for k, i in enumerate(self._mm_movable)}                                       # mapping joints to their matrix column
            dyn = [p.getDynamicsInfo(robot_id, i, physicsClientId=client) for i in [-1] + self._mm_links]       # dynamics
            self._mm_mass = np.array([d[0] for d in dyn])
            self._mm_inertia = np.array([d[2][0] for d in dyn])   
            self._mm_nbase = 6 if self._mm_mass[0] > 0 else 0                                                   # degrees of freedom
            self._mm_key = None                                                                                 # <----- ?
        # retrieve joint info                                                                           
        states = p.getJointStates(robot_id, self._mm_movable, physicsClientId=client) if self._mm_movable else []
        state = tuple(st[0] for st in states)
        # perform forward kinematics
        if state != self._mm_key:
            nbase, cols = self._mm_nbase, self._mm_col
            # creating mass / N matrices
            N = nbase + len(self._mm_movable)
            M = np.zeros((N, N))                                                                 
            base_pos = np.array(p.getBasePositionAndOrientation(robot_id, physicsClientId=client)[0])        
            link_states = p.getLinkStates(robot_id, self._mm_links, computeForwardKinematics=1,
                                 physicsClientId=client) if self._mm_links else []
            center_of_mass = [base_pos] + [np.array(link_state[0]) for link_state in link_states]
            pivot = [np.array(link_state[4]) for link_state in link_states]
            axis = [np.array(p.getMatrixFromQuaternion(link_state[5])).reshape(3, 3) @ self._mm_axis[item]
                    for item, link_state in enumerate(link_states)]
            # determine jacobians (one for velocity (v) and one for angular velocity (w))
            for b in range(len(center_of_mass)):            # b = 0: base, b = i + 1: link i
                Jv = np.zeros((3, N)); Jw = np.zeros((3, N))
                if nbase:
                    r = center_of_mass[b] - center_of_mass[0]
                    Jv[:, 0:3] = np.eye(3)
                    Jv[:, 3:6] = np.array([[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]])
                    Jw[:, 3:6] = np.eye(3)
                link = b - 1
                while link >= 0:
                    if link in cols:
                        k = nbase + cols[link]
                        Jv[:, k] = np.cross(axis[link], center_of_mass[b] - pivot[link]); Jw[:, k] = axis[link]
                    link = self._mm_parent[link]
                # create the mass matrix
                M += self._mm_mass[b] * Jv.T @ Jv + self._mm_inertia[b] * Jw.T @ Jw
            #
            self._mm_inv_diag = np.diag(np.linalg.inv(M))
            self._mm_key = state
        return 1.0 / self._mm_inv_diag[self._mm_nbase + self._mm_col[joint_id]]

    def torque_cap_for_joint(self, joint):
        """Determines the maximum joint torque using muscle torque laws (size^3 of the smaller adjacent segment times the strength gene."""
        # Torque cap sized from the smaller of the two segments the joint spans, times the genome strength gene.
        child_size = self.bodies_by_id[joint.other_body].size
        parent_size = self.bodies_by_id[joint.base_body].size
        return getattr(joint, 'strength', 1.0) * biological_torque_cap(min(child_size, parent_size))

    def actuate_tendon(self, joint_id, desired_angle, dt, torque_cap):
        """Sets up the elasticity components in joints.
        The controller sets the CE's excitation exactly as for the servo (graded drive towards desired_angle, but measured
        from the CE's own angle). The CE velocity w_c and tendon torque are solved together by backward Euler:
            tau(w_c) = k * (c + dt*w_c - q - dt*w) / (1 + k*dt^2/I)      (tendon, joint inertia I, implicit)
            tau(w_c) = T * [a_pos * g(+1, w_c) - a_neg * g(-1, w_c)]       (Hill force-velocity of the antagonist pair)
        The left side rises and the right side falls with w_c, so the root is unique (bisection). The tendon torque is
        applied as a joint torque; joint limits and contacts stay implicit in PyBullet."""
        position, velocity = p.getJointState(self.robot_id, joint_id, physicsClientId=self.client)[:2]
        if not hasattr(self, '_ce_angle'):
            self._ce_angle, self._ce_velocity, self._tendon_torque, self._tendon_motor_off = {}, {}, {}, set()
        if joint_id not in self._tendon_motor_off:      # free the joint from PyBullet's motor once
            p.setJointMotorControl2(self.robot_id, joint_id, p.VELOCITY_CONTROL, targetVelocity=0.0, force=0.0,
                                    physicsClientId=self.client)
            self._tendon_motor_off.add(joint_id)
        c = self._ce_angle.get(joint_id, position)
        w_c_prev = self._ce_velocity.get(joint_id, 0.0)
        # excitation and activation of the antagonist pair (same rules as the servo path, driven from the CE angle)
        kp_step = min(1.0, CONFIG.muscle.position_gain * dt / CONFIG.dt) if CONFIG.muscle.servo_gain_in_time else CONFIG.muscle.position_gain
        drive = kp_step * (desired_angle - c) / dt - CONFIG.muscle.velocity_gain * w_c_prev
        if joint_id in self.muscle_params:
            mp = self.muscle_params[joint_id]
            a_pos, a_neg = self.muscle_activation[joint_id]
            if CONFIG.muscle.excitation == "graded":
                e = max(-1.0, min(1.0, drive / CONFIG.excitation_sat_speed))
                e_pos, e_neg = max(e, 0.0), max(-e, 0.0)
            else:
                e_pos, e_neg = float(drive > 0), float(drive < 0)
            a_pos = activation_step(a_pos, e_pos, mp["tau_act"], mp["tau_deact"], dt)
            a_neg = activation_step(a_neg, e_neg, mp["tau_act"], mp["tau_deact"], dt)
            self.muscle_activation[joint_id] = [a_pos, a_neg]
        else:
            a_pos, a_neg = float(drive > 0), float(drive < 0)
        # NEW (2026-12-27): per-joint strain from the genome with TENDON_STRAIN_MODE=gene (set in _init_muscles)
        strain = self.muscle_params.get(joint_id, {}).get("tendon_strain", CONFIG.muscle.tendon_strain)
        k_t = torque_cap / strain if torque_cap > 0 else 0.0
        inertia = self._joint_free_inertia(joint_id)
        denom = 1.0 + k_t * dt * dt / inertia
        def tendon(w_c):
            return k_t * (c + dt * w_c - position - dt * velocity) / denom
        def ce(w_c):
            return torque_cap * (a_pos * hill_force_fraction(1, w_c) - a_neg * hill_force_fraction(-1, w_c))
        vmax = CONFIG.hill.vmax
        lo_w, hi_w = -2.0 * vmax, 2.0 * vmax       # CE speed bounds; beyond vmax the concentric side is 0, eccentric saturates
        if tendon(lo_w) - ce(lo_w) >= 0.0:
            w_c = lo_w
        elif tendon(hi_w) - ce(hi_w) <= 0.0:
            w_c = hi_w
        else:
            for _ in range(60):
                mid = 0.5 * (lo_w + hi_w)
                if tendon(mid) - ce(mid) > 0.0:
                    hi_w = mid
                else:
                    lo_w = mid
                if hi_w - lo_w < 1e-9 * vmax:
                    break
            w_c = 0.5 * (lo_w + hi_w)
        torque = tendon(w_c)
        lo_lim, hi_lim = self._joint_limits_by_index().get(joint_id, (-math.inf, math.inf))
        self._ce_angle[joint_id] = min(max(c + dt * w_c, lo_lim - strain * 1.5), hi_lim + strain * 1.5)
        self._ce_velocity[joint_id] = w_c
        self._tendon_torque[joint_id] = torque
        p.setJointMotorControl2(self.robot_id, joint_id, p.TORQUE_CONTROL, force=torque, physicsClientId=self.client)
        self.last_hill_fraction[joint_id] = torque / torque_cap if torque_cap > 0 else 0.0
        self.last_motor_targets[joint_id] = desired_angle
        self.last_target_velocities[joint_id] = 0.0
        self.last_torque_caps[joint_id] = torque_cap
        self.last_motor_commands[joint_id] = desired_angle

    def actuate_joint(self, joint_id, desired_angle, dt, torque_cap=CONFIG.base_torque):
        """drive a joint toward desired_angle with position control"""
        if CONFIG.muscle.tendon:   # NEW (2026-12-21, cloud test)
            return self.actuate_tendon(joint_id, desired_angle, dt, torque_cap)
        # Push direction = sign of the servo drive (target error minus velocity damping); braking is eccentric, chasing is concentric.
        position, velocity, _, applied_torque = p.getJointState(
            self.robot_id, joint_id, physicsClientId=self.client
        )[:4]
        # finds the direction of the desired angle relative to current movement (opposing or complying with motion)
        kp_step = min(1.0, CONFIG.muscle.position_gain * dt / CONFIG.dt) if CONFIG.muscle.servo_gain_in_time else CONFIG.muscle.position_gain           # <----- why two DTs here?
        drive = kp_step * (desired_angle - position) / dt - CONFIG.muscle.velocity_gain * velocity
        push_direction = (drive > 0) - (drive < 0)
        # if activation is enabled, run muscle dynamics
        # OPTION 1 - EXPLICIT HILL FORCE CALCULATION
        if CONFIG.muscle.activation_enabled and joint_id in self.muscle_params:
            muscle_params = self.muscle_params[joint_id]
            a_pos, a_neg = self.muscle_activation[joint_id]
            # graded or non-graded muscle excitation
            if CONFIG.muscle.excitation == "graded":
                e = max(-1.0, min(1.0, drive / CONFIG.excitation_sat_speed))
                e_pos, e_neg = max(e, 0.0), max(-e, 0.0)
            else:
                e_pos = 1.0 if push_direction > 0 else 0.0
                e_neg = 1.0 if push_direction < 0 else 0.0
            # corresponding muscle activation
            a_pos = activation_step(a_pos, e_pos, muscle_params["tau_act"], muscle_params["tau_deact"], dt)
            a_neg = activation_step(a_neg, e_neg, muscle_params["tau_act"], muscle_params["tau_deact"], dt)
            self.muscle_activation[joint_id] = [a_pos, a_neg]
            # take into account hill force direction (explicit hill force)
            if push_direction == 0:
                hill_fraction = 0.0
            else:
                a_push, a_opp = (a_pos, a_neg) if push_direction > 0 else (a_neg, a_pos)
                hill_fraction = max(0.0, a_push * hill_force_fraction(push_direction, velocity)
                                    - a_opp * hill_force_fraction(-push_direction, velocity))
        else:
            a_push, a_opp = 1.0, 0.0
            hill_fraction = hill_force_fraction(push_direction, velocity)
        # OPTION 2 - IMPLICIT HILL FORCE CALCULATION
        if CONFIG.hill.implicit:
            v_prev = self._hill_prev_velocity.get(joint_id)
            self._hill_prev_velocity[joint_id] = velocity
            if push_direction != 0 and CONFIG.hill.enabled and torque_cap > 0.0:
                lo, hi = self._joint_limits_by_index().get(joint_id, (-math.inf, math.inf))
                at_hi, at_lo = position >= hi - CONFIG.hill.limit_tol, position <= lo + CONFIG.hill.limit_tol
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
        # take the hill fraction from either to find effective force needed for setJointMotorControl2() force
        effective_force = torque_cap * hill_fraction
        self.last_hill_fraction[joint_id] = hill_fraction
        # trigger the joint motor accordingly
        p.setJointMotorControl2(
            bodyUniqueId=self.robot_id,
            jointIndex=joint_id,
            controlMode=p.POSITION_CONTROL,
            targetPosition=desired_angle,
            targetVelocity=0.0,
            positionGain=kp_step,
            velocityGain=CONFIG.muscle.velocity_gain,
            force=effective_force,
            maxVelocity=CONFIG.motor.max_speed,
            physicsClientId=self.client
        )
        # Save requested target/control values for post-step diagnostics.
        self.last_motor_targets[joint_id] = desired_angle
        self.last_target_velocities[joint_id] = 0.0
        self.last_torque_caps[joint_id] = torque_cap
        self.last_motor_commands[joint_id] = desired_angle
