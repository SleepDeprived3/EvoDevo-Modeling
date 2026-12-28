"""
Settle:
Methods for passive pre-simulation robot settling and self-penetration measurement.

KJH
"""

import pybullet as p
import numpy as np
import math

from .AA_sim_config import CONFIG

from .parts import InvalidBodyPlanError


class SettleMixin:
    """PyBulletWorld methods that settle the robot before scoring."""


    def max_self_penetration(self):
        """Finds the deepest initial contact between two of the robot's own bodies, as a fraction of the smaller body's radius."""
        # returns 0 if none
        if self.robot_id is None:
            return 0.0
        size_of_link = {}
        # finds the size of all bodies
        for bp in self.body_parts:
            if bp.id in self.bodies:
                size_of_link[self.bodies[bp.id]] = float(bp.size)
        worst = 0.0
        # finds the largest amount of (relative) contact by looping over all contact points
        for cp in p.getContactPoints(bodyA=self.robot_id, bodyB=self.robot_id, physicsClientId=self.client):
            if cp[8] >= 0.0:
                continue
            r = min(size_of_link.get(cp[3], 1e9), size_of_link.get(cp[4], 1e9))
            if r < 1e8:
                worst = max(worst, -cp[8] / r)
        return worst


    def settle(
            self, 
            max_steps=CONFIG.settle.max_steps,
            linear_velocity_threshold=CONFIG.settle.linear_velocity_threshold,
            angular_velocity_threshold=CONFIG.settle.angular_velocity_threshold,
            stable_steps_required=CONFIG.settle.stable_steps_required
            ):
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
                if CONFIG.settle.holds_posture:
                    # Posture hold: drive motorised joints to the controller's opening command
                    # (CTRNN not advanced).
                    if CONFIG.sensor.mode == "tonic" and self.contact_callback.contact_points:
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
        if CONFIG.settle.perturb:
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
                q_tilt = p.getQuaternionFromAxisAngle(ax_vec, CONFIG.settle.tilt_rad)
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
                while used < CONFIG.settle.kick_max_steps and quiet_chunks < 3:
                    _, n2 = _one_pass(60, 10 ** 9)
                    used += n2
                    now = np.array(p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)[0])
                    quiet_chunks = quiet_chunks + 1 if np.linalg.norm(now - last) < CONFIG.settle.drift_tol else 0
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
        if CONFIG.settle.reject_penetration and self.settle_max_self_penetration > CONFIG.settle.penetration_fraction:
            raise InvalidBodyPlanError(
                f"settled posture has self-penetration {self.settle_max_self_penetration:.3f} "
                f"of the smaller radius (limit {CONFIG.settle.penetration_fraction})")

        # NEW (2026-12-14, restored 2026-12-27): the origin is the scored point (base by default, centre of mass with FITNESS_POINT=com)
        base_position = self.scored_position()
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
