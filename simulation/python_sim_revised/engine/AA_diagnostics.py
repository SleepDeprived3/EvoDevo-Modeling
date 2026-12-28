"""
Per-step joint-state snapshot and the diagnostics CSV.

Moved from physics_engine_revised.py; see that file for the module layout.
"""

import pybullet as p
import numpy as np

from .AA_sim_config import CONFIG


class DiagnosticsMixin:
    """PyBulletWorld methods that record joint states and diagnostics."""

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
            if contact_distance >= -CONFIG.diagnostics.contact_penetration_eps:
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
            if contact_distance >= -CONFIG.diagnostics.contact_penetration_eps:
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
                and position <= lower_limit + CONFIG.diagnostics.joint_limit_eps
            )
            at_upper_limit = (
                upper_limit is not None
                and position is not None
                and position >= upper_limit - CONFIG.diagnostics.joint_limit_eps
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
