"""
Robot construction: blueprints -> one PyBullet multibody (create_robot).

Moved from physics_engine_revised.py; see that file for the module layout.
"""

import pybullet as p
import numpy as np
import math
from collections import deque

from .AA_sim_config import CONFIG

from .geometry import _unit
from .ground import rolling_friction_for_radius, spinning_friction_for_radius
from .muscle_behavior import biological_torque_cap
from .parts import InvalidBodyPlanError
from .AA_placement import PlacementMixin


class BuilderMixin:
    """PyBulletWorld methods that build the robot multibody."""


    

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

        # NEW (2026-12-14, BUILT_ONLY_WIRING): each joint's position in the blueprint, before any limb is pruned. The
        # network's joint columns are numbered this way, so with BUILT_ONLY_WIRING a pruned joint no longer shifts the
        # joints after it onto its column (legacy behaviour renumbers the kept joints 0..n-1).
        blueprint_position_by_joint_id = {joint.id: index for index, joint in enumerate(joint_blueprints)}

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
        if CONFIG.wiring.built_only:
            blueprint_joint_index_by_id = {joint.id: blueprint_position_by_joint_id[joint.id]
                                           for joint in joint_blueprints}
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
        base_mass = base_volume * CONFIG.body.density * CONFIG.body.mass_scale

        # >>> debug

        # create a collision shape and visual shape for the base body
        base_col_id = p.createCollisionShape(
            p.GEOM_SPHERE, 
            radius = base_size * CONFIG.placement.collision_radius_scale,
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
            link_masses.append(child_volume * CONFIG.body.density * CONFIG.body.mass_scale)

            # offset from joint pivot to child body center
            # (to determine where to place collision and visual shapes relative to the joint)
            child_offset = (child_com - pivot_world).tolist()

            # adding collision shapes and graphics shapes
            col_id = p.createCollisionShape(
                p.GEOM_SPHERE, 
                radius=child_blueprint.size * CONFIG.placement.collision_radius_scale,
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
            limit_force = CONFIG.muscle.joint_limit_force_stiffness * biological_torque_cap(child_size)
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
                maxJointVelocity=CONFIG.motor.speed_backstop,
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
                lateralFriction = CONFIG.friction.friction,
                rollingFriction = rolling_friction_for_radius(
                    base_size if link_idx < 0 else link_body_sizes[link_idx]),
                spinningFriction = spinning_friction_for_radius(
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
                if PlacementMixin._spheres_overlap(spheres[a][0], spheres[a][1], spheres[b][0], spheres[b][1]):
                    return True
        return False
