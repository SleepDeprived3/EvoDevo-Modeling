"""
Spawn placement: overlap checks, sibling offsets and pruning, limb relocation,
hinge-swing sweeps and the geometrically safe range-of-motion clamp.

Moved from physics_engine_revised.py; see that file for the module layout.
"""

import numpy as np
import math
from collections import deque

from .AA_sim_config import CONFIG

from .geometry import _fibonacci_dirs, _rotation_between


# Limb overlap policy: 'remove' prunes a limb that would overlap an already-placed body;
# 'push_siblings' moves it outward first.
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

# NEW (2026-11-11b): RELOCATE_CLEARANCE='swept' requires a relocated limb (and every limb in a
# relocated subtree) to keep that clearance across its whole hinge range, not only at rest:
# its sphere is sampled at RELOCATE_SWEEP_SAMPLES angles over the (clamped) range plus 0, and
# every sample must clear every other placed body's samples (ancestors' rest positions only).
# Limbs that were never moved are checked only against moved ones, so robots without
# relocation are built exactly as under 'remove'. Default 'swept'; 'rest' = the first version
# (2026-11-11), kept only for comparison: it lets limbs press together and inject energy.

# Collision radius = body size (the old 0.95 margin let spheres swing through each other).

# A joint whose geometrically safe swing is smaller than this (rad; CONFIG.placement.min_usable_swing_rad) is locked at its rest angle.



def _sweep_centers(pivot, center, axis, lo, hi, n=CONFIG.placement.relocate_sweep_samples):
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
    safe = CONFIG.placement.collision_radius_scale * (parent_radius + child_radius) + gap
    tm = _max_safe_swing_angle(parent_radius, child_radius + joint_gap, float(np.dot(axis / n, mount_dir)), safe)
    return _clamp_range_to_safe_swing(lo, hi, tm)




_RELOCATE_DIRS = _fibonacci_dirs()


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


class PlacementMixin:
    """PyBulletWorld methods that resolve body placement before building."""

    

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
                if penetration > CONFIG.placement.body_overlap_tolerance:
                    overlaps.append((body_a.id, body_b.id, penetration))
        return overlaps

    @staticmethod
    def _spheres_overlap(center_a, radius_a, center_b, radius_b):
        """True if two spheres interpenetrate by more than BODY_OVERLAP_TOLERANCE."""
        distance = np.linalg.norm(np.asarray(center_a) - np.asarray(center_b))
        penetration = (radius_a + radius_b) - distance
        return penetration > CONFIG.placement.body_overlap_tolerance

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
                if CONFIG.body.body_size_ratio > 0:
                    # developmental size bound (see SEGMENT_SIZE_RATIO)
                    lo, hi = parent_radius / CONFIG.body.body_size_ratio, parent_radius * CONFIG.body.body_size_ratio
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
                    '''
                    print(
                        f"WARNING: body {child_id} originally coincided with "
                        f"parent {parent_id}; falling back to joint axis for "
                        "mount direction."
                    )
                    '''
                else:
                    mount_dir = mount_dir / norm

                # determiniing needed offset for overlapping joints based on parent/child radii
                gap = CONFIG.placement.sibling_min_gap_fraction * min(parent_radius, child_radius)
                joint_gap = CONFIG.placement.joint_gap_fraction * min(parent_radius, child_radius)
                base_distance = parent_radius + child_radius + joint_gap
 
                if CONFIG.placement.limb_overlap_mode in ("remove", "relocate"):
                    obstacles = [(visited[other_id], body_map[other_id].size)
                                 for other_id in visited if other_id != parent_id]
                    max_offset_mult = 1.0
                elif CONFIG.placement.limb_overlap_mode == "push_siblings":
                    obstacles = placed_siblings
                    max_offset_mult = CONFIG.placement.max_sibling_offset_mult
                else:
                    raise ValueError(f"unknown LIMB_OVERLAP_POLICY {CONFIG.placement.limb_overlap_mode!r}")

                offset_mult = 1.0
                accepted_center = None
                while offset_mult <= max_offset_mult + 1e-9:
                    candidate_center = parent_center + mount_dir * base_distance * offset_mult
                    if all(
                        not PlacementMixin._spheres_overlap(
                            candidate_center, child_radius, obs_center, obs_radius
                        )
                        for obs_center, obs_radius in obstacles
                    ):
                        accepted_center = candidate_center
                        break
                    offset_mult += CONFIG.placement.sibling_offset_step
 
                # NEW (2026-11-11, 'relocate'): the requested direction must also respect the
                # 45-deg limb-bud zone of any sibling that was relocated next to it
                if (CONFIG.placement.limb_overlap_mode == "relocate" and accepted_center is not None
                        and relocated_dirs[parent_id]
                        and max(float(np.dot(mount_dir, d)) for d in relocated_dirs[parent_id])
                        > math.cos(CONFIG.placement.relocate_exclusion_rad)):
                    accepted_center = None
                # NEW (2026-11-11b): swept clearance (see RELOCATE_CLEARANCE)
                swept = CONFIG.placement.limb_overlap_mode == "relocate" and CONFIG.placement.relocate_clearance == "swept"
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
                            need = child_radius + orad + CONFIG.placement.relocate_clearance_fraction * min(child_radius, orad)
                            if np.min(np.linalg.norm(S[:, None, :] - O[None, :, :], axis=2)) < need:
                                return False
                        return True
                    if accepted_center is not None and not _sweep_ok(
                            accepted_center, parent_center + mount_dir * parent_radius,
                            np.array([joint.ax, joint.ay, joint.az], float),
                            only_moved=(parent_rot is None)):
                        accepted_center = None
                # NEW (2026-11-11, 'relocate'): search the nearest free direction
                if CONFIG.placement.limb_overlap_mode == "relocate" and accepted_center is None:
                    C = _RELOCATE_DIRS
                    ok = np.ones(len(C), dtype=bool)
                    excluded = placed_dirs[parent_id] + ([attach_dir[parent_id]] if parent_id in attach_dir else [])
                    if excluded:
                        ok &= (C @ np.array(excluded).T).max(axis=1) <= math.cos(CONFIG.placement.relocate_exclusion_rad)
                    centers = parent_center + C * base_distance
                    for obs_center, obs_radius in obstacles:
                        need = child_radius + obs_radius + CONFIG.placement.relocate_clearance_fraction * min(child_radius, obs_radius)
                        ok &= np.linalg.norm(centers - np.asarray(obs_center), axis=1) >= need
                    chosen = None
                    if ok.any():
                        cand = np.flatnonzero(ok)
                        order = cand[np.argsort(-(C[cand] @ mount_dir), kind='stable')]
                        axis0 = np.array([joint.ax, joint.ay, joint.az], float)
                        for idx in (order[:CONFIG.placement.relocate_max_tries] if swept else order[:1]):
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
                                   if CONFIG.placement.limb_overlap_mode == "remove"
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
                safe_distance = CONFIG.placement.collision_radius_scale * (parent_radius + child_radius) + gap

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
                    '''
                    print(
                        f"WARNING: joint {joint.id} (parent {parent_id} -> "
                        f"child {child_id}) had an inverted evolved range "
                        f"(lower={joint.upper_limit:.4f} > upper="
                        f"{joint.lower_limit:.4f} before repair) -- sorted "
                        f"into [{joint.lower_limit:.4f}, {joint.upper_limit:.4f}]. "
                        f"Left unrepaired, this joint would ignore its ANN "
                        f"input entirely (see the comment above this print)."
                    )
                    '''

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
                    if theta_max < CONFIG.placement.min_usable_swing_rad:
                        '''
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
                        '''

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
