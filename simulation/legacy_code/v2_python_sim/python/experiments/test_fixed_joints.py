"""test_fixed_joints.py

Tests for genome-rigid joints built as p.JOINT_FIXED at their clamped lock
angle, and for settle()'s posture hold (2026-10-04; see
claude/fixed-joints-and-posture.md).

Run directly: `python3 test_fixed_joints.py`. Exits nonzero on failure.
"""
import contextlib
import io
import math
import sys

import numpy as np
import pybullet as p

import simulation.python_sim.python.experiments.physics_engine_MULTI as pe
from simulation.python_sim.python.experiments.physics_engine_MULTI import PyBulletWorld, BodyPart, JointPart

failures = []


def check(label, condition, detail=""):
    print(f"[{'PASS' if condition else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        failures.append(label)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def two_body(lower, upper, motor=False, axis=(0, 1, 0), gravity=-10.0, child_r=0.5):
    """Base r=1 resting on the ground, child sticking out along +x."""
    world = PyBulletWorld(gravity=gravity, headless=True)
    base = BodyPart(id=0, x=0, y=0, z=1.0, size=1.0)
    child = BodyPart(id=1, x=1.0 + child_r + 0.2, y=0, z=1.0, size=child_r)
    joint = JointPart(id=0, base_body=0, other_body=1, px=1.0, py=0, pz=1.0,
                      ax=axis[0], ay=axis[1], az=axis[2],
                      lower_limit=lower, upper_limit=upper, motor=motor)
    quiet(world.create_robot, [base, child], [joint], [])
    return world, world.joint_parts[0]


def child_center(world):
    return np.array(p.getLinkState(world.robot_id, 0, physicsClientId=world.client)[0])


def test_joint_types():
    w, j = two_body(0.2, 0.2)
    t = p.getJointInfo(w.robot_id, 0, physicsClientId=w.client)[2]
    w.disconnect()
    check("rigid (lower == upper) joint is JOINT_FIXED", t == p.JOINT_FIXED and j.is_rigid)
    w, j = two_body(-0.2, 0.3)
    info = p.getJointInfo(w.robot_id, 0, physicsClientId=w.client)
    w.disconnect()
    # (getJointInfo doesn't report limits set via changeDynamics; check the stored range)
    check("free joint stays JOINT_REVOLUTE with its evolved range",
          info[2] == p.JOINT_REVOLUTE and not j.is_rigid and (j.lower_limit, j.upper_limit) == (-0.2, 0.3),
          f"type={info[2]} range=({j.lower_limit},{j.upper_limit})")


def test_fixed_pose_matches_hinge_at_lock_angle():
    lock = 0.25
    wf, jf = two_body(lock, lock, gravity=0.0)
    fixed_c = child_center(wf)
    wf.disconnect()
    wr, _ = two_body(-0.5, 0.5, gravity=0.0)
    p.resetJointState(wr.robot_id, 0, lock, physicsClientId=wr.client)
    rev_c = child_center(wr)
    wr.disconnect()
    check("fixed child pose == revolute child at the same angle",
          np.allclose(fixed_c, rev_c, atol=1e-6), f"fixed={np.round(fixed_c, 4)} revolute={np.round(rev_c, 4)}")


def test_lock_angle_is_clamped_to_safe_swing():
    for lock in (math.pi, -math.pi):
        w, j = two_body(lock, lock, gravity=0.0)
        theta_max = j.clamp_diag_theta_max
        pen = min([c[8] for c in p.getContactPoints(w.robot_id, w.robot_id, physicsClientId=w.client)] or [1.0])
        w.disconnect()
        check(f"lock {lock:+.3f} -> fixed at {math.copysign(1, lock):+.0f}*theta_max, no parent overlap",
              abs(j.fixed_angle - math.copysign(theta_max, lock)) < 1e-9 and pen > -1e-6,
              f"fixed_angle={j.fixed_angle:.4f} theta_max={theta_max:.4f}")


def test_rigid_joint_holds_under_gravity():
    # previously a passive zero-width revolute limit let the child droop toward the lock
    w, j = two_body(0.0, 0.0, motor=False)
    start = child_center(w)
    for _ in range(300):
        p.stepSimulation(physicsClientId=w.client)
    # compare relative to the base: the whole body may shift a little on the ground
    base = np.array(p.getBasePositionAndOrientation(w.robot_id, physicsClientId=w.client)[0])
    rel = child_center(w) - base
    w.disconnect()
    check("passive rigid joint holds its shape under gravity",
          np.allclose(rel, start - np.array([0, 0, 1.0]), atol=0.02), f"child-base={np.round(rel, 3)}")


def test_subtree_rotates_and_free_joint_still_actuated():
    world = PyBulletWorld(gravity=0.0, headless=True)
    a, b = 0.6, 0.4
    bodies = [BodyPart(id=0, x=0, y=0, z=1.0, size=1.0),
              BodyPart(id=1, x=1.0 + 2 * a, y=0, z=1.0, size=a),
              BodyPart(id=2, x=1.0 + 2 * a + 2 * b + 0.2, y=0, z=1.0, size=b)]
    joints = [JointPart(id=0, base_body=0, other_body=1, px=1.0, py=0, pz=1.0, ax=0, ay=0, az=1,
                        lower_limit=0.3, upper_limit=0.3, motor=True),            # rigid strut, bent 0.3 rad
              JointPart(id=1, base_body=1, other_body=2, px=1.0 + 2 * a, py=0, pz=1.0, ax=0, ay=0, az=1,
                        lower_limit=-0.4, upper_limit=0.4, motor=True)]           # free, motorized
    quiet(world.create_robot, bodies, joints, [])
    i0, i1 = world.joint_indices_map[0], world.joint_indices_map[1]
    pivot = np.array(p.getLinkState(world.robot_id, i1, physicsClientId=world.client)[4])
    grandchild = np.array(p.getLinkState(world.robot_id, i1, physicsClientId=world.client)[0])
    # expected: second pivot and grandchild rotated 0.3 rad about z around the first pivot (1,0,1)
    rot = np.array([[math.cos(0.3), -math.sin(0.3), 0], [math.sin(0.3), math.cos(0.3), 0], [0, 0, 1]])
    j0, j1 = world.joint_parts[0], world.joint_parts[1]
    p0 = np.array([j0.px, j0.py, j0.pz])              # strut pivot (as placed)
    unbent_pivot1 = np.array([j1.px, j1.py, j1.pz])   # second pivot before bending
    exp_pivot = p0 + rot @ (unbent_pivot1 - p0)
    base_now = np.array(p.getBasePositionAndOrientation(world.robot_id, physicsClientId=world.client)[0])
    exp_pivot = exp_pivot + (base_now - np.array([bodies[0].x, bodies[0].y, bodies[0].z]))  # ground-clearance shift
    check("grandchild's joint moves with the bent strut",
          np.allclose(pivot, exp_pivot, atol=1e-4), f"pivot={np.round(pivot, 4)} expected={np.round(exp_pivot, 4)}")
    check("grandchild stays outside the strut", np.linalg.norm(grandchild - p0) > 1.0)
    # network indexing: one virtual sensor drives joint 0 (rigid, ignored) and joint 1 (free)
    world.weights_s2j = [[5.0, 0.8]]
    world._run_controller([1], advance=True)
    expected = max(min(world.tanh(0.8) * math.pi, 0.4), -0.4)
    check("free joint after a fixed joint reads its own network column",
          abs(world.last_motor_commands.get(i1, 99) - expected) < 1e-9 and i0 not in world.last_motor_commands,
          f"cmd={world.last_motor_commands.get(i1)} expected={expected:.4f}")
    world.disconnect()


def test_overlapping_lock_falls_back_to_zero():
    # two equal children 60 deg apart on the base; rotating child A by +theta_max
    # about z swings it into child B, so A must fall back to its spawn angle
    world = PyBulletWorld(gravity=0.0, headless=True)
    d = 2.12
    phi = math.radians(60)
    bodies = [BodyPart(id=0, x=0, y=0, z=1.0, size=1.0),
              BodyPart(id=1, x=d, y=0, z=1.0, size=1.0),
              BodyPart(id=2, x=d * math.cos(phi), y=d * math.sin(phi), z=1.0, size=1.0)]
    joints = [JointPart(id=0, base_body=0, other_body=1, px=1.0, py=0, pz=1.0, ax=0, ay=0, az=1,
                        lower_limit=math.pi, upper_limit=math.pi, motor=False),
              JointPart(id=1, base_body=0, other_body=2, px=math.cos(phi), py=math.sin(phi), pz=1.0,
                        ax=0, ay=0, az=1, lower_limit=0.0, upper_limit=0.0, motor=False)]
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        rid = world.create_robot(bodies, joints, [])
    j0 = next(j for j in world.joint_parts if j.id == 0)
    pen = min([c[8] for c in p.getContactPoints(rid, rid, physicsClientId=world.client)] or [1.0])
    world.disconnect()
    check("lock pose that would overlap a sibling falls back to 0 (robot still built)",
          rid is not None and j0.fixed_angle_fell_back and j0.fixed_angle == 0.0 and pen > -1e-6,
          f"fell_back={j0.fixed_angle_fell_back} min_contact_dist={pen:.4f}")


def _snap_run(hold):
    pe.SETTLE_HOLDS_POSTURE = hold
    # free motorized joint whose range excludes 0: opening command = 0.3 (clamped)
    w, j = two_body(0.3, 0.5, motor=True)
    quiet(w.settle)
    angle_after_settle = p.getJointState(w.robot_id, 0, physicsClientId=w.client)[0]
    start = np.array(p.getBasePositionAndOrientation(w.robot_id, physicsClientId=w.client)[0])
    max_joint_speed = 0.0
    for _ in range(120):
        w.step()
        max_joint_speed = max(max_joint_speed, abs(p.getJointState(w.robot_id, 0, physicsClientId=w.client)[1]))
    end = np.array(p.getBasePositionAndOrientation(w.robot_id, physicsClientId=w.client)[0])
    w.disconnect()
    pe.SETTLE_HOLDS_POSTURE = True
    return angle_after_settle, max_joint_speed, float(np.linalg.norm((end - start)[:2]))


def test_settle_takes_up_the_snap():
    a_hold, v_hold, d_hold = _snap_run(True)
    a_pass, v_pass, d_pass = _snap_run(False)
    check("posture hold: joint already at its opening command when scoring starts",
          abs(a_hold - 0.3) < 0.02, f"angle={a_hold:.4f}")
    check("posture hold: no joint motion in the scored episode",
          v_hold < 0.05, f"max |joint vel|={v_hold:.4f} (passive settle: {v_pass:.3f})")
    check("passive settle (old behaviour) still snaps in the scored episode",
          v_pass > 0.5, f"angle after settle={a_pass:.4f}, max |vel|={v_pass:.3f}")


def test_gen99_snap_genome_no_longer_moves():
    # sim9 from the real gen-99 population (fitness 26.30 via snap + cartwheel):
    # base 1.8 under a 9.0 child, rigid motorized joint locked at -pi (z-up coordinates)
    world = PyBulletWorld(gravity=-10.0, headless=True)
    bodies = [BodyPart(id=0, x=0, y=0, z=1.9, size=1.8), BodyPart(id=1, x=0, y=0, z=12.7, size=9.0)]
    joints = [JointPart(id=0, base_body=0, other_body=1, px=0, py=0, pz=3.7, ax=1, ay=0, az=0,
                        lower_limit=-3.14159, upper_limit=-3.14159, motor=True)]
    quiet(world.create_robot, bodies, joints, [])
    quiet(world.settle)
    for _ in range(1001):
        world.step()
    pos = p.getBasePositionAndOrientation(world.robot_id, physicsClientId=world.client)[0]
    dist = math.hypot(pos[0] - world.origin_x, pos[1] - world.origin_y)
    world.disconnect()
    check("gen-99 snap genome (was 26.30) now scores ~0", dist < 0.05, f"scored displacement={dist:.4f}")


if __name__ == "__main__":
    test_joint_types()
    test_fixed_pose_matches_hinge_at_lock_angle()
    test_lock_angle_is_clamped_to_safe_swing()
    test_rigid_joint_holds_under_gravity()
    test_subtree_rotates_and_free_joint_still_actuated()
    test_overlapping_lock_falls_back_to_zero()
    test_settle_takes_up_the_snap()
    test_gen99_snap_genome_no_longer_moves()
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {failures}")
        sys.exit(1)
    print("All checks passed.")
