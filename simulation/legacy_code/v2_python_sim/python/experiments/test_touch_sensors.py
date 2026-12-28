"""test_touch_sensors.py

Synthetic-robot tests for touch sensing (2026-10-04 rewrite; see
claude/touch-sensing-fix.md):
  - collision spheres are full size (a resting sphere's centre sits at its radius)
  - receptive fields are angular (SENSOR_RECEPTIVE_HALF_ANGLE), so the same
    sensor directions fire at every body size
  - contacts are read in each sphere's centre frame, including child links
  - phasic (change-based) output: a short pulse on touch onset/release, silent
    while contact is unchanged

Run directly: `python3 test_touch_sensors.py`. Exits nonzero on failure.
"""
import math
import sys

import numpy as np
import pybullet as p

import simulation.python_sim.python.experiments.physics_engine_MULTI as pe
from simulation.python_sim.python.experiments.physics_engine_MULTI import PyBulletWorld, BodyPart, JointPart, SensorPart

failures = []


def check(label, condition, detail=""):
    print(f"[{'PASS' if condition else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        failures.append(label)


def tilt_from_down(deg, toward=(1.0, 0.0, 0.0)):
    """Unit vector `deg` degrees away from straight down, tilted toward `toward`."""
    a = math.radians(deg)
    t = np.array(toward, dtype=float)
    return tuple(np.array([0.0, 0.0, -1.0]) * math.cos(a) + t * math.sin(a))


def quiet(fn, *args, **kwargs):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def single_sphere(size, sensor_dirs, drop=0.05):
    world = PyBulletWorld(gravity=-10.0, headless=True)
    body = BodyPart(id=0, x=0.0, y=0.0, z=size + drop, size=size)
    sensors = [SensorPart(id=i, body_id=0, x=d[0], y=d[1], z=d[2]) for i, d in enumerate(sensor_dirs)]
    quiet(world.create_robot, [body], [], sensors)
    return world


def test_collision_radius_is_true_size():
    for size in (0.5, 1.0, 5.0):
        world = single_sphere(size, [(0, 0, -1)])
        quiet(world.settle)
        pos, _ = p.getBasePositionAndOrientation(world.robot_id, physicsClientId=world.client)
        world.disconnect()
        check(f"size {size}: resting centre height equals radius",
              abs(pos[2] - size) < pe.SENSOR_CONTACT_MARGIN, f"z={pos[2]:.4f}")


def test_angular_field_is_size_invariant():
    half = math.degrees(pe.SENSOR_RECEPTIVE_HALF_ANGLE)
    dirs = [(0, 0, -1), tilt_from_down(half - 5), tilt_from_down(half + 5), tilt_from_down(60), (0, 0, 1)]
    expected = [1, 1, 0, 0, 0]
    for size in (0.5, 1.0, 5.0, 10.0):
        world = single_sphere(size, dirs)
        quiet(world.settle)
        states = world._sensor_contact_states()
        world.disconnect()
        check(f"size {size}: in-field sensors = {expected}", states == expected, f"got {states}")


def test_rotated_body_uses_body_frame():
    # roll the sphere +90 deg about world x: body-local -y now points straight
    # down and body-local -z points sideways (world +y)
    world = single_sphere(1.0, [(0, -1, 0), (0, 0, -1)])
    quat = p.getQuaternionFromEuler([math.pi / 2, 0, 0])
    p.resetBasePositionAndOrientation(world.robot_id, [0, 0, 1.0], quat, physicsClientId=world.client)
    p.stepSimulation(physicsClientId=world.client)
    world.contact_callback.check_collisions(world.client)
    states = world._sensor_contact_states()
    world.disconnect()
    check("rotated body: local -y sensor (now facing ground) fires, local -z does not",
          states == [1, 0], f"got {states}")


def test_child_link_sensor_reads_sphere_centre_frame():
    # base and child side by side, both resting on the ground; hinge axis z
    r = 1.0
    world = PyBulletWorld(gravity=-10.0, headless=True)
    base = BodyPart(id=0, x=0.0, y=0.0, z=r + 0.02, size=r)
    child = BodyPart(id=1, x=2.3 * r, y=0.0, z=r + 0.02, size=r)
    joint = JointPart(id=0, base_body=0, other_body=1, px=r, py=0.0, pz=r + 0.02,
                      ax=0, ay=0, az=1, lower_limit=0.0, upper_limit=0.0, motor=False)
    sensors = [SensorPart(id=0, body_id=1, x=0, y=0, z=-1),            # child, facing ground
               SensorPart(id=1, body_id=1, x=1, y=0, z=0),             # child, facing outward
               SensorPart(id=2, body_id=0, x=0, y=0, z=-1)]            # base, facing ground
    quiet(world.create_robot, [base, child], [joint], sensors)
    quiet(world.settle)
    states = world._sensor_contact_states()
    world.disconnect()
    check("child link: ground-facing sensor fires, outward one does not; base sensor fires",
          states == [1, 0, 1], f"got {states}")


def test_non_ground_contact_counts():
    # any contact counts, not just the ground: rest a second object on top
    world = single_sphere(1.0, [(0, 0, 1), (0, 0, -1)])
    quiet(world.settle)
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.3, physicsClientId=world.client)
    p.createMultiBody(baseMass=0.5, baseCollisionShapeIndex=col, basePosition=[0, 0, 2.3 + 0.002],
                      physicsClientId=world.client)
    for _ in range(5):
        p.stepSimulation(physicsClientId=world.client)
    world.contact_callback.check_collisions(world.client)
    states = world._sensor_contact_states()
    world.disconnect()
    check("non-ground contact (object resting on top) fires the upward sensor", states == [1, 1], f"got {states}")


def test_contact_margin():
    # surfaces within SENSOR_CONTACT_MARGIN count as touching; beyond it they don't
    results = []
    for gap in (0.0, 0.5 * pe.SENSOR_CONTACT_MARGIN, 2.0 * pe.SENSOR_CONTACT_MARGIN):
        world = PyBulletWorld(gravity=0.0, headless=True)
        quiet(world.create_robot, [BodyPart(id=0, x=0, y=0, z=2.0, size=1.0)], [],
              [SensorPart(id=0, body_id=0, x=0, y=0, z=-1)])
        p.resetBasePositionAndOrientation(world.robot_id, [0, 0, 1.0 + gap], [0, 0, 0, 1],
                                          physicsClientId=world.client)
        p.stepSimulation(physicsClientId=world.client)
        world.contact_callback.check_collisions(world.client)
        results.append(world._sensor_contact_states()[0])
        world.disconnect()
    check("contact margin: touching and within-margin count, beyond-margin does not",
          results == [1, 1, 0], f"got {results}")


def test_phasic_pulses_on_change_only():
    pe.SENSOR_MODE = "phasic"
    world = single_sphere(1.0, [(0, 0, -1), (0, 0, 1)], drop=1.0)  # starts in the air, no settle
    world.weights_s2n = world.weights_n2n = world.weights_s2j = world.weights_n2j = []
    outputs = []
    for _ in range(240):
        world.step()
        outputs.append(list(world.sensor_touches))
    world.disconnect()
    down = [o[0] for o in outputs]
    up = [o[1] for o in outputs]
    first = down.index(1) if 1 in down else None
    # after the landing transient, the ground contact must be stable (no chatter)
    tail_pulses = sum(down[first + 60:]) if first is not None else -1
    check("phasic: landing produces a touch-onset pulse", first is not None, f"first pulse at step {first}")
    check("phasic: pulse lasts SENSOR_PULSE_STEPS steps",
          first is not None and down[first:first + pe.SENSOR_PULSE_STEPS] == [1] * pe.SENSOR_PULSE_STEPS,
          f"{down[first:first + pe.SENSOR_PULSE_STEPS + 2] if first is not None else None}")
    check("phasic: silent while resting contact is unchanged", tail_pulses == 0, f"pulses after settling={tail_pulses}")
    check("phasic: upward sensor never fires", sum(up) == 0, f"sum={sum(up)}")


def test_settle_primes_phasic_sensors():
    pe.SENSOR_MODE = "phasic"
    world = single_sphere(1.0, [(0, 0, -1)])
    world.weights_s2n = world.weights_n2n = world.weights_s2j = world.weights_n2j = []
    quiet(world.settle)
    pulses = 0
    for _ in range(120):
        world.step()
        pulses += sum(world.sensor_touches)
    world.disconnect()
    check("phasic: no spurious onset pulse after settle()", pulses == 0, f"pulses={pulses}")


def test_release_pulse():
    pe.SENSOR_MODE = "phasic"
    world = single_sphere(1.0, [(0, 0, -1)])
    world.weights_s2n = world.weights_n2n = world.weights_s2j = world.weights_n2j = []
    quiet(world.settle)
    p.resetBaseVelocity(world.robot_id, [0, 0, 6.0], [0, 0, 0], physicsClientId=world.client)  # hop
    outs = []
    for _ in range(30):
        world.step()
        outs.append(world.sensor_touches[0])
    world.disconnect()
    check("phasic: lift-off produces a release pulse", sum(outs[:5]) >= 1, f"first outputs {outs[:6]}")


def test_tonic_mode_still_available():
    pe.SENSOR_MODE = "tonic"
    world = single_sphere(1.0, [(0, 0, -1)])
    world.weights_s2n = world.weights_n2n = world.weights_s2j = world.weights_n2j = []
    quiet(world.settle)
    on = 0
    for _ in range(60):
        world.step()
        on += world.sensor_touches[0]
    world.disconnect()
    pe.SENSOR_MODE = "phasic"
    check("tonic: resting ground sensor reports 1 every step", on == 60, f"on={on}/60")


if __name__ == "__main__":
    test_collision_radius_is_true_size()
    test_angular_field_is_size_invariant()
    test_rotated_body_uses_body_frame()
    test_child_link_sensor_reads_sphere_centre_frame()
    test_non_ground_contact_counts()
    test_contact_margin()
    test_phasic_pulses_on_change_only()
    test_settle_primes_phasic_sensors()
    test_release_pulse()
    test_tonic_mode_still_available()
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {failures}")
        sys.exit(1)
    print("All checks passed.")
