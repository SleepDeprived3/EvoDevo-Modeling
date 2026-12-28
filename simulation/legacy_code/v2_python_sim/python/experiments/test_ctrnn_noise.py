"""test_ctrnn_noise.py

Tests for intrinsic CTRNN neural noise (2026-10-04; see claude/ctrnn-noise.md):
  - an isolated neuron's stationary SD matches NEURON_NOISE_SD, at dt and dt/2
  - initial neuron state is drawn from N(0, NEURON_NOISE_SD)
  - same seed -> identical run; different seed -> different run
  - settle()'s posture hold draws no noise
  - NEURON_NOISE_SD = 0 reproduces the deterministic, noise-free controller

Run directly: `python3 test_ctrnn_noise.py`. Exits nonzero on failure.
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


def isolated_neuron_sd(dt, n=400, steps=4000, burn=400, seed=7):
    world = PyBulletWorld(gravity=0.0, dt=dt, headless=True, noise_seed=seed)
    world.weights_n2n = []                       # no recurrence: pure leak + noise
    samples = []
    for t in range(steps):
        world._update_ctrnn_neurons([0.0] * n)
        if t >= burn:
            samples.append(np.array(world.neuron_state))
    world.disconnect()
    return float(np.std(np.concatenate(samples)))


def test_stationary_sd():
    sd = pe.NEURON_NOISE_SD
    s1 = isolated_neuron_sd(pe.DT)
    s2 = isolated_neuron_sd(pe.DT / 2, steps=8000, burn=800)
    check("isolated neuron stationary SD ~= NEURON_NOISE_SD at dt", abs(s1 / sd - 1) < 0.05, f"SD={s1:.4f} target={sd}")
    check("... and at dt/2 (step-size independent)", abs(s2 / sd - 1) < 0.05, f"SD={s2:.4f} target={sd}")


def test_initial_state_distribution():
    world = PyBulletWorld(gravity=0.0, headless=True, noise_seed=3)
    world._ensure_neuron_state(5000)
    y = np.array(world.neuron_state)
    world.disconnect()
    check("initial state ~ N(0, NEURON_NOISE_SD)",
          abs(y.mean()) < 0.01 and abs(y.std() / pe.NEURON_NOISE_SD - 1) < 0.05,
          f"mean={y.mean():.4f} sd={y.std():.4f}")


def oscillator_robot(seed, noise_sd=None):
    """Two-body robot with one free motorized joint driven by a 2-neuron
    CTRNN (center-crossing oscillator wiring), no sensors."""
    old = pe.NEURON_NOISE_SD
    if noise_sd is not None:
        pe.NEURON_NOISE_SD = noise_sd
    world = PyBulletWorld(gravity=-10.0, headless=True, noise_seed=seed)
    bodies = [BodyPart(id=0, x=0, y=0, z=1.0, size=1.0), BodyPart(id=1, x=1.62, y=0, z=1.0, size=0.5)]
    joints = [JointPart(id=0, base_body=0, other_body=1, px=1.0, py=0, pz=1.0, ax=0, ay=0, az=1,
                        lower_limit=-0.4, upper_limit=0.4, motor=True)]
    quiet(world.create_robot, bodies, joints, [])
    world.weights_s2n = [[0.0, 0.0]]              # one (silent) input slot -> 2 neurons
    world.weights_n2n = [[4.5, 1.0], [-1.0, 4.5]]
    world.weights_s2j = [[0.0]]
    world.weights_n2j = [[1.0], [0.0]]
    world.sensors = []
    pe.NEURON_NOISE_SD = old
    return world


def run_trace(seed, steps=300, noise_sd=None):
    old = pe.NEURON_NOISE_SD
    if noise_sd is not None:
        pe.NEURON_NOISE_SD = noise_sd
    w = oscillator_robot(seed)
    w.sensor_touches = [0]
    trace = []
    for _ in range(steps):
        w._run_controller([0], advance=True)
        p.stepSimulation(physicsClientId=w.client)
        trace.append(list(w.neuron_state))
    w.disconnect()
    pe.NEURON_NOISE_SD = old
    return np.array(trace)


def test_seed_determinism():
    a, b, c = run_trace(11), run_trace(11), run_trace(12)
    check("same seed -> identical neuron trajectory", np.array_equal(a, b))
    check("different seed -> different trajectory", not np.allclose(a, c))


def test_zero_noise_is_deterministic_and_seed_independent():
    a, b = run_trace(11, noise_sd=0.0), run_trace(99, noise_sd=0.0)
    check("NEURON_NOISE_SD = 0: seed has no effect", np.array_equal(a, b))
    check("NEURON_NOISE_SD = 0: starts from the +/-1e-3 seed (pre-noise behaviour)",
          np.allclose(a[0], [1e-3, -1e-3], atol=1e-2) and abs(a[0][0] - a[0][1]) > 0)


def test_posture_hold_draws_no_noise():
    w = oscillator_robot(5)
    w.sensor_touches = [0]
    quiet(w.settle)
    after_settle = w._noise_rng.bit_generator.state
    # reference: a fresh generator with the same seed that drew only the initial state
    ref = np.random.default_rng(np.random.SeedSequence([5, pe.NOISE_STREAM_ID]))
    ref.normal(0.0, pe.NEURON_NOISE_SD, 2)
    w.disconnect()
    check("settle() posture hold consumes no noise draws (only the initial-state draw)",
          after_settle == ref.bit_generator.state)


if __name__ == "__main__":
    test_stationary_sd()
    test_initial_state_distribution()
    test_seed_determinism()
    test_zero_noise_is_deterministic_and_seed_independent()
    test_posture_hold_draws_no_noise()
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {failures}")
        sys.exit(1)
    print("All checks passed.")
