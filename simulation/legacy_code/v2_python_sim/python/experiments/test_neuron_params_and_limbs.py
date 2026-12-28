"""test_neuron_params_and_limbs.py

Tests for (2026-10-10; see claude/neuron-bias-tau-and-limbs.md):
  - per-neuron CTRNN bias and time constant hooks (PyBulletWorld.neuron_bias /
    neuron_tau; not populated by main.py since the genome change was reverted,
    so every neuron uses NEURON_BIAS / NEURON_TIME_CONSTANT)
  - LIMB_OVERLAP_POLICY = "remove": a limb whose body would overlap any
    already-placed body is removed (with its subtree) instead of being pushed
    outward or causing the whole robot to be rejected

Run directly: `python3 test_neuron_params_and_limbs.py`. Exits nonzero on failure.
"""
import contextlib
import io
import math
import os
import sys
import tempfile

import numpy as np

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


# ---------------------------------------------------------------- neuron params

def test_per_neuron_tau_sets_decay_rate():
    old = pe.NEURON_NOISE_SD
    pe.NEURON_NOISE_SD = 0.0
    w = PyBulletWorld(gravity=0.0, headless=True)
    w.weights_n2n = []
    w.neuron_tau = [0.05, 0.5]
    w.neuron_bias = [0.0, 0.0]
    w.neuron_state = [1.0, 1.0]
    w._update_ctrnn_neurons([0.0, 0.0])
    y = list(w.neuron_state)
    w.disconnect()
    pe.NEURON_NOISE_SD = old
    exp = [1.0 - w.dt / 0.05, 1.0 - w.dt / 0.5]
    check("each neuron decays with its own time constant", np.allclose(y, exp), f"got {np.round(y, 5)} expected {np.round(exp, 5)}")


def test_per_neuron_bias_enters_activation():
    old = pe.NEURON_NOISE_SD
    pe.NEURON_NOISE_SD = 0.0
    w = PyBulletWorld(gravity=0.0, headless=True)
    w.weights_n2n = []
    w.neuron_bias = [1.5, -0.5]
    w.neuron_tau = [0.1, 0.1]
    w.neuron_state = [0.0, 0.0]
    out = w._update_ctrnn_neurons([0.0, 0.0])
    w.disconnect()
    pe.NEURON_NOISE_SD = old
    check("output is sigma(y + bias_i)", np.allclose(out, [w.tanh(1.5), w.tanh(-0.5)]), f"got {np.round(out, 4)}")


def test_defaults_and_tau_floor():
    w = PyBulletWorld(gravity=0.0, headless=True)
    w.neuron_bias = [0.3]
    w.neuron_tau = [0.001]                       # below the stability floor
    b, t = w._neuron_params(3)
    w.disconnect()
    check("missing neurons fall back to global defaults; tau clamped to 2*dt",
          b == [0.3, pe.NEURON_BIAS, pe.NEURON_BIAS]
          and abs(t[0] - pe.NEURON_TAU_MIN_STEPS * w.dt) < 1e-12
          and t[1:] == [pe.NEURON_TIME_CONSTANT] * 2,
          f"biases={b} taus={np.round(t, 4)}")


def test_noise_sd_independent_of_tau():
    w = PyBulletWorld(gravity=0.0, headless=True, noise_seed=4)
    w.weights_n2n = []
    n = 300
    w.neuron_tau = [0.05] * (n // 2) + [0.5] * (n // 2)
    w.neuron_bias = [0.0] * n
    samples = []
    for t in range(4000):
        w._update_ctrnn_neurons([0.0] * n)
        if t >= 600:
            samples.append(np.array(w.neuron_state))
    w.disconnect()
    s = np.array(samples)
    fast, slow = s[:, : n // 2].std(), s[:, n // 2:].std()
    sd = pe.NEURON_NOISE_SD
    check("stationary noise SD ~= NEURON_NOISE_SD for fast and slow neurons",
          abs(fast / sd - 1) < 0.10 and abs(slow / sd - 1) < 0.10, f"tau=0.05: {fast:.4f}  tau=0.5: {slow:.4f}")


def test_main_uses_global_defaults():
    import simulation.python_sim.python.experiments.main as main
    src = open(main.__file__).read()
    check("main.py does not load per-neuron parameters (global defaults apply)",
          "np_bf" not in src and pe.NEURON_BIAS == 0.0 and pe.NEURON_TIME_CONSTANT == 0.1)


# ---------------------------------------------------------------- limbs

def build(bodies, joints, policy):
    old = pe.LIMB_OVERLAP_POLICY
    pe.LIMB_OVERLAP_POLICY = policy
    w = PyBulletWorld(gravity=0.0, headless=True)
    try:
        quiet(w.create_robot, bodies, joints, [])
        result = ("built", sorted(b.id for b in w.body_parts), w)
    except pe.InvalidBodyPlanError:
        result = ("rejected", None, w)
    pe.LIMB_OVERLAP_POLICY = old
    return result


def twin_mounts():
    # two children on (almost) the same mount direction of the base
    bodies = [BodyPart(id=0, x=0, y=0, z=1.0, size=1.0),
              BodyPart(id=1, x=2.1, y=0, z=1.0, size=1.0),
              BodyPart(id=2, x=2.1, y=0.01, z=1.0, size=1.0)]
    joints = [JointPart(id=0, base_body=0, other_body=1, px=1, py=0, pz=1, ax=0, ay=0, az=1,
                        lower_limit=-0.3, upper_limit=0.3, motor=True),
              JointPart(id=1, base_body=0, other_body=2, px=1, py=0.005, pz=1, ax=0, ay=0, az=1,
                        lower_limit=-0.3, upper_limit=0.3, motor=True)]
    return bodies, joints


def folding_chain():
    # base -> child (+x) -> grandchild pointing back toward the base
    bodies = [BodyPart(id=0, x=0, y=0, z=1.0, size=1.0),
              BodyPart(id=1, x=2.2, y=0, z=1.0, size=1.0),
              BodyPart(id=2, x=0.9, y=0.4, z=1.0, size=0.8)]
    joints = [JointPart(id=0, base_body=0, other_body=1, px=1, py=0, pz=1, ax=0, ay=0, az=1,
                        lower_limit=-0.3, upper_limit=0.3, motor=True),
              JointPart(id=1, base_body=1, other_body=2, px=1.25, py=0.1, pz=1, ax=0, ay=0, az=1,
                        lower_limit=-0.3, upper_limit=0.3, motor=True)]
    return bodies, joints


def test_twin_limb_removed_not_pushed():
    status, ids, w = build(*twin_mounts(), policy="remove")
    w.disconnect()
    check('"remove": second limb on the same mount is removed, robot still built',
          status == "built" and ids == [0, 1], f"{status} bodies={ids}")
    status, ids, w = build(*twin_mounts(), policy="push_siblings")
    pushed = None
    if status == "built":
        c2 = [b for b in w.body_parts if b.id == 2]
        pushed = c2 and np.linalg.norm([c2[0].x, c2[0].y, c2[0].z - 1.0]) > 2.2 * 1.5
    w.disconnect()
    check('"push_siblings" (old behaviour) still pushes the twin outward', status == "built" and ids == [0, 1, 2] and pushed,
          f"{status} bodies={ids}")


def test_folding_grandchild_removed_instead_of_rejecting():
    status, ids, w = build(*folding_chain(), policy="remove")
    w.disconnect()
    check('"remove": grandchild growing back into the base is removed, robot built',
          status == "built" and ids == [0, 1], f"{status} bodies={ids}")
    status, ids, w = build(*folding_chain(), policy="push_siblings")
    w.disconnect()
    check('"push_siblings" (old behaviour) rejects the whole robot', status == "rejected", status)


def test_clear_limbs_untouched():
    bodies = [BodyPart(id=0, x=0, y=0, z=1.0, size=1.0),
              BodyPart(id=1, x=2.1, y=0, z=1.0, size=1.0),
              BodyPart(id=2, x=-2.1, y=0, z=1.0, size=1.0)]
    joints = [JointPart(id=0, base_body=0, other_body=1, px=1, py=0, pz=1, ax=0, ay=0, az=1,
                        lower_limit=-0.3, upper_limit=0.3, motor=True),
              JointPart(id=1, base_body=0, other_body=2, px=-1, py=0, pz=1, ax=0, ay=0, az=1,
                        lower_limit=-0.3, upper_limit=0.3, motor=True)]
    status, ids, w = build(bodies, joints, policy="remove")
    w.disconnect()
    check('"remove": non-overlapping limbs are all kept', status == "built" and ids == [0, 1, 2], f"{status} bodies={ids}")


if __name__ == "__main__":
    test_per_neuron_tau_sets_decay_rate()
    test_per_neuron_bias_enters_activation()
    test_defaults_and_tau_floor()
    test_noise_sd_independent_of_tau()
    test_main_uses_global_defaults()
    test_twin_limb_removed_not_pushed()
    test_folding_grandchild_removed_instead_of_rejecting()
    test_clear_limbs_untouched()
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {failures}")
        sys.exit(1)
    print("All checks passed.")
