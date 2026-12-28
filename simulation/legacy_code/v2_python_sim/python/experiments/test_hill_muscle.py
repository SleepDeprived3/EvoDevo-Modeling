"""test_hill_muscle.py -- checks for the 2026-10-13 muscle-model changes in
physics_engine_MULTI.py (see claude/hill-muscle-and-cap.md):
  1. hill_force_fraction follows Hill's force-velocity curve;
  2. actuate_joint hands POSITION_CONTROL the Hill-scaled force;
  3. torque_cap_for_joint is sized from the smaller of the two segments;
  4. a fast drive loses force (and amplitude) while a slow one does not.
Run directly: `python3 test_hill_muscle.py`."""
import math, sys
import pybullet as p
import simulation.python_sim.python.experiments.physics_engine_MULTI as PE
from simulation.python_sim.python.experiments.physics_engine_MULTI import PyBulletWorld, hill_force_fraction, _biological_torque_cap
from simulation.python_sim.python.experiments.regression_tests_actuation import build_two_body_robot

failures = []
def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok: failures.append(label)

def test_curve():
    V = PE.HILL_VMAX
    check("isometric (speed 0) gives full force", hill_force_fraction(1, 0.0) == 1.0)
    check("no push direction gives full force", hill_force_fraction(0, 3.0) == 1.0)
    f_half = hill_force_fraction(1, 0.5 * V)
    check("concentric at Vmax/2 = (1-0.5)/(1+0.5/K)", abs(f_half - 0.5 / (1 + 0.5 / PE.HILL_K)) < 1e-12, f"{f_half:.3f}")
    check("concentric force reaches 0 at Vmax", hill_force_fraction(1, V) == 0.0 and hill_force_fraction(-1, -2 * V) == 0.0)
    vals = [hill_force_fraction(1, v) for v in (0, 1, 2, 3, 4, 5)]
    check("concentric force falls monotonically with speed", all(a > b for a, b in zip(vals, vals[1:])), str([round(v, 3) for v in vals]))
    ecc = [hill_force_fraction(1, -v) for v in (0.5, 2, 6, 20)]
    check("eccentric force exceeds isometric and stays below HILL_ECC_MAX",
          all(1.0 < e < PE.HILL_ECC_MAX for e in ecc) and ecc == sorted(ecc), str([round(e, 3) for e in ecc]))
    check("curve is symmetric in sign", abs(hill_force_fraction(-1, -2.0) - hill_force_fraction(1, 2.0)) < 1e-12)

def test_cap_uses_smaller_segment():
    for parent, child in [(1.6, 2.4), (2.4, 1.6), (1.0, 1.0)]:
        w = PyBulletWorld(gravity=-10.0, headless=True)
        _, j = build_two_body_robot(w, parent, child)
        cap = w.torque_cap_for_joint(j); want = _biological_torque_cap(min(parent, child))
        check(f"cap sized from min(parent={parent}, child={child})", abs(cap - want) < 1e-9, f"{cap:.1f} vs {want:.1f}")
        w.disconnect()

def test_actuate_applies_hill_force():
    # Hill scaling in isolation: activation dynamics off (see test_muscle_activation.py)
    PE.MUSCLE_ACTIVATION_ENABLED = False
    w = PyBulletWorld(gravity=0.0, headless=True)
    rid, j = build_two_body_robot(w, 1.0, 1.0, lower=-3, upper=3)
    idx = w.joint_indices_map[j.id]
    p.resetJointState(rid, idx, 0.0, 3.0, physicsClientId=w.client)   # moving + at 3 rad/s
    w.actuate_joint(idx, 2.0, w.dt, torque_cap=100.0)                  # target ahead: concentric
    f_conc = w.last_hill_fraction[idx]
    w.actuate_joint(idx, -2.0, w.dt, torque_cap=100.0)                 # target behind: eccentric (braking)
    f_ecc = w.last_hill_fraction[idx]
    check("chasing the target at 3 rad/s is concentric and weakened", abs(f_conc - hill_force_fraction(1, 3.0)) < 1e-9, f"{f_conc:.3f}")
    check("braking at 3 rad/s is eccentric and strengthened", f_ecc > 1.0, f"{f_ecc:.3f}")
    w.disconnect()
    PE.MUSCLE_ACTIVATION_ENABLED = True

def _sine_amplitude(freq, hill):
    PE.HILL_ENABLED = hill
    w = PyBulletWorld(gravity=0.0, headless=True)
    rid, j = build_two_body_robot(w, 1.0, 1.0, lower=-0.6, upper=0.6)
    idx = w.joint_indices_map[j.id]; cap = w.torque_cap_for_joint(j); qs = []
    for k in range(600):
        w.actuate_joint(idx, 0.6 * math.sin(2 * math.pi * freq * k * w.dt), w.dt, torque_cap=cap)
        p.stepSimulation(physicsClientId=w.client)
        if k > 200: qs.append(p.getJointState(rid, idx, physicsClientId=w.client)[0])
    w.disconnect(); PE.HILL_ENABLED = True
    return max(qs) - min(qs)

def test_fast_drive_loses_amplitude_slow_does_not():
    for f in (0.5, 4.0):
        a0, a1 = _sine_amplitude(f, False), _sine_amplitude(f, True)
        print(f"    {f} Hz sine, +/-0.6 rad target: peak-to-peak without Hill {a0:.3f}, with Hill {a1:.3f}")
        if f == 0.5: check("slow (0.5 Hz) drive keeps >=90% of its amplitude", a1 >= 0.9 * a0, f"{a1:.3f}/{a0:.3f}")
        else: check("fast (4 Hz) drive loses amplitude under Hill", a1 < 0.9 * a0, f"{a1:.3f}/{a0:.3f}")

if __name__ == "__main__":
    test_curve(); test_cap_uses_smaller_segment(); test_actuate_applies_hill_force(); test_fast_drive_loses_amplitude_slow_does_not()
    print(); print(f"{len(failures)} check(s) FAILED: {failures}" if failures else "All checks passed.")
    sys.exit(1 if failures else 0)
