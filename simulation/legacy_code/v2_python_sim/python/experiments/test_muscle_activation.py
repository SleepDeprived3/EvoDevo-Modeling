"""test_muscle_activation.py -- checks for the 2026-10-18 muscle activation
dynamics in physics_engine_MULTI.py (see claude/muscle-activation.md).
Run directly: `python3 test_muscle_activation.py`."""
import math, sys
import pybullet as p
import simulation.python_sim.python.experiments.physics_engine_MULTI as PE
from simulation.python_sim.python.experiments.physics_engine_MULTI import PyBulletWorld, activation_step, muscle_time_constants
from simulation.python_sim.python.experiments.regression_tests_actuation import build_two_body_robot

failures = []
def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok: failures.append(label)

def test_activation_math():
    a = activation_step(0.0, 1.0, 0.03, 0.03, 0.06)
    check("rise over one tau_act reaches 1 - 1/e", abs(a - (1 - math.exp(-1))) < 1e-12, f"{a:.4f}")
    d = activation_step(1.0, 0.0, 0.06, 0.03, 0.06)
    check("decay over one tau_deact falls to 1/e", abs(d - math.exp(-1)) < 1e-12, f"{d:.4f}")
    two = activation_step(activation_step(0.2, 1.0, 0.01, 0.03, 0.06), 1.0, 0.01, 0.03, 0.06)
    one = activation_step(0.2, 1.0, 0.02, 0.03, 0.06)
    check("exact integration: two half steps == one full step", abs(two - one) < 1e-12)

def test_time_constants_scale_with_sqrt_size():
    for size, ta, td in [(1.0, 0.030, 0.060), (0.5, 0.030 * 0.5 ** 0.5, 0.060 * 0.5 ** 0.5), (4.0, 0.060, 0.120)]:
        a, d = muscle_time_constants(size)
        check(f"size {size}: tau_act {ta*1000:.1f} ms, tau_deact {td*1000:.1f} ms", abs(a - ta) < 1e-12 and abs(d - td) < 1e-12)
    w = PyBulletWorld(gravity=0.0, headless=True)
    _, j = build_two_body_robot(w, 2.4, 0.6)
    mp_ = w.muscle_params[w.joint_indices_map[j.id]]
    check("joint's muscle uses the smaller segment's size", abs(mp_["tau_act"] - muscle_time_constants(0.6)[0]) < 1e-12)
    w.disconnect()

def test_reversal_takes_time():
    """Push + into the end of the range until the + muscle is fully active
    (and the - muscle relaxed), then reverse the target: the force
    available in the new direction starts near 0 and recovers over
    ~tau_deact + tau_act, instead of being available immediately."""
    w = PyBulletWorld(gravity=0.0, headless=True)
    rid, j = build_two_body_robot(w, 1.0, 1.0, lower=-0.3, upper=0.3)
    idx = w.joint_indices_map[j.id]; cap = w.torque_cap_for_joint(j)
    ta, td = w.muscle_params[idx]["tau_act"], w.muscle_params[idx]["tau_deact"]
    for _ in range(60):
        w.actuate_joint(idx, 1.0, w.dt, torque_cap=cap); p.stepSimulation(physicsClientId=w.client)
    pre = list(w.muscle_activation[idx]); fr = []
    for _ in range(20):
        p.resetJointState(rid, idx, 0.0, 0.0, physicsClientId=w.client)   # isolate activation from Hill
        w.actuate_joint(idx, -1.0, w.dt, torque_cap=cap); fr.append(w.last_hill_fraction[idx])
    w.disconnect()
    t90 = next((k for k, f in enumerate(fr) if f > 0.9), None)
    print(f"    activations before reversal (+, -): {[round(a, 3) for a in pre]}")
    print(f"    force fraction after reversal, per step: {[round(f, 2) for f in fr[:10]]}")
    check("force in the new direction starts below 30% of cap", fr[0] < 0.3, f"{fr[0]:.3f}")
    check("and recovers to >90% within ~3*(tau_act+tau_deact)", t90 is not None and t90 * w.dt <= 3 * (ta + td), f"{t90} steps")

def test_holds_and_tracks_slow_targets():
    w = PyBulletWorld(gravity=-10.0, headless=True)
    rid, j = build_two_body_robot(w, 1.0, 1.0, axis=(0, 1, 0), lower=-0.9, upper=0.9)
    idx = w.joint_indices_map[j.id]; cap = w.torque_cap_for_joint(j)
    for k in range(600):
        w.actuate_joint(idx, 0.5 if k >= 60 else 0.0, w.dt, torque_cap=cap); p.stepSimulation(physicsClientId=w.client)
    st = p.getJointState(rid, idx, physicsClientId=w.client); w.disconnect()
    check("lifts a limb 0.5 rad against gravity and holds it", abs(st[0] - 0.5) < 0.02 and abs(st[1]) < 0.02, f"pos={st[0]:.4f} vel={st[1]:.4f}")

def _mean_force_fraction(freq, enabled):
    PE.MUSCLE_ACTIVATION_ENABLED = enabled
    w = PyBulletWorld(gravity=0.0, headless=True)
    rid, j = build_two_body_robot(w, 1.0, 1.0, lower=-0.6, upper=0.6)
    idx = w.joint_indices_map[j.id]; cap = w.torque_cap_for_joint(j); fr = []; qs = []
    for k in range(600):
        tgt = 0.6 if math.sin(2 * math.pi * freq * k * w.dt) >= 0 else -0.6    # bang-bang command
        w.actuate_joint(idx, tgt, w.dt, torque_cap=cap); p.stepSimulation(physicsClientId=w.client)
        if k > 200:
            fr.append(w.last_hill_fraction[idx]); qs.append(p.getJointState(rid, idx, physicsClientId=w.client)[0])
    w.disconnect(); PE.MUSCLE_ACTIVATION_ENABLED = True
    return sum(fr) / len(fr), max(qs) - min(qs)

def test_fast_reversals_cost_force():
    rows = {}
    for f in (0.5, 2.0, 8.0):
        rows[f] = (_mean_force_fraction(f, False), _mean_force_fraction(f, True))
        (f0, a0), (f1, a1) = rows[f]
        print(f"    {f} Hz square command: mean force fraction off {f0:.2f} / on {f1:.2f}; swing p-p off {a0:.3f} / on {a1:.3f}")
    loss = {f: 1 - rows[f][1][0] / max(1e-9, rows[f][0][0]) for f in rows}
    check("activation costs more force at 8 Hz than at 0.5 Hz", loss[8.0] > loss[0.5] + 0.1, str({k: round(v, 2) for k, v in loss.items()}))
    # (Swing width is printed but not asserted: lagged braking lets a fast
    # bang-bang swing overshoot further even though its force is much lower.)

def test_disable_restores_old_path():
    PE.MUSCLE_ACTIVATION_ENABLED = False
    w = PyBulletWorld(gravity=0.0, headless=True)
    rid, j = build_two_body_robot(w, 1.0, 1.0, lower=-3, upper=3)
    idx = w.joint_indices_map[j.id]
    w.actuate_joint(idx, 0.4, w.dt, torque_cap=100.0)
    check("disabled: first-step force is the full (Hill-only) cap", abs(w.last_hill_fraction[idx] - 1.0) < 1e-12)
    w.disconnect(); PE.MUSCLE_ACTIVATION_ENABLED = True

if __name__ == "__main__":
    test_activation_math(); test_time_constants_scale_with_sqrt_size(); test_reversal_takes_time()
    test_holds_and_tracks_slow_targets(); test_fast_reversals_cost_force(); test_disable_restores_old_path()
    print(); print(f"{len(failures)} check(s) FAILED: {failures}" if failures else "All checks passed.")
    sys.exit(1 if failures else 0)
