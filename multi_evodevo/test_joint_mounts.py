"""test_joint_mounts.py -- genome-side checks for the 2026-10-10 limb change
(see the project doc claude/neuron-bias-tau-and-limbs.md).

  - joint-mount spacing check disabled (MIN_JOINT_MOUNT_ANGULAR_SEPARATION = 0);
    sensor mounts keep the 5-degree check
  - the neuron bias/time-constant codon experiment is fully reverted: codon
    table, 40-slot regulator pool, 2-field neuron characteristics, 7 blueprints

Run directly: `python3 test_joint_mounts.py`. Exits nonzero on failure.
"""
import math
import sys

from numpy.random import RandomState

import blueprint
import develop
import initiate
import my_table
import subpart
from part import RegulatorPool
from subpart import BodyPart, NeuronPart

failures = []


def check(label, condition, detail=""):
    print(f"[{'PASS' if condition else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        failures.append(label)


def test_spacing_constants():
    check("joint mount spacing disabled; sensor spacing 5 deg",
          subpart.MIN_JOINT_MOUNT_ANGULAR_SEPARATION == 0.0
          and math.isclose(subpart.MIN_MOUNT_ANGULAR_SEPARATION, math.pi / 36))


def test_codon_experiment_reverted():
    check("codon table has no extra assignments", not hasattr(my_table, 'EXTRA_ASSIGNMENTS')
          and not hasattr(my_table, 'codon_products'))
    check("regulator pool has 40 slots", len(RegulatorPool(0.1, 0.1).pool) == 40)
    check("neuron characteristics are (input_num, output_num)",
          NeuronPart('000').characteristics._fields == ('input_num', 'output_num'))


def test_duplicate_mounts_kept():
    """Bodies keep near-identical joint mounts now (they were discarded)."""
    prng = RandomState(7)
    multi = total = 0
    for k in range(40):
        g = initiate.generate_genome(18000, prng)
        proto, _ = initiate.setup_agent(g, 0.0, RandomState(k))
        parts = develop.update_cycles(proto)
        for p in parts:
            if p.__class__ == BodyPart and p.characteristics.joint_mount_num > 0:
                total += 1
                multi += p.characteristics.joint_mount_num > 1
    check("a substantial share of bodies keep more than one joint mount", total and multi / total > 0.2,
          f"{multi}/{total} bodies")


def test_blueprints_unchanged():
    prng = RandomState(3)
    for k in range(30):
        g = initiate.generate_genome(18000, prng)
        proto, _ = initiate.setup_agent(g, 0.0, RandomState(k))
        parts = develop.update_cycles(proto)
        frame = develop.select_frame_parts(parts)
        if any(i == [] for i in frame):
            continue
        ann = develop.select_ann_parts(parts, frame)
        if any(i == [] for i in ann):
            continue
        bp = blueprint.all_parts_to_send(parts, frame, ann)
        check("all_parts_to_send returns the original 7 blueprints", len(bp) == 7, f"len={len(bp)}")
        return
    check("found a buildable genome", False)


if __name__ == '__main__':
    test_spacing_constants()
    test_codon_experiment_reverted()
    test_duplicate_mounts_kept()
    test_blueprints_unchanged()
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {failures}")
        sys.exit(1)
    print("All checks passed.")
