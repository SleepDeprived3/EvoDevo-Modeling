"""test_joint_mounts.py --- tests that run the following genome-side checks:
- joint mount spacing
- legacy: whether the 40-codon pattern is being met (or whether new codons exist)
- number of randomly producable joints (following development)
- whether genomes are buildable

(To run this directly, use `python3 test_joint_mounts.py` (Exits nonzero on failure))
"""
import math
import sys

from numpy.random import RandomState

import blueprint
import AAdevelop
import initiate
import my_table
import AAsubpart
from part import RegulatorPool
from AAsubpart import BodyPart, NeuronPart

failures = []

def check(label, condition, detail=""):
    '''checks whether a condition passes or fails'''
    print(f"[{'PASS' if condition else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        failures.append(label)


def test_spacing_constants():
    '''checks whether joint spacing constraints are maintained in a given step'''
    check("joint mount spacing disabled; sensor spacing 5 deg",
          AAsubpart.MIN_JOINT_MOUNT_ANGULAR_SEPARATION == 0.0 and math.isclose(AAsubpart.MIN_MOUNT_ANGULAR_SEPARATION, math.pi / 36))


def test_codon_experiment_reverted():
    '''NO LONGER NEEDED - checks whether the experiment only uses 40 codons (this mattered previously when carrying out codon changes)'''
    check("codon table has no extra assignments", 
          not hasattr(my_table, 'EXTRA_ASSIGNMENTS') and not hasattr(my_table, 'codon_products'))
    check("regulator pool has 40 slots", 
          len(RegulatorPool(0.1, 0.1).pool) == 40)
    check("neuron characteristics are (input_num, output_num)",
          NeuronPart('000').characteristics._fields == ('input_num', 'output_num'))


def test_duplicate_mounts_kept():
    """Bodies keep near-identical joint mounts now (they were discarded)."""
    prng = RandomState(7)
    multi = total = 0
    # for 40 genomes...
    for k in range(40):
        g = initiate.generate_genome(18000, prng)
        proto, _ = initiate.setup_agent(g, 0.0, RandomState(k))
        parts = AAdevelop.update_cycles(proto)
        # track the parts that would be developed in those genomes...
        for p in parts:
            # and check how many joints are kept for that robot
            if p.__class__ == BodyPart and p.characteristics.joint_mount_num > 0:
                total += 1
                multi += p.characteristics.joint_mount_num > 1
    check("a substantial share of bodies keep more than one joint mount", 
          total and multi / total > 0.2,
          f"{multi}/{total} bodies")


def test_blueprints_unchanged():
    '''checks whether at least one randomly generated genome is physically buildable'''
    prng = RandomState(3)
    # for 30 genomes...
    for k in range(30):
        g = initiate.generate_genome(18000, prng)
        proto, _ = initiate.setup_agent(g, 0.0, RandomState(k))
        parts = AAdevelop.update_cycles(proto)
        # track the part frame for each genome
        frame = AAdevelop.select_frame_parts(parts)
        if any(i == [] for i in frame):
            continue
        # select the CTRNN neurons for each network
        ann = AAdevelop.select_ann_parts(parts, frame)
        if any(i == [] for i in ann):
            continue
        # returns whether at least one genome was producable
        bp = blueprint.all_parts_to_send(parts, frame, ann)
        check("all_parts_to_send returns the original 7 blueprints", 
              len(bp) == 7, f"len={len(bp)}")
        return
    # returns whether a genome was producable
    check("found a buildable genome", 
          False)


# runs through (and prints) all checks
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
