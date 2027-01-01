"""develop --- a module that runs the proto-parts through development.

Author: Joshua Hawthorne-Madell
"""
import itertools
import math
# NEW (2026-11-08 integration, network_fix_exp): os, for the TROPHIC_WIRING switch
import os
from more_itertools import peekable
from collections import namedtuple

from part import (Part, RegulatorPool)
from AAsubpart import (BodyPart, JointPart, NeuronPart, SensorPart, WirePart)

# NEW (2026-11-08 integration, network_fix_exp): trophic (target-dependent) wiring
# EXPERIMENT (network_fix_exp, 2026-11-02; see claude/network-fix-experiment.md).
# Off by default: TROPHIC_WIRING=1 turns on two target-dependent rules modelled
# on developmental neurotrophic support (motor neurons that fail to obtain
# trophic support from a target die; ~50-60% of spinal motor neurons are lost
# this way -- Gould & Oppenheim 2010):
#   1. A joint that cannot move (no motor, or upper limit == lower limit)
#      offers no input slots, so no wire is dealt to it.
#   2. After wiring, a neuron with no target (no wire to a joint and none to a
#      different neuron) is removed, and all wires are dealt again among the
#      survivors. Repeats until every remaining neuron has a target.
# A robot left with no neurons is then invalid, exactly as one that developed
# none already is (runit.run_one aborts on an empty ANN part list).
TROPHIC_WIRING = os.environ.get("TROPHIC_WIRING", "0") == "1"

# NEW (2026-12-13, reciprocal wiring): the switch lives in the sim config
# (simulation/python_sim_revised/engine/sim_config.py, WiringConfig,
# RECIPROCAL_WIRING); it is read each time wires are dealt.
import sys
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
# the engine package lives in simulation/python_sim_revised
sys.path.insert(0, os.path.join(_REPO_ROOT, "simulation", "python_sim_revised"))
from engine.AA_sim_config import WiringConfig

# NEW (2026-12-13, wire overproduction experiment): overproduce wires, then let
# targets compete for them. With WIRE_OVERPRODUCTION = k > 1 (and TROPHIC_WIRING
# on), every wire gene is dealt k times and every part's input/output slot count
# is multiplied by k during dealing. Each target (joint or neuron) then keeps only
# its real input_num incoming wires, the ones with the largest |weight|
# (synaptic competition for the target's limited trophic support), and neurons
# left without a target die (no re-deal). Copies of a wire gene keep its weight
# and joint bit; copies that land on the same source/target pair add up, as
# duplicate wires already do. k = 1 (default) is the unchanged rule.
WIRE_OVERPRODUCTION = max(1, int(os.environ.get("WIRE_OVERPRODUCTION", "1")))


def joint_can_move(joint_part):
    """True if the developed joint has a motor and a non-zero range."""
    ch = joint_part.characteristics
    return bool(ch.motor) and float(ch.upper_limit) != float(ch.lower_limit)


Body = namedtuple('Body', ['body_index', 'mounts_used', 'mounts_total'])
Joint = namedtuple('Joint', ['joint', 'base_body', 'base_mount',
                             'other_body'])
Sensor = namedtuple('Sensor', ['sensor', 'body_index', 'mount_used'])
Neuron = namedtuple('Neuron', ['neuron', 'body_index', 'mount_used'])
Wire = namedtuple('Wire', ['wire', 'from_type', 'from_index',
                           'to_type', 'to_index'])
Mount = namedtuple('Mount', ['part_index', 'mounts_used', 'mounts_total'])
# NEW (2026-12-14, PART_WIRES): a wire brought by a sensor ('S') or neuron ('N') rather than a wire gene; stored in
# Wire.wire in place of the wire gene's index. index = position in the selected sensor/neuron list when dealt.
PartWire = namedtuple('PartWire', ['kind', 'index', 'weight'])


def wire_weight(wire_list, wire):
    """NEW (2026-12-14): the weight of a dealt wire, whether it came from a wire gene or a part (PART_WIRES)."""
    if isinstance(wire.wire, PartWire):
        return wire.wire.weight
    return wire_list[wire.wire].characteristics.weight


def _balance(reg6):
    """(x, y, z) balance of a [x+, y+, z+, x-, y-, z-] regulator list."""
    return (reg6[0] - reg6[3], reg6[1] - reg6[4], reg6[2] - reg6[5])


def _affinity(a, b):
    """Cosine similarity of two balance vectors (0 if either is zero)."""
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def _part_weight(part):
    """A part's own wire weight, from its WR_W regulators (same rule as WirePart)."""
    return math.atan(((part.reg_weight[0] - part.reg_weight[1]) / 2.) / (math.pi / 2))


def _part_to_joint(part):
    """A part's own joint/neuron preference, from its WR_D regulators (same rule as WirePart)."""
    return (part.reg_direct[0] - part.reg_direct[1]) >= 0


class AffinityGenerator(object):
    """NEW (2026-12-14, WIRING_MODE=affinity): stands in for a round-robin slot generator. peek() is the free slot whose
    part's ligand best matches the current wire's receptor; next() returns that same slot."""
    def __init__(self, mounts, ligands, state, receptor_key):
        self.mounts, self.ligands, self.state, self.key = mounts, ligands, state, receptor_key
        self._choice = None

    def peek(self):
        if self._choice is None:
            receptor = self.state[self.key]
            best, best_score = None, None
            for i, m in enumerate(self.mounts):
                if m.mounts_used >= m.mounts_total:
                    continue
                score = _affinity(receptor, self.ligands[i])
                if best is None or score > best_score:
                    best, best_score = i, score
            if best is None:
                raise StopIteration
            self._choice = best
        return self._choice

    def __next__(self):
        choice = self.peek()
        self._choice = None
        return choice

    def __iter__(self):
        return self


def built_frame(developed_parts, frame_parts):
    """NEW (2026-12-14, BUILT_ONLY_WIRING): run the physics builder's limb-overlap check on this robot's frame and return
    (frame body indices that will be built, frame joint positions that will be built). Works on a copy, because
    blueprint.frame_to_send rotates body parts in place."""
    import copy, tempfile, shutil
    import blueprint, export
    for extra in (os.path.join(_REPO_ROOT, 'simulation', 'python_sim_revised'),):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    from engine.placement_check import load_frame, prune_frame
    dev = copy.deepcopy(developed_parts)
    bodies, joints, _ = blueprint.frame_to_send(dev, frame_parts)
    tmp = tempfile.mkdtemp()
    try:
        export.export_bodys(bodies, tmp + '/', 0)
        export.export_joints(joints, tmp + '/', 0)
        body_bp, joint_bp = load_frame(tmp + '/')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    kept_bodies, kept_joints = prune_frame(body_bp, joint_bp)
    return set(kept_bodies), set(kept_joints)


def update_cycles(parts_developing):
    """
    Returns a list of fully developed parts when given a list of proto-parts.

    Updates all proto-parts, in series (step-by-step). When proto-part is fully
    developed, this function removes it from the cycle.  Some proto-parts may
    not produce any regulatory elements; when they are all that is left then
    discard them and end the function.

    Args:
        parts_developing: A list of undeveloped subpart objects, normally taken
                          from the output of initiate.setup_agent(genome).
                          Here, undeveloped means that the sum of regulatory-
                          elements of a subpart is 0.

    Returns:
        developed_parts: A list of subpart objects that are fully developed.
                         Here, fully developed means that the sum of
                         regulatory-elements of a part is one update cycle away
                         from the part's capacity.
    """
    diffusion_pull = .1
    diffusion_push = .05
    reg_pool = RegulatorPool(diffusion_pull, diffusion_push)
    developed_parts = list()
    while(parts_developing):
        count = 0
        for i in parts_developing:
            # Check for non-producing proto-parts, and if they are all
            # that is left, end development.
            if i.regulators_per_update == 0:
                count += 1
                i._diffusion(reg_pool)
                if count == len(parts_developing):
                    parts_developing.remove(i)
                    count -= 1
            # Check if proto-part is done with development, and take out
            # of the update_cycles if it is.
            elif (i.capacity <= (i.regulatory_elements +
                                 i.regulators_per_update)):
                i.set_characteristics()
                developed_parts.append(i)
                parts_developing.remove(i)
            # Otherwise, keep updating
            else:
                i.update()
                i._diffusion(reg_pool)
    return developed_parts


def iterate_mounts_used(ntuple):
    """Returns given namedtuple with its mounts_used value increased by 1.

    """
    return ntuple._replace(mounts_used=ntuple.mounts_used+1)


def select_frame_parts(developed_parts):
    """Returns the bodyparts and the jointparts that will be used for the frame

    The returned information also indicates which bodyparts are
    attached to each-other, using which jointparts.
    """
    bodypart_list = [i for i in developed_parts
                     if (i.__class__ == BodyPart and
                         i.characteristics.joint_mount_num > 0)]
    unused_bodys = [c for c in enumerate(bodypart_list)]
    used_bodys = list()
    joint_list = [i for i in developed_parts
                  if i.__class__ == JointPart]
    unused_joints = [c for c in enumerate(joint_list)]
    used_joints = list()

    # Get first base_part
    if unused_bodys:
        base_part = Body(body_index=unused_bodys[0][0],
                         mounts_used=0,
                         mounts_total=unused_bodys[0][1].characteristics.joint_mount_num)
        used_bodys.append(base_part)
        unused_bodys.pop(0)
        base_pointer = used_bodys[-1].body_index
    else:
        return [used_bodys, used_joints]

    while True:
        # Get next mounted part
        if unused_bodys:
            mounted_part = Body(body_index=unused_bodys[0][0],
                                mounts_used=0,
                                mounts_total=unused_bodys[0][1].characteristics.joint_mount_num)
            used_bodys.append(mounted_part)
            unused_bodys.pop(0)
            mounted_pointer = used_bodys[-1].body_index
        else:
            return [used_bodys, used_joints]
        # Get next joint part
        if unused_joints:
            bi = [i for i in range(len(used_bodys))
                  if used_bodys[i].body_index == base_pointer][0]
            joint_part = Joint(joint=unused_joints[0][0],
                               base_body=base_pointer,
                               base_mount=used_bodys[bi].mounts_used,
                               other_body=mounted_pointer)
            used_joints.append(joint_part)
            unused_joints.pop(0)
            used_bodys[bi] = iterate_mounts_used(used_bodys[bi])
            used_bodys[-1] = iterate_mounts_used(used_bodys[-1])
            base_pointer = mounted_pointer
        else:
            return [used_bodys[:-1], used_joints]
        # Get next base part
        if used_bodys[-1].mounts_used < used_bodys[-1].mounts_total:
            pass
        else:
            for ind, part in enumerate(used_bodys):
                if part.mounts_used < part.mounts_total:
                    base_pointer = used_bodys[ind].body_index
                    break
            else:
                return [used_bodys, used_joints]


def mounts_left(mount_list):
    """Returns true if there are unused mounts left in the given list
    
    """
    return any([part.mounts_used < part.mounts_total
                for part in mount_list])


def select_neuron_parts(developed_parts, frame_parts, built=None):
    """Returns the neurons to be used in the robots ANN.

       Even neurons with no input or output slots get put in
       the pool of neuron parts to be used.
    """
    neuron_list = [i for i in developed_parts
                   if i.__class__ == NeuronPart]
    unused_neurons = list(range(len(neuron_list)))
    used_neurons = list()
    body_list = [i for i in developed_parts
                 if (i.__class__ == BodyPart and
                     i.characteristics.joint_mount_num > 0)]
    neuron_mounts = [Mount(part_index=part.body_index,
                           mounts_used=0,
                           # NEW (2026-12-14, BUILT_ONLY_WIRING): a body that will be pruned mounts nothing
                           mounts_total=(body_list[part.body_index].characteristics.neuron_mount_num
                                         if built is None or part.body_index in built[0] else 0))
                     for part in frame_parts[0]]

    for i in itertools.cycle(list(range(len(neuron_mounts)))):
        if unused_neurons and mounts_left(neuron_mounts):
            if mounts_left([neuron_mounts[i]]):
                neuron_part = Neuron(neuron=unused_neurons[0],
                                     body_index=neuron_mounts[i].part_index,
                                     mount_used=neuron_mounts[i].mounts_used)
                used_neurons.append(neuron_part)
                unused_neurons.pop(0)
                neuron_mounts[i] = iterate_mounts_used(neuron_mounts[i])
        else:
            return used_neurons


def select_sensor_parts(developed_parts, frame_parts, built=None):
    """Returns the sensors to be used in the robots ANN.

    Even sensors with no output slots get put in the
    pool of sensor parts to be used
    """
    sensor_list = [i for i in developed_parts
                   if i.__class__ == SensorPart]
    unused_sensors = list(range(len(sensor_list)))
    used_sensors = list()
    body_list = [i for i in developed_parts
                 if (i.__class__ == BodyPart and
                     i.characteristics.joint_mount_num > 0)]
    sensor_mounts = [Mount(part_index=part.body_index,
                           mounts_used=0,
                           # NEW (2026-12-14, BUILT_ONLY_WIRING): a body that will be pruned mounts nothing
                           mounts_total=(body_list[part.body_index].characteristics.sensor_mount_num
                                         if built is None or part.body_index in built[0] else 0))
                     for part in frame_parts[0]]

    for i in itertools.cycle(list(range(len(sensor_mounts)))):
        if unused_sensors and mounts_left(sensor_mounts):
            if mounts_left([sensor_mounts[i]]):
                sensor_part = Sensor(sensor=unused_sensors[0],
                                     body_index=sensor_mounts[i].part_index,
                                     mount_used=sensor_mounts[i].mounts_used)
                used_sensors.append(sensor_part)
                unused_sensors.pop(0)
                sensor_mounts[i] = iterate_mounts_used(sensor_mounts[i])
        else:
            return used_sensors


def make_wire_part(part, case, generators):
    """Returns a Wire namedtuple; a wire part to be used.

    Helper function for select_wire_parts().
    """
    if case == 'S->J':
        return Wire(wire=part[0],
                    from_type=SensorPart,
                    from_index=next(generators[3]),
                    to_type=JointPart,
                    to_index=next(generators[0]))
    elif case == 'S->N':
        return Wire(wire=part[0],
                    from_type=SensorPart,
                    from_index=next(generators[3]),
                    to_type=NeuronPart,
                    to_index=next(generators[1]))
    elif case == 'N->J':
        return Wire(wire=part[0],
                    from_type=NeuronPart,
                    from_index=next(generators[2]),
                    to_type=JointPart,
                    to_index=next(generators[0]))
    elif case == 'N->N':
        return Wire(wire=part[0],
                    from_type=NeuronPart,
                    from_index=next(generators[2]),
                    to_type=NeuronPart,
                    to_index=next(generators[1]))
    else:
        raise ValueError


def jump_generator(generator, mount_list):
    """Skips generator ahead to an index where there are mounts
    available, and returns that index.

    Helper function for select_wire_parts().
    """
    while (mount_list[generator.peek()].mounts_used >=
           mount_list[generator.peek()].mounts_total):
        next(generator)
    return generator.peek()


def select_wire_parts(developed_parts, frame_parts,
                      neuron_parts, sensor_parts, movable_joints_only=False,  # NEW (2026-11-08 integration, network_fix_exp): movable_joints_only
                      overproduction=1,  # NEW (2026-12-13): wire overproduction factor
                      built=None):  # NEW (2026-12-14, BUILT_ONLY_WIRING): (built bodies, built joint positions)
    """Returns the set of wires to be used in bulding the robot.

    movable_joints_only (TROPHIC_WIRING experiment): joints that cannot move
    offer no input slots."""
    wire_list = [i for i in developed_parts
                 if i.__class__ == WirePart]
    unused_wires = [c for c in enumerate(wire_list)]
    # NEW (2026-12-13): overproduction deals every wire gene `overproduction`
    # times in a row (the gene "branches"); a copy keeps its gene's index, so
    # blueprint looks up the same weight.
    k_op = max(1, int(overproduction))
    if k_op > 1:
        unused_wires = [(i, w) for i, w in enumerate(wire_list) for _ in range(k_op)]
    used_wires = list()
    joint_list = [i for i in developed_parts
                  if i.__class__ == JointPart]
    neuron_list = [i for i in developed_parts
                   if i.__class__ == NeuronPart]
    sensor_list = [i for i in developed_parts
                   if i.__class__ == SensorPart]

    # Create mount information holders
    joint_ins = [Mount(part_index=part.joint,
                       mounts_used=0,
                       # NEW (2026-11-08 integration, network_fix_exp): immovable joints offer no input slots
                       mounts_total=(joint_list[part.joint].characteristics.input_num * k_op
                                     if ((not movable_joints_only or joint_can_move(joint_list[part.joint]))
                                         and (built is None or pos in built[1]))  # NEW (2026-12-14): pruned joints take no wires
                                     else 0))
                 for pos, part in enumerate(frame_parts[1])]
    try:
        neuron_ins = [Mount(part_index=part.neuron,
                            mounts_used=0,
                            mounts_total=neuron_list[part.neuron].characteristics.input_num * k_op)
                      for part in neuron_parts]
    except TypeError:
        return used_wires
    neuron_outs = [Mount(part_index=part.neuron,
                         mounts_used=0,
                         mounts_total=neuron_list[part.neuron].characteristics.output_num * k_op)
                   for part in neuron_parts]
    try:
        sensor_outs = [Mount(part_index=part.sensor,
                             mounts_used=0,
                             mounts_total=sensor_list[part.sensor].characteristics.output_num * k_op)
                       for part in sensor_parts]
    except TypeError:
        return used_wires

    # Create generators to help iterate through the mount information holders
    joint_in_generator = peekable(itertools.cycle(list(range(len(joint_ins)))))
    neuron_in_generator = peekable(itertools.cycle(list(range(len(neuron_ins)))))
    neuron_out_generator = peekable(itertools.cycle(list(range(len(neuron_outs)))))
    sensor_out_generator = peekable(itertools.cycle(list(range(len(sensor_outs)))))
    generator_list = [joint_in_generator, neuron_in_generator,
                      neuron_out_generator, sensor_out_generator]
    from_sensor = True

    # NEW (2026-12-13, RECIPROCAL_WIRING): when a wire forms from neuron A to
    # neuron B (A != B), B owes A a return. B's next wire that the rules above
    # send to a neuron goes back to A instead, if A still has a free input slot
    # (B's input-slot rotation is left where it was). A return wire keeps the
    # weight of the wire gene being dealt and creates no new debt. Debts whose
    # neuron has no free input left can never be paid and are dropped. Every
    # wire is still placed, so the number of wires does not change.
    wiring = WiringConfig.from_env()
    reciprocal = wiring.reciprocal
    owed = {}

    # NEW (2026-12-14, WIRING_MODE=affinity): replace the four rotations with chemoaffinity choosers. Sources (sensors,
    # neurons) carry ligands in their BR_S location balance, targets (joints, neurons) in their BR_J location balance;
    # the wire being dealt supplies the matching receptors (see `state`).
    if wiring.mode not in ('rotation', 'affinity'):
        raise ValueError(f"unknown WIRING_MODE {wiring.mode!r}")
    state = {'src': (0, 0, 0), 'dst': (0, 0, 0)}
    if wiring.mode == 'affinity':
        joint_in_generator = AffinityGenerator(
            joint_ins, [_balance(joint_list[part.joint].reg_j_loc) for part in frame_parts[1]], state, 'dst')
        neuron_in_generator = AffinityGenerator(
            neuron_ins, [_balance(neuron_list[part.neuron].reg_j_loc) for part in neuron_parts], state, 'dst')
        neuron_out_generator = AffinityGenerator(
            neuron_outs, [_balance(neuron_list[part.neuron].reg_s_loc) for part in neuron_parts], state, 'src')
        sensor_out_generator = AffinityGenerator(
            sensor_outs, [_balance(sensor_list[part.sensor].reg_s_loc) for part in sensor_parts], state, 'src')
        generator_list = [joint_in_generator, neuron_in_generator,
                          neuron_out_generator, sensor_out_generator]

    def place(wire_part):
        if not (reciprocal and wire_part.from_type is NeuronPart
                and wire_part.to_type is NeuronPart):
            return wire_part
        src, dst = wire_part.from_index, wire_part.to_index
        debts = owed.get(src, [])
        while debts:
            back = debts.pop(0)
            if back == dst:
                return wire_part  # the rotation already sent it back
            if neuron_ins[back].mounts_used < neuron_ins[back].mounts_total:
                neuron_ins[dst] = neuron_ins[dst]._replace(
                    mounts_used=neuron_ins[dst].mounts_used - 1)
                neuron_ins[back] = iterate_mounts_used(neuron_ins[back])
                return wire_part._replace(to_index=back)
        if dst != src:
            owed.setdefault(dst, []).append(src)
        return wire_part

    # Create wires
    for part in unused_wires:
        state['src'] = _balance(part[1].reg_s_loc)  # NEW (2026-12-14): this wire's receptors (used in affinity mode)
        state['dst'] = _balance(part[1].reg_j_loc)
        if ((mounts_left(joint_ins) or mounts_left(neuron_ins)) and
           (mounts_left(neuron_outs) or mounts_left(sensor_outs))):
            if part[1].characteristics.to_joint:
                if from_sensor:
                    if mounts_left(sensor_outs):
                        ind = jump_generator(sensor_out_generator, sensor_outs)
                        sensor_outs[ind] = iterate_mounts_used(sensor_outs[ind])
                        if mounts_left(joint_ins):
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'S->J', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'S->N', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                    else:
                        ind = jump_generator(neuron_out_generator, neuron_outs)
                        neuron_outs[ind] = iterate_mounts_used(neuron_outs[ind])
                        if mounts_left(joint_ins):
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'N->J', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'N->N', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                else:
                    if mounts_left(neuron_outs):
                        ind = jump_generator(neuron_out_generator, neuron_outs)
                        neuron_outs[ind] = iterate_mounts_used(neuron_outs[ind])
                        if mounts_left(joint_ins):
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'N->J', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'N->N', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
                    else:
                        ind = jump_generator(sensor_out_generator, sensor_outs)
                        sensor_outs[ind] = iterate_mounts_used(sensor_outs[ind])
                        if mounts_left(joint_ins):
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'S->J', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'S->N', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
            else:
                if from_sensor:
                    if mounts_left(sensor_outs):
                        ind = jump_generator(sensor_out_generator, sensor_outs)
                        sensor_outs[ind] = iterate_mounts_used(sensor_outs[ind])
                        if mounts_left(neuron_ins):
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'S->N', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'S->J', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                    else:
                        ind = jump_generator(neuron_out_generator, neuron_outs)
                        neuron_outs[ind] = iterate_mounts_used(neuron_outs[ind])
                        if mounts_left(neuron_ins):
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'N->N', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'N->J', generator_list)
                            from_sensor = False
                            used_wires.append(place(wire_part))
                else:
                    if mounts_left(neuron_outs):
                        ind = jump_generator(neuron_out_generator, neuron_outs)
                        neuron_outs[ind] = iterate_mounts_used(neuron_outs[ind])
                        if mounts_left(neuron_ins):
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'N->N', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'N->J', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
                    else:
                        ind = jump_generator(sensor_out_generator, sensor_outs)
                        sensor_outs[ind] = iterate_mounts_used(sensor_outs[ind])
                        if mounts_left(neuron_ins):
                            ind = jump_generator(neuron_in_generator, neuron_ins)
                            neuron_ins[ind] = iterate_mounts_used(neuron_ins[ind])
                            wire_part = make_wire_part(part, 'S->N', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
                        else:
                            ind = jump_generator(joint_in_generator, joint_ins)
                            joint_ins[ind] = iterate_mounts_used(joint_ins[ind])
                            wire_part = make_wire_part(part, 'S->J', generator_list)
                            from_sensor = True
                            used_wires.append(place(wire_part))
        else:
            break
    if wiring.part_wires:
        _deal_part_wires(used_wires, developed_parts, neuron_parts, sensor_parts, neuron_list, sensor_list,
                         joint_ins, neuron_ins, neuron_outs, sensor_outs, generator_list, state, wiring.mode,
                         wiring.part_wire_direction)
    return used_wires


def _take(kind_mounts, generator, receptor, state, key, mode, exclude=None):
    """NEW (2026-12-14, PART_WIRES): pick a free slot in kind_mounts (not `exclude`) by the wiring mode, use it, and
    return its index (None if there is none). Rotation mode takes the next free slot in the shared rotation;
    affinity mode the best-matching free slot."""
    free = [i for i, m in enumerate(kind_mounts) if m.mounts_used < m.mounts_total and i != exclude]
    if not free:
        return None
    if mode == 'affinity':
        ligands = generator.ligands
        choice = max(free, key=lambda i: (_affinity(receptor, ligands[i]), -i))
    else:
        for _ in range(len(kind_mounts) + 1):
            candidate = generator.peek()
            if candidate in free:
                break
            next(generator)
        choice = next(generator)
    kind_mounts[choice] = iterate_mounts_used(kind_mounts[choice])
    return choice


def _deal_part_wires(used_wires, developed_parts, neuron_parts, sensor_parts, neuron_list, sensor_list,
                     joint_ins, neuron_ins, neuron_outs, sensor_outs, generators, state, mode,
                     part_wire_direction='alternate'):
    """NEW (2026-12-14, PART_WIRES): every selected sensor and neuron brings one wire, in genome order. A sensor's wire
    is an output; neurons alternate output, input, output, ... (a neuron whose slot for that direction is full tries
    the other direction). Weight, joint/neuron preference and receptors come from the part's own gene."""
    joint_gen, n_in_gen, n_out_gen, s_out_gen = generators
    genome_pos = {id(p): k for k, p in enumerate(developed_parts)}
    order = sorted([('N', i, neuron_list[n.neuron]) for i, n in enumerate(neuron_parts)] +
                   [('S', i, sensor_list[s.sensor]) for i, s in enumerate(sensor_parts)],
                   key=lambda t: genome_pos[id(t[2])])
    neuron_turn = 0
    for kind, i, gene_part in order:
        recv_src, recv_dst = _balance(gene_part.reg_s_loc), _balance(gene_part.reg_j_loc)
        weight, to_joint = _part_weight(gene_part), _part_to_joint(gene_part)
        tag = PartWire(kind, i, weight)

        def send(src_type, src_mounts, exclude_neuron=None):
            # this part is the source: pick a target, preferring a joint if to_joint
            order_t = [('J', joint_ins, joint_gen), ('N', neuron_ins, n_in_gen)]
            if not to_joint:
                order_t.reverse()
            for t_kind, mounts, gen in order_t:
                excl = exclude_neuron if t_kind == 'N' else None
                if any(m.mounts_used < m.mounts_total for k, m in enumerate(mounts) if k != excl):
                    j = _take(mounts, gen, recv_dst, state, 'dst', mode, excl)
                    src_mounts[i] = iterate_mounts_used(src_mounts[i])
                    used_wires.append(Wire(wire=tag, from_type=src_type, from_index=i,
                                           to_type=JointPart if t_kind == 'J' else NeuronPart, to_index=j))
                    return True
            return False

        def receive():
            # this neuron is the target: pick a source, preferring a sensor if to_joint (the direct flag)
            order_s = [('S', sensor_outs, s_out_gen), ('N', neuron_outs, n_out_gen)]
            if not to_joint:
                order_s.reverse()
            for s_kind, mounts, gen in order_s:
                excl = i if s_kind == 'N' else None
                if any(m.mounts_used < m.mounts_total for k, m in enumerate(mounts) if k != excl):
                    j = _take(mounts, gen, recv_src, state, 'src', mode, excl)
                    neuron_ins[i] = iterate_mounts_used(neuron_ins[i])
                    used_wires.append(Wire(wire=tag, from_type=SensorPart if s_kind == 'S' else NeuronPart,
                                           from_index=j, to_type=NeuronPart, to_index=i))
                    return True
            return False

        if kind == 'S':
            if sensor_outs[i].mounts_used < sensor_outs[i].mounts_total:
                send(SensorPart, sensor_outs)
            continue
        if part_wire_direction == 'gene':
            # NEW (2026-12-14, PART_WIRE_DIRECTION=gene): the neuron's own gene decides -- an output wire if it has at
            # least as many output as input slots, otherwise an input wire.
            want_out = gene_part.characteristics.output_num >= gene_part.characteristics.input_num
        elif part_wire_direction == 'alternate':
            want_out = (neuron_turn % 2 == 0)
            neuron_turn += 1
        else:
            raise ValueError(f"unknown PART_WIRE_DIRECTION {part_wire_direction!r}")
        can_out = neuron_outs[i].mounts_used < neuron_outs[i].mounts_total
        can_in = neuron_ins[i].mounts_used < neuron_ins[i].mounts_total
        for direction in ((True, False) if want_out else (False, True)):
            if direction and can_out and send(NeuronPart, neuron_outs, exclude_neuron=i):
                break
            if not direction and can_in and receive():
                break


def select_ann_parts(developed_parts, frame_parts):
    """Returns a list containing the lists of neurons, sensors, and wires to
    be used in the robots ANN."""
    # NEW (2026-12-14, BUILT_ONLY_WIRING): deal only to parts the builder will keep
    built = built_frame(developed_parts, frame_parts) if WiringConfig.from_env().built_only else None
    neuron_parts = select_neuron_parts(developed_parts, frame_parts, built)
    sensor_parts = select_sensor_parts(developed_parts, frame_parts, built)
    wire_parts = select_wire_parts(developed_parts, frame_parts,
                                neuron_parts, sensor_parts, built=built)
    # NEW (2026-11-08 integration, network_fix_exp): trophic re-wiring
    if TROPHIC_WIRING:
        original = [neuron_parts, sensor_parts, wire_parts]
        # Rule 1 (no wires to joints that cannot move) acts inside
        # select_wire_parts, so re-deal once with it in force.
        all_neurons = neuron_parts
        rule1_wires = select_wire_parts(developed_parts, frame_parts,
                                        neuron_parts, sensor_parts, True,
                                        WIRE_OVERPRODUCTION, built)
        wire_parts = rule1_wires
        # Rule 2: neurons without a target die; re-deal among the survivors.
        while neuron_parts:
            keep = neurons_with_targets(wire_parts, len(neuron_parts))
            if len(keep) == len(neuron_parts):
                break
            neuron_parts = [neuron_parts[i] for i in keep]
            wire_parts = (select_wire_parts(developed_parts, frame_parts,
                                            neuron_parts, sensor_parts, True,
                                            WIRE_OVERPRODUCTION, built)
                          if neuron_parts else [])
        # The trophic rules must not change whether a robot is valid: runit
        # aborts a robot whose ANN part lists are empty (an existing rule).
        if not neuron_parts:
            # Every neuron lacked a target. Keep them, with the rule-1 wiring:
            # none of them reaches a joint (that is why they would die), so
            # they cannot affect behaviour, but the robot stays valid.
            neuron_parts, wire_parts = all_neurons, rule1_wires
        if wire_parts == [] and original[2] != []:
            # No wire can go anywhere useful: every original wire went to a
            # joint that cannot move, so the original network is inert too.
            return original
        # NEW (2026-12-13): competition for the overproduced wires
        if WIRE_OVERPRODUCTION > 1:
            neuron_parts, wire_parts = compete_for_targets(
                developed_parts, frame_parts, neuron_parts, wire_parts)
    return [neuron_parts, sensor_parts, wire_parts]


# NEW (2026-12-13, wire overproduction experiment)
def compete_for_targets(developed_parts, frame_parts, neuron_parts, wire_parts):
    """Each target keeps at most its real input_num incoming wires, the ones
    with the largest |weight| (ties: earlier wire first). Then neurons with no
    target die, without re-dealing, until none is left to remove; if every
    neuron would die they are all kept (inert), as in the trophic rule."""
    wire_list = [i for i in developed_parts if i.__class__ == WirePart]
    joint_list = [i for i in developed_parts if i.__class__ == JointPart]
    neuron_list = [i for i in developed_parts if i.__class__ == NeuronPart]
    groups = {}
    for pos, w in enumerate(wire_parts):
        groups.setdefault((w.to_type, w.to_index), []).append(pos)
    kept = set()
    for (to_type, to_index), positions in groups.items():
        if to_type is JointPart:
            cap = joint_list[frame_parts[1][to_index].joint].characteristics.input_num
        else:
            cap = neuron_list[neuron_parts[to_index].neuron].characteristics.input_num
        ranked = sorted(positions,
                        key=lambda q: -abs(wire_weight(wire_list, wire_parts[q])))
        kept.update(ranked[:cap])
    wires = [w for q, w in enumerate(wire_parts) if q in kept]
    alive = list(range(len(neuron_parts)))
    while alive:
        has = {w.from_index for w in wires
               if w.from_type is NeuronPart and (w.to_type is JointPart or
                                                 w.to_index != w.from_index)}
        dead = [n for n in alive if n not in has]
        if not dead or len(dead) == len(alive):
            break
        alive = [n for n in alive if n in has]
        wires = [w for w in wires
                 if not ((w.from_type is NeuronPart and w.from_index in dead) or
                         (w.to_type is NeuronPart and w.to_index in dead))]
    remap = {old: new for new, old in enumerate(alive)}
    wires = [w._replace(
                 from_index=remap[w.from_index] if w.from_type is NeuronPart else w.from_index,
                 to_index=remap[w.to_index] if w.to_type is NeuronPart else w.to_index)
             for w in wires]
    return [neuron_parts[n] for n in alive], wires


# NEW (2026-11-08 integration, network_fix_exp): helper for trophic wiring
def neurons_with_targets(wire_parts, num_neurons):
    """Indices (into the selected neuron list) of neurons that send at least
    one wire to a joint or to a different neuron."""
    has_target = [False] * num_neurons
    for w in wire_parts:
        if w.from_type is NeuronPart and (w.to_type is JointPart or
                                          w.to_index != w.from_index):
            has_target[w.from_index] = True
    return [i for i in range(num_neurons) if has_target[i]]
