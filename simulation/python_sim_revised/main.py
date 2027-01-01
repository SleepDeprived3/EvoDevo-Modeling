"""main_pybullet.py
PyBullet physics simulation runner (replaces C++ Main.cpp and NoiseWorld.cpp)

Author: James Hatch
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import os
import time
import pybullet as p

# NEW (2026-12-07): the pipeline uses the split engine in simulation/python_sim_revised/engine/.
# (2026-12-25 layout: this runner sits beside engine/, and the settings are engine/sim_config.py.)
sys.path.insert(0, str(Path(__file__).resolve().parent))   # python_sim_revised/ (holds engine/); 2026-12-25 layout
from engine.world import PyBulletWorld
from engine.parts import (
    BodyPart,
    JointPart,
    SensorPart,
    InvalidBodyPlanError,
)



def load_blueprints_from_file(filename, file_type): ###
    """
    Load blueprint data for each part (senors, joints, bodies) from the data files
    and returns them as a list of the appropriate part objects.
    """
    results = []
    body_count = 0
    sensor_count = 0
    joint_count = 0
    
    if not Path(filename).exists():
        print(f"Warning: Blueprint file {filename} not found")
        return results
    
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            if file_type == "body":
                parts = line.split(',')
                body = BodyPart(
                    id = int(parts[0]),
                    x = float(parts[1]),
                    z = float(parts[2]),
                    y = float(parts[3]),
                    # y = float(parts[2]),
                    # z = float(parts[3]),
                    size = float(parts[4])
                )
                body_count = body_count + 1
                results.append(body)
            
            elif file_type == "joint":
                parts = line.split(',')
                joint = JointPart(
                    id = int(parts[0]),
                    base_body = int(parts[1]),
                    other_body = int(parts[2]),
                    px = float(parts[3]),
                    pz = float(parts[4]),
                    py = float(parts[5]),
                    # py = float(parts[4]),
                    # pz = float(parts[5]),
                    ax = float(parts[6]),
                    az = float(parts[7]),
                    ay = float(parts[8]),
                    # ay = float(parts[7]),
                    # az = float(parts[8]),
                    lower_limit = float(parts[9]),
                    upper_limit = float(parts[10]),
                    # Legacy accepts a leading "T".  Be equally tolerant of
                    # whitespace/casing so an active evolved joint is never
                    # silently loaded as passive.
                    motor = parts[11].strip().lower() in {"true", "t", "1"}
                )
                # NEW (2026-11-08 integration, muscled_limbs_exp): optional 13th column =
                # genome-set muscle strength (multiplier on the torque cap).
                joint.strength = float(parts[12]) if len(parts) > 12 and parts[12].strip() else 1.0
                # NEW (2026-12-27): optional 14th column = genome-set tendon strain (used with TENDON_STRAIN_MODE=gene)
                joint.tendon_strain = float(parts[13]) if len(parts) > 13 and parts[13].strip() else None
                joint_count = joint_count + 1
                results.append(joint)
            
            elif file_type == "sensor":
                parts = line.split(',')
                sensor = SensorPart(
                    id = int(parts[0]),
                    body_id = int(parts[1]),
                    x = float(parts[2]),

                    z = float(parts[3]),
                    y = float(parts[4])
                    # y = float(parts[3]),
                    # z = float(parts[4])
                )
                sensor_count = sensor_count + 1
                results.append(sensor)
    # for debugging
    # print("")
    # print("sensors : " + str(sensor_count))
    # print("bodies : " + str(body_count))
    # print("joints : " + str(joint_count))
    # print("")
    return results



# NEW (2026-11-08 integration, network_fix_exp): multiplies every ANN weight as it is loaded.
# 1.0 = unchanged. The genome's wire weight is atan(x/pi), bounded by +/-pi/2; with the
# CTRNN's activation (slope at most 1/2) a single wire can then never reach loop gain 1
# (claude/ctrnn-capability-audit.md). 4/(pi/2) = 2.546 widens the per-wire range to +/-4
# (loop gain up to 2), as in McHale & Husbands' quadruped CTRNNs. All four pathways.
WIRE_WEIGHT_SCALE = float(os.environ.get("WIRE_WEIGHT_SCALE", "1.0"))


def load_matrix_from_file(filename):
    """Load ANN weight matrix from CSV file (scaled by WIRE_WEIGHT_SCALE)"""
    matrix = []
    
    if not Path(filename).exists():
        print(f"Warning: Matrix file {filename} not found")
        return matrix
    
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            row = [float(x) * WIRE_WEIGHT_SCALE for x in line.split(',')]  # NEW (2026-11-08 integration): weight scale
            matrix.append(row)
    
    return matrix



def build_blueprint_filenames(io_file, sim_number):
    """Build file paths matching C++ naming convention"""
    def insert_sim_number(template, sim_num):
        parts = template.split('_bf_')
        return f"{parts[0]}_bf_{sim_num}{parts[1]}"
    
    io_dir = Path(io_file)
    
    return {
        'body': str(io_dir / insert_sim_number(f"b_bf_.dat", sim_number)),
        'joint': str(io_dir / insert_sim_number(f"j_bf_.dat", sim_number)),
        'sensor': str(io_dir / insert_sim_number(f"s_bf_.dat", sim_number)),
        's2n': str(io_dir / insert_sim_number(f"s2n_bf_.dat", sim_number)),
        'n2n': str(io_dir / insert_sim_number(f"n2n_bf_.dat", sim_number)),
        's2j': str(io_dir / insert_sim_number(f"s2j_bf_.dat", sim_number)),
        'n2j': str(io_dir / insert_sim_number(f"n2j_bf_.dat", sim_number)),
    }



def save_robot_record(world, io_file, sim_number, status, joints=None, sensors=None):
    """NEW (2026-12-28): write sim_<n>_robot.json beside sim_<n>.dat, describing the robot as the
    builder actually built it (after limb pruning, range clamping and network mapping), for the
    run database's `robots` table (multi_evodevo/AArunit.py). It is written after scoring, so it
    can't change the result. `joints` and `sensors` are the blueprint lists in file order (their
    positions are the network matrices' joint columns and sensor rows).

    status: 'ok', 'invalid_build' (no robot), or 'settle_rejected' (built, then rejected)."""
    import json
    try:
        record = _robot_record(world, status, joints, sensors)
    except Exception as error:   # a record bug must never cost a result (fitness is already saved)
        record = {"status": "record_error", "error": repr(error)}
    with open(os.path.join(os.path.abspath(io_file), f'sim_{sim_number}_robot.json'), 'w') as fw:
        json.dump(record, fw)


def _robot_record(world, status, joints, sensors):
    """the dict save_robot_record writes (NEW 2026-12-28)"""
    record = {"status": status}
    built = getattr(world, 'robot_id', None) is not None and joints is not None
    if built:
        bodies = list(getattr(world, 'body_parts', []))
        record["body_sizes"] = [round(float(b.size), 6) for b in bodies]
        built_joints = list(getattr(world, 'joint_parts', []))
        built_ids = {id(j) for j in built_joints}
        muscled = set(getattr(world, 'muscle_params', {}) or {})
        jrows = []
        for pos, joint in enumerate(joints):
            if id(joint) not in built_ids:
                continue
            idx = world.joint_indices_map.get(joint.id)
            rigid = bool(getattr(joint, 'is_rigid', False))
            # built range (after the builder's geometry clamp) and the evolved range it came from
            lo, hi = float(joint.lower_limit), float(joint.upper_limit)
            elo = getattr(joint, 'evolved_lower_limit', None)
            ehi = getattr(joint, 'evolved_upper_limit', None)
            elo = lo if elo is None else float(elo)
            ehi = hi if ehi is None else float(ehi)
            jrows.append({"col": pos, "id": joint.id, "free": not rigid,
                          "muscle": idx is not None and idx in muscled,
                          "strength": float(getattr(joint, 'strength', 1.0)),
                          "tendon_strain": getattr(joint, 'tendon_strain', None),
                          "limits": [round(lo, 6), round(hi, 6)],
                          "evolved_limits": [round(elo, 6), round(ehi, 6)]})
        record["joints"] = jrows
        kept_sensors = {id(s_) for s_ in getattr(world, 'sensors', [])}
        s_rows = [r for r, s_ in enumerate(sensors or []) if id(s_) in kept_sensors]
        n_neurons = len(world.weights_n2n) if world.weights_n2n else (
            len(world.weights_n2j) if world.weights_n2j else 0)
        j_cols = [j["col"] for j in jrows]
        edges = []
        def add(matrix, src, dst, rows, cols):
            for r in rows:
                if r >= len(matrix or []):
                    continue
                for c in cols:
                    if c < len(matrix[r]) and matrix[r][c] != 0:
                        edges.append([f"{src}{r}", f"{dst}{c}", round(float(matrix[r][c]), 6)])
        add(world.weights_s2n, "s", "n", s_rows, range(n_neurons))
        add(world.weights_n2n, "n", "n", range(n_neurons), range(n_neurons))
        add(world.weights_s2j, "s", "j", s_rows, j_cols)
        add(world.weights_n2j, "n", "j", range(n_neurons), j_cols)
        # working neurons: a directed path to a built, muscled joint
        targets = {f"j{j['col']}" for j in jrows if j["muscle"]}
        reach = set(targets)
        changed = True
        while changed:
            changed = False
            for a, b, _ in edges:
                if b in reach and a not in reach:
                    reach.add(a); changed = True
        record["network"] = {"s": s_rows, "n": n_neurons, "j": j_cols, "edges": edges}
        record["n_working_neurons"] = sum(1 for k in range(n_neurons) if f"n{k}" in reach)
    return record


def run_simulation(io_file, sim_number, gravity, headless=False, max_steps=5000,
                    diagnostics_path=None, settle=True, settle_max_steps=None,
                    seed=None):
    """Run the PyBullet physics simulation

    settle: if True (default), run a passive pre-episode settle (see
        PyBulletWorld.settle) after create_robot() and before the scored
        step loop, so the robot starts from a ~0-potential-energy resting
        position instead of its raw evolved spawn pose. Set False to
        reproduce the pre-settle behavior exactly, for A/B comparison.
    settle_max_steps: step budget passed to PyBulletWorld.settle(); None
        uses that method's own default (SETTLE_MAX_STEPS).
    seed: per-evaluation seed for the CTRNN's neural noise (see
        NEURON_NOISE_SD in physics_engine_MULTI). None uses seed 0.
    """

    # load blueprints / bodies / weights
    files = build_blueprint_filenames(io_file, sim_number)

    bodies = load_blueprints_from_file(files['body'], 'body')
    joints = load_blueprints_from_file(files['joint'], 'joint')
    sensors = load_blueprints_from_file(files['sensor'], 'sensor')

    weights_s2n = load_matrix_from_file(files['s2n'])
    weights_n2n = load_matrix_from_file(files['n2n'])
    weights_s2j = load_matrix_from_file(files['s2j'])
    weights_n2j = load_matrix_from_file(files['n2j'])

    # Initialize world (either in graphics or headless mode)
    world = PyBulletWorld(gravity=gravity, headless=headless, diagnostics_path=diagnostics_path,
                          noise_seed=seed)
    print(f"NOISE: seed={world.noise_seed}" + ("" if world.noise_seed_given else " (default; no --seed given)"))

    world.weights_s2n = weights_s2n
    world.weights_n2n = weights_n2n
    world.weights_s2j = weights_s2j
    world.weights_n2j = weights_n2j
    
    print("building")

    # Create bodies and joints
    #print("Creating physics objects...")
    try:
        robot_id = world.create_robot(bodies, joints, sensors)
    except InvalidBodyPlanError as error:
        # Invalid morphology is a failed evolutionary trial, not a runner
        # failure.  Always write fitness output so the parent process does
        # not wait for a file that will never arrive.
        print(error)
        output_file = os.path.join(os.path.abspath(io_file), f'sim_{sim_number}.dat')
        world.save_position(output_file, completed=False)
        save_robot_record(world, io_file, sim_number, 'invalid_build')   # NEW (2026-12-28)
        world.disconnect()
        return 0

    if robot_id is None:
        output_file = os.path.join(os.path.abspath(io_file), f'sim_{sim_number}.dat')
        world.save_position(output_file, completed=False)
        save_robot_record(world, io_file, sim_number, 'invalid_build')   # NEW (2026-12-28)
        world.disconnect()
        return 0

    '''
    # creating sensors
    for sensor in sensors:
        world.add_sensor(sensor)
    '''

    if not headless:
        # disable GUI panel clutter (optional, makes it look cleaner)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

    # Passive pre-episode settle ("0-potential-energy start"; see
    # PyBulletWorld.settle and claude/joint-explosion-investigation.md).
    # Runs before the scored loop below and before the controller ever
    # sees a sensor reading, so it has no way to influence what the CTRNN
    # does during the scored episode -- it only changes the pose/velocity
    # the scored episode starts from, and where save_position() measures
    # distance from.
    if settle:
        # NEW (2026-11-08 integration): settle() raises InvalidBodyPlanError when the settled
        # posture is physically invalid (SETTLE_REJECT_PENETRATION). Record a failed
        # trial (fitness 0) instead of crashing, so the parent never waits for output.
        try:
            if settle_max_steps is not None:
                world.settle(max_steps=settle_max_steps)
            else:
                world.settle()
        except InvalidBodyPlanError as error:
            print(error)
            output_file = os.path.join(os.path.abspath(io_file), f'sim_{sim_number}.dat')
            world.save_position(output_file, completed=False)
            save_robot_record(world, io_file, sim_number, 'settle_rejected', joints, sensors)   # NEW (2026-12-28)
            world.disconnect()
            return 0

    # run simulation for all steps
    # NEW (2026-11-08 integration): FITNESS_MODE=sustained scores only the second half of the
    # trial (origin re-anchored at the midpoint, distance doubled). Default 'total' = unchanged.
    sustained = os.environ.get("FITNESS_MODE", "total") == "sustained"
    for step in range(max_steps + 1):
        if sustained and step == max_steps // 2:
            world.mark_fitness_origin()
        if not headless:
            print("STEP NUMBER: " + str(step))
            world.step(headless=False)
            time.sleep(world.dt)
        
        else:
            world.step()
    
    # Save final position
    output_file = os.path.join(os.path.abspath(io_file), f'sim_{sim_number}.dat')
    world.save_position(output_file, completed=True)
    save_robot_record(world, io_file, sim_number, 'ok', joints, sensors)   # NEW (2026-12-28)

    
    # Cleanup
    world.disconnect()

    print(max_steps)
    return 0



def main():
    parser = argparse.ArgumentParser(
        description="EvoDevo PyBullet Physics Simulation"
    )
    parser.add_argument(
        "-f", "--file",
        default="blueprint.dat",
        help="Base configuration file path"
    )
    parser.add_argument(
        "-n", "--number",
        type=int,
        default=0,
        help="Simulation number"
    )
    parser.add_argument(
        "-g", "--gravity",
        type=float,
        default=-9.81,
        help="Gravity value"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no graphics)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Number of simulation steps"
    )
    parser.add_argument(
        "--diagnostics",
        default=None,
        help=(
            "If given, write a per-step/per-joint diagnostics CSV to this "
            "path (commanded torque, joint-limit state, parent-link "
            "self-contact penetration, base speed) -- see "
            "PyBulletWorld._record_diagnostics for column meanings."
        )
    )
    parser.add_argument(
        "--no-settle",
        action="store_true",
        help=(
            "Skip the passive pre-episode settle (see PyBulletWorld.settle) "
            "and score the robot's raw evolved spawn pose directly, "
            "reproducing the pre-settle behavior exactly. Settling is on "
            "by default; this flag exists for A/B comparison."
        )
    )
    parser.add_argument(
        "--settle-max-steps",
        type=int,
        default=None,
        help=(
            "Step budget for the passive settle phase before it is forced "
            "to stop (default: PyBulletWorld.SETTLE_MAX_STEPS, currently "
            "400). Ignored if --no-settle is given."
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Per-evaluation seed for the CTRNN's neural noise (normally the "
            "agent's per-generation seed from multi_evodevo, stored in the "
            "agent_seed database column). Omitted: seed 0."
        )
    )

    args = parser.parse_args()

    return run_simulation(
        io_file=args.file,
        sim_number=args.number,
        gravity=args.gravity,
        headless=args.headless,
        max_steps=args.steps,
        diagnostics_path=args.diagnostics,
        settle=not args.no_settle,
        settle_max_steps=args.settle_max_steps,
        seed=args.seed
    )



if __name__ == "__main__":
    sys.exit(main())
