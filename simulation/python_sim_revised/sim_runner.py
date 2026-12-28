"""sim_runner.py (renamed from interface/runit.py, 2026-12-25)
Calls the physics engine world every time we want to run a simulation.

Author: James Hatch
"""

import subprocess
import sys
import os
from pathlib import Path


def run_simulation_entry(io_file, sim_number, gravity, headless=True, steps=1000,
                          diagnostics_path=None, settle=True, settle_max_steps=None,
                          seed=None):
    """
    Run the PyBullet physics simulation.

    Args:
        io_file (str): Base configuration file path
        sim_number (int): Simulation number
        gravity (float): Gravity value
        headless (bool): Run in headless mode (yes or no)
        steps (int): Number of simulation steps
        diagnostics_path (str): If given, per-step/per-joint diagnostics CSV
            path passed through to main.py's --diagnostics (see
            PyBulletWorld._record_diagnostics). None by default -- normal
            evolutionary runs should not pay for this.
        settle (bool): If True (default), main.py runs its passive
            pre-episode settle (see PyBulletWorld.settle) before scoring.
            Pass False to reproduce the pre-settle behavior exactly, for
            A/B comparison against this fix.
        settle_max_steps (int): Step budget forwarded to main.py's
            --settle-max-steps. None uses main.py's own default.
        seed (int): Per-evaluation neural-noise seed forwarded to main.py's
            --seed (the agent's per-generation seed from multi_evodevo).

    Returns:
        int: Exit code from the simulation
    """
    script_dir = Path(__file__).parent
    main_script = script_dir / "main.py"

    if not main_script.exists():
        print(f"ERROR: {main_script} not found!")
        return 1

    '''
    print("=" * 70)
    print("EvoDevo PyBullet Physics Simulation")
    print("=" * 70)
    print(f"Script: {main_script}")
    print("=" * 70)
    print()
    '''

    # Build command
    cmd = [sys.executable, str(main_script)]
    cmd.extend(["-f", str(io_file)])
    cmd.extend(["-n", str(sim_number)])
    cmd.extend(["-g", str(gravity)])
    cmd.extend(["--steps", str(steps)])

    if headless:
        cmd.append("--headless")

    if diagnostics_path:
        cmd.extend(["--diagnostics", str(diagnostics_path)])

    if seed is not None:
        cmd.extend(["--seed", str(int(seed))])

    if not settle:
        cmd.append("--no-settle")
    elif settle_max_steps is not None:
        cmd.extend(["--settle-max-steps", str(settle_max_steps)])


    # Run the simulation
    try:
        result = subprocess.run(cmd, cwd=str(script_dir))
        return result.returncode
        '''
        if headless:
            result = subprocess.run(cmd, cwd=str(script_dir))
            return result.returncode
        else:
            return os.system(cmd, cwd=str(script_dir))
        '''
    except FileNotFoundError:
        print(f"ERROR: Could not find Python executable")
        return 1
    except Exception as e:
        print(f"ERROR: Failed to run simulation: {e}")
        return 1
    



def main():
    """
    Main entry point for the simulation
    Runs the simulation with specified parameters
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run the EvoDevo PyBullet Physics Simulation"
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
        "--steps",
        type=int,
        default=1000,
        help="Number of simulation steps"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no graphics)"
    )
    parser.add_argument(
        "--diagnostics",
        default=None,
        help="If given, write a per-step/per-joint diagnostics CSV to this path"
    )
    parser.add_argument(
        "--no-settle",
        action="store_true",
        help=(
            "Skip the passive pre-episode settle and score the robot's raw "
            "evolved spawn pose directly (pre-settle behavior). On by "
            "default; this flag is for A/B comparison."
        )
    )
    parser.add_argument(
        "--settle-max-steps",
        type=int,
        default=None,
        help="Step budget for the passive settle phase. Ignored if --no-settle is given."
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

    return run_simulation_entry(
        io_file=args.file,
        sim_number=args.number,
        gravity=args.gravity,
        headless=args.headless,
        steps=args.steps,
        diagnostics_path=args.diagnostics,
        settle=not args.no_settle,
        settle_max_steps=args.settle_max_steps,
        seed=args.seed
    )


if __name__ == "__main__":
    sys.exit(main())
