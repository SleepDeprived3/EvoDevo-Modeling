import sys, os, json

REPO = os.path.expanduser("~/mnt/EvoDevo-Modeling")
sys.path.insert(0, os.path.join(REPO, "multi_evodevo"))
sys.path.insert(0, os.path.join(REPO, "simulation", "python_sim"))

from numpy.random import RandomState
import initiate, develop, blueprint as bp_module, export as export_module
import main as sim_main

SCRATCH = os.path.join(REPO, "_scratch_genome_replay")
IO_DIR = os.path.join(SCRATCH, "io") + "/"
os.makedirs(IO_DIR, exist_ok=True)

with open(os.path.join(SCRATCH, "genomes.json")) as f:
    genomes = json.load(f)

results = {}
for sim_num_str, info in genomes.items():
    somaline = info["somaline"]
    fitness_reported = info["fitness"]
    sim_num = int(sim_num_str)
    prng = RandomState(42)
    proto_parts, genome_to_build = initiate.setup_agent(somaline, 0, prng)
    parts_developed = develop.update_cycles(proto_parts)
    frame_selection = develop.select_frame_parts(parts_developed)
    if any(i == [] for i in frame_selection):
        results[sim_num_str] = {"error": "frame_selection_empty"}
        print(sim_num_str, "ABORT frame_selection_empty")
        continue
    ann_selection = develop.select_ann_parts(parts_developed, frame_selection)
    if any(i == [] for i in ann_selection):
        results[sim_num_str] = {"error": "ann_selection_empty"}
        print(sim_num_str, "ABORT ann_selection_empty")
        continue
    blueprints = bp_module.all_parts_to_send(parts_developed, frame_selection, ann_selection)
    export_module.export_all(blueprints[0], blueprints[1], blueprints[2],
                              blueprints[3], blueprints[4], blueprints[5],
                              blueprints[6], sim_num, IO_DIR)

    body_file = IO_DIR + f"b_bf_{sim_num}.dat"
    joint_file = IO_DIR + f"j_bf_{sim_num}.dat"
    bodies_raw = open(body_file).read().strip().splitlines()
    joints_raw = open(joint_file).read().strip().splitlines() if os.path.exists(joint_file) else []

    diag_settle = os.path.join(SCRATCH, f"diag_{sim_num_str}_settle.csv")
    diag_nosettle = os.path.join(SCRATCH, f"diag_{sim_num_str}_nosettle.csv")
    simdat = IO_DIR + f"sim_{sim_num}.dat"

    sim_main.run_simulation(IO_DIR, sim_num, gravity=-10, headless=True, max_steps=1000,
                             diagnostics_path=diag_settle, settle=True)
    reported_settle = open(simdat).read().strip()

    sim_main.run_simulation(IO_DIR, sim_num, gravity=-10, headless=True, max_steps=1000,
                             diagnostics_path=diag_nosettle, settle=False)
    reported_nosettle = open(simdat).read().strip()

    results[sim_num_str] = {
        "fitness_from_csv": fitness_reported,
        "bodies": bodies_raw,
        "joints": joints_raw,
        "reported_settle": reported_settle,
        "reported_nosettle": reported_nosettle,
    }
    print(sim_num_str, "fitness_csv=", fitness_reported, "settle=", reported_settle, "nosettle=", reported_nosettle)
    print("  bodies:", bodies_raw)
    print("  joints:", joints_raw)

with open(os.path.join(SCRATCH, "results_summary.json"), "w") as f:
    json.dump(results, f, indent=2)
print("DONE")
