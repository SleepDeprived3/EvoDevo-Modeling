"""runit --- a module that integrates the other code into an
experimental run with data collection.

Author: Joshua Hawthorne-Madell
"""

import argparse
import os
import multiprocessing as mp
from functools import partial
import sqlite3
import pickle
import csv
from operator import itemgetter
import pandas as pd 
from numpy.random import RandomState
import cProfile
from tqdm import tqdm
# NEW (2026-11-08): used by the multi-run experiment driver below
import json
import math
import datetime
import subprocess
import tempfile
import numpy as np

# NEW (2026-11-08): default configuration for every run = the latest experiment's
# settings (experiment 29; simulation/python_sim/notes/experiment_notes.md).
# Physics-engine, runner and development switches are environment variables. They
# are applied here as *defaults* (a value already set in the shell wins) and must be
# set before develop.py is imported (TROPHIC_WIRING is read at import) and before
# the physics subprocesses start (they inherit this environment). The effective
# values are written to each experiment folder's config.json.
EXPERIMENT_SWITCHES = {
    # physics engine (simulation/python_sim/python/physics_engine_revised.py)
    'ROLL_MODE': 'crr',
    'ROLL_CRR': '0.25',
    'SENSOR_HALF_ANGLE_DEG': '90',
    'SENSOR_MODE': 'tonic',
    'SENSOR_TAU': '0.05',
    'SETTLE_PERTURB': '1',
    'SETTLE_REJECT_PENETRATION': '1',
    'BODY_MASS_SCALE': str(1 / 6),
    'JOINT_SPEED_BACKSTOP': '100',
    'NEURON_SUBSTEPS': 'auto',
    'MUSCLE_EXCITATION': 'graded',
    'SERVO_GAIN_IN_TIME': '1',
    'HILL_IMPLICIT': '1',
    'SEGMENT_SIZE_RATIO': '2',
    'NEURON_NOISE_SD': '0.1',
    'NEURON_NOISE_TAU': '0.05',
    # runner (simulation/python_sim/python/experiments/main.py)
    'WIRE_WEIGHT_SCALE': str(4 / (math.pi / 2)),
    'FITNESS_MODE': 'total',
    'FITNESS_POINT': 'com',     # fitness uses center of mass
    # NEW (2026-12-14): muscle speed scale (Hill curve end, servo maxVelocity, excitation saturation; 6 = legacy)
    # and muscle strength multiplier (8 = legacy)
    'HILL_VMAX': '12.0',
    'MUSCLE_STRENGTH_SCALE': '16.0',
    # NEW (2026-12-13): network output -> joint target map (sim_config MuscleConfig.output_map; 'pi' = legacy,
    # 'range' = rest at the joint minimum (2026-12-14), 'range_mid' = entry 35's mid-range rest)
    'OUTPUT_MAP': 'pi',
    # development (multi_evodevo/develop.py)
    'TROPHIC_WIRING': '1',
    # NEW (2026-12-14): every free joint muscled (sim_config DevelopmentConfig; '0' = the motor gene decides, as before)
    'MUSCLED_FREE_JOINTS': '1',
    # NEW (2026-12-14): wiring rules (sim_config WiringConfig): wire choice by 'rotation' (legacy) or 'affinity'
    # (chemoaffinity), wires brought by each sensor and neuron, and dealing only to parts that will be built
    'WIRING_MODE': 'affinity',  # wiring is chemical affinity
    'PART_WIRES': '1',      # sensors/neurons spawn with their own wires
    # NEW (2026-12-14, entry 38): neuron part-wire direction ('gene' default; 'alternate' = entry 37) and
    # BUILT_ONLY_WIRING on by default (it fixes the pruned-limb network mapping; '0' = legacy)
    'PART_WIRE_DIRECTION': 'gene',
    # NEW (2026-12-21): series-elastic tendon (sim_config MuscleConfig.tendon; '0' = servo, legacy)
    'TENDON': '1',          # elastic tendons
    # NEW (2026-12-21): pivot-to-child surface gap as a fraction of the smaller radius (sim_config PlacementConfig)
    'JOINT_GAP_FRACTION': '0.12',
    # NEW (2026-12-27): free/rigid rule (sim_config DevelopmentConfig; 'sign' = legacy, 'threshold' = no FR regulators
    # gives a free joint, enough FR- a rigid one) and its parameters, and per-joint tendon strain from the genome
    # (sim_config MuscleConfig.tendon_strain_mode; 'fixed' = legacy, every tendon uses TENDON_STRAIN)
    'FREE_RIGID_RULE': 'threshold',
    'FR_RIGID_THRESHOLD': '0.5',
    'FR_PSEUDOCOUNT': '1.0',
    'TENDON_STRAIN_MIN': '0.05',
    'TENDON_STRAIN_MAX': '0.8',
    'TENDON_STRAIN_MODE': 'gene',
    'BUILT_ONLY_WIRING': '1',
    # NEW (2026-12-13): reciprocal neuron-to-neuron wiring (sim_config WiringConfig.reciprocal; '0' = legacy)
    'RECIPROCAL_WIRING': '0',
}
for _key, _value in EXPERIMENT_SWITCHES.items():
    os.environ.setdefault(_key, _value)

import part
import initiate
import AAdevelop as develop   # 2026-12-27: develop.py renamed AAdevelop.py
import blueprint
import export
import simulate
import selection
import AAsubpart as subpart  # 2026-12-27: subpart.py renamed AAsubpart.py; NEW (2026-11-08): development constants for config.json


def do_cprofile(func):
    def profiled_func(*args, **kwargs):
        profile = cProfile.Profile()
        try:
            profile.enable()
            result = func(*args, **kwargs)
            profile.disable()
            return result
        finally:
            profile.print_stats()
    return profiled_func


def make_io_file(pop, repro_cond, build_cond, grav, io_dir='../io/'):
    mod_repro_cond = int(repro_cond * 10000)
    mod_build_cond = int(build_cond * 10000)
    cond_str = 'pop{}r{:04}b{:04}pop{}'.format(pop,
                                          mod_repro_cond,
                                          mod_build_cond,
                                          grav)
    io_file = ''.join((io_dir, cond_str))

    # ensures io is a folder
    if not io_file.endswith('/'):
        io_file += '/'

    # creates the folder if it doesn't exist
    if not os.path.isdir(io_file):
        os.makedirs(io_file)

    # returnst the absolute path
    return os.path.abspath(io_file) + '/'


# Making a set of populations, and a function to grab them
def make_population_db(db='../data/population_genes.db', num=151):
    if not os.path.isdir(db[:8]):
        os.makedirs(db[:8])
    conn = sqlite3.connect(db)
    c = conn.cursor()
    for i in range(num):
        table = ''.join(('pop', str(i)))
        s = 'CREATE TABLE {} (id INT PRIMARY KEY, genome TEXT)'.format(table)
        c.execute(s)
    conn.commit()
    conn.close()


def fill_population_table(table, db='../data/population_genes.db'):
    conn = sqlite3.connect(db)
    c = conn.cursor()
    pop = list()
    prng = RandomState(24)
    for i in range(60):
        genome = initiate.generate_genome(18000, prng)
        pop.append((i, genome))
    s = 'INSERT into pop{} VALUES (?, ?)'.format(table)
    c.executemany(s, pop)
    conn.commit()
    conn.close()


def make_filled_db(db='../data/population_genes.db', num=151):
    make_population_db(db, num)
    for i in range(num):
        fill_population_table(i, db)


def grab_pop_genome(table, agent, db='../data/population_genes.db'):
    conn = sqlite3.connect(db)
    c = conn.cursor()
    t = (agent,)
    s = 'SELECT genome FROM pop{} WHERE id=?'.format(table)
    c.execute(s, t)
    genome = c.fetchone()
    conn.close()
    return genome[0]


# Create and manage simulation data
# NEW (2026-12-28): one row per robot per generation, written with its fitness: the robot as the physics
# builder built it (sim_<n>_robot.json from the physics process) plus each built joint's JR_FR+/JR_FR-
# regulator totals from development. Lists are JSON text, one entry per built joint (in blueprint order;
# joint_cols gives each one's blueprint column). status: 'ok', 'invalid_build', 'settle_rejected',
# 'aborted' (no buildable frame or network; never simulated), 'not_simulated' (random-fitness run),
# 'no_record' (the physics process wrote no record).
ROBOT_TABLE_COLUMNS = (
    ('gen', 'INT'), ('sim_num', 'INT'), ('status', 'TEXT'), ('fitness', 'REAL'),
    ('n_bodies', 'INT'), ('body_sizes', 'TEXT'),
    ('n_joints', 'INT'), ('joint_cols', 'TEXT'), ('joint_fr', 'TEXT'), ('joint_free', 'TEXT'),
    ('joint_limits', 'TEXT'), ('joint_evolved_limits', 'TEXT'),
    ('n_muscles', 'INT'), ('muscle_present', 'TEXT'), ('muscle_strength', 'TEXT'), ('tendon_strain', 'TEXT'),
    ('n_sensors', 'INT'), ('n_neurons', 'INT'), ('n_wires', 'INT'), ('n_working_neurons', 'INT'),
    ('network', 'TEXT'),
)
ROBOT_TABLE_SQL = ('CREATE TABLE IF NOT EXISTS robots ('
                   + ', '.join('{} {}'.format(n, t) for n, t in ROBOT_TABLE_COLUMNS)
                   + ', PRIMARY KEY (gen, sim_num))')


def make_sql_db(population, reproduction_cond,
                building_cond, generations, grav, db_path=None):
    mod_repro_cond = int(reproduction_cond * 10000)
    mod_build_cond = int(building_cond * 10000)
    the_file = '../data/pop{}r{:04}b{:04}g{}.db'.format(population,
                                                        mod_repro_cond,
                                                        mod_build_cond,
                                                        grav)
    if db_path is not None:
        # NEW (2026-11-08): explicit database path (one per run of an experiment)
        the_file = db_path
        os.makedirs(os.path.dirname(os.path.abspath(the_file)), exist_ok=True)
        if os.path.isfile(the_file):
            raise FileExistsError(the_file)
    elif not os.path.isdir(the_file[:8]):
        os.makedirs(the_file[:8])
    while db_path is None and (os.path.isfile(the_file)):
        # print the_file
        index = the_file.find('.db')
        if the_file[index-1] == ')':
            if the_file[index-3:index-1] == '10':
                raise ValueError
            count = int(the_file[index-2]) + 1
            insert = ''.join((' (', str(count), ')'))
            the_file = ''.join((the_file[:index-4], insert, '.db'))
        else:
            the_file = ''.join((the_file[:index], ' (1).db'))
    # print the_file
    conn = sqlite3.connect(the_file)
    c = conn.cursor()
    for i in range(generations):
        # agent_seed: the agent's per-generation seed (from the master
        # RandomState(42) stream). It drives development build errors and,
        # passed to the physics sim, the CTRNN's neural noise -- store it so
        # any agent can be replayed exactly (see run_generation_graphic).
        s = '''CREATE TABLE gen{} (sim_num INT PRIMARY KEY,
        parent INT, fitness REAL, reproduction_error_rate REAL,
        buidling_error_rate REAL, germline_genes TEXT,
        somaline_genes TEXT, agent_seed INT)'''.format(i)
        c.execute(s)
    c.execute(ROBOT_TABLE_SQL)   # NEW (2026-12-28)
    conn.commit()
    conn.close()
    return the_file


def write_to_sql_table(db, generation, data, robot=None):
    """Writes one robot's row to gen<generation>; NEW (2026-12-28): and its `robots` row
    (a dict from robot_row) in the same transaction."""
    conn = sqlite3.connect(db, timeout=60)
    c = conn.cursor()
    s = '''INSERT INTO gen{} VALUES (?, ?, ?, ?, ?, ?, ?, ?)'''.format(generation)
    c.execute(s, data)
    if robot is not None:
        c.execute(ROBOT_TABLE_SQL)
        names = [n for n, _ in ROBOT_TABLE_COLUMNS]
        c.execute('INSERT OR REPLACE INTO robots ({}) VALUES ({})'.format(
            ', '.join(names), ', '.join('?' * len(names))), [robot.get(n) for n in names])
    conn.commit()
    conn.close()


def robot_row(gen, sim_num, fitness, status, record=None, fr_by_col=None):
    """NEW (2026-12-28): the `robots` row for one robot. record: the physics process's
    sim_<n>_robot.json (None if it wasn't simulated); fr_by_col: [FR+, FR-] regulator totals
    of each blueprint joint, from development."""
    row = {'gen': gen, 'sim_num': sim_num, 'status': status, 'fitness': fitness}
    if record is None:
        return row
    row['status'] = record.get('status', status)
    if 'body_sizes' in record:
        row['n_bodies'] = len(record['body_sizes'])
        row['body_sizes'] = json.dumps(record['body_sizes'])
    if 'joints' in record:
        joints = record['joints']
        row['n_joints'] = len(joints)
        row['joint_cols'] = json.dumps([j['col'] for j in joints])
        if fr_by_col is not None:
            row['joint_fr'] = json.dumps([fr_by_col[j['col']] if j['col'] < len(fr_by_col) else None
                                          for j in joints])
        row['joint_free'] = json.dumps([j['free'] for j in joints])
        row['joint_limits'] = json.dumps([j['limits'] for j in joints])
        row['joint_evolved_limits'] = json.dumps([j.get('evolved_limits') for j in joints])
        row['n_muscles'] = sum(1 for j in joints if j['muscle'])
        row['muscle_present'] = json.dumps([j['muscle'] for j in joints])
        row['muscle_strength'] = json.dumps([j['strength'] if j['muscle'] else None for j in joints])
        row['tendon_strain'] = json.dumps([j.get('tendon_strain') for j in joints])
    if 'network' in record:
        net = record['network']
        row['n_sensors'] = len(net['s'])
        row['n_neurons'] = net['n']
        row['n_wires'] = len(net['edges'])
        row['n_working_neurons'] = record.get('n_working_neurons')
        row['network'] = json.dumps(net)
    return row


def grab_sim_selection_data(db, gen):
    conn = sqlite3.connect(db)
    c = conn.cursor()
    s = 'SELECT sim_num, fitness, germline_genes FROM gen{}'.format(gen)
    c.execute(s)
    data = sorted(c.fetchall(),
                  key=itemgetter(1, 0))
    conn.close()
    fitness = [data[i][1] for i in range(len(data))]
    genomes = [(data[i][0], data[i][2]) for i in range(len(data))]
    while fitness[-1] == '-nan':
        print(fitness)
        fitness.pop()
        fitness.insert(0, 0)
        print(fitness)
        genomes.insert(0, genomes.pop())
    return [fitness, genomes]


# For examining various aspects of the data
def grab_a_genome(db, gen, agent, u=False):
    conn = sqlite3.connect(db)
    c = conn.cursor()
    s = 'SELECT fitness, germline_genes, somaline_genes FROM gen{}'.format(gen)
    c.execute(s)
    data = sorted(c.fetchall(),
                  key=itemgetter(0))
    conn.close()
    if u:
        fitness = [data[i][0] for i in range(len(data))]
        germ_g = [data[i][1] for i in range(len(data))]
        soma_g = [data[i][2] for i in range(len(data))]
        while fitness[-1] == '-nan':
            fitness.pop()
            fitness.insert(0, 0)
            germ_g.insert(0, germ_g.pop())
            soma_g.insert(0, soma_g.pop())
        return [germ_g, soma_g]
    return data[agent][1:]


def grab_all_genomes(db):
    conn = sqlite3.connect(db)
    c = conn.cursor()
    sl = list()
    c.execute("SELECT name FROM sqlite_master WHERE type='table';")
    for i in range(len(c.fetchall())):
        sl.append('SELECT germline_genes, somaline_genes from gen{}'.format(i))
    genomes = list()
    for i in sl:
        c.execute(i)
        gen_genomes = c.fetchall()
        # gen_genomes = [gen_genomes[i][0] for i in len(gen_genomes)]
        genomes.append(gen_genomes)
    conn.close()
    return genomes


def compare_data(db1, db2, gen):
    conn = sqlite3.connect(db1)
    c = conn.cursor()
    s = 'SELECT sim_num, fitness, germline_genes, somaline_genes FROM gen{}'.format(gen)
    c.execute(s)
    data1 = sorted(c.fetchall(),
                   key=itemgetter(0))
    conn.close()
    conn = sqlite3.connect(db2)
    c = conn.cursor()
    s = 'SELECT sim_num, fitness, germline_genes, somaline_genes FROM gen{}'.format(gen)
    c.execute(s)
    data2 = sorted(c.fetchall(),
                   key=itemgetter(0))
    conn.close()
    # return [fitnesses, genomes]
    diff = list()
    for i in range(len(data1)):
        diff.append([data1[i][j] == data2[i][j] for j in range(1, 4)])
    for num, check in enumerate(diff):
        if all(check):
            print(data1[num][0], check)
        else:
            print(data1[num][0], check, data1[num][1], data2[num][1])


'''
def consolidate_csvs(seeds, gravity, generations, pop_num, repro_cond, build_cond):
    # This function would read all the CSV files generated from the databases,
    # consolidate them into a single CSV file for easier analysis
    
    # configuring the output file and tracking missing files
    output_path = "/content/drive/MyDrive/data_10_runs_evodevo/merged_master_data.csv"
    missing_files = []
    first_write = True

    # total iterations: len(seeds) * len(gravity) * generations
    total_expected = len(seeds) * len(gravity) * generations

    # using a progress bar while merging files
    with tqdm(total=total_expected, desc="Merging Files") as pbar:
        for seed_cond in seeds:
            for grav_cond in gravity:
                for gen in range(generations):
                    file_name = f"pop{pop_num}r{repro_cond:04}b{build_cond:04}g{grav_cond}seed{seed_cond}_gen{gen}.csv"
                    file_path = f"/content/drive/MyDrive/data_10_runs_evodevo/{file_name}" # <-------------------------------------- needs to be adjusted and data/ and io/ need to be in repo

                    if os.path.exists(file_path):
                        try:
                            # read the individual CSV
                            new_table = pd.read_csv(file_path)

                            #aAdd metadata columns
                            new_table['gravity'] = grav_cond
                            new_table['generation'] = gen
                            new_table['seed'] = seed_cond

                            # turn the table to a CSV
                            # only write the header for the very first file
                            new_table.to_csv(output_path,
                                            mode='a',
                                            index=False,
                                            header=first_write)

                            first_write = False
                        except Exception as e:
                            print(f"\nError reading {file_name}: {e}")
                    else:
                        missing_files.append(file_name)

                    pbar.update(1)

    # report missing files (if any)
    if missing_files:
        print(f"\nFinished! {len(missing_files)} files were missing.")
        print("List of missing files:")
        for m in missing_files:
            print(f" - {m}")
    else:
        print("\nFinished! All files merged successfully.")

        '''

# Run and view one agent
def test_one_agent(pop, gen, build_er, repro_er, version, agent):
    db = '../data/pop{}r{:04}b{:04}.db'.format(pop,
                                               int(repro_er * 10000),
                                               int(build_er * 10000))
    if version != 0:
        index = db.find('.db')
        insert = ''.join((' (', str(version), ')'))
        db = ''.join((db[:index], insert, db[index:]))
    
    io_file = ''.join((make_io_file(pop, repro_er, build_er), '/'))
    genome, genome_to_build = grab_a_genome(db, gen, agent)
    filler_prng = RandomState(2)
    da_state = filler_prng.get_state()
    proto_parts, genome_to_build = initiate.setup_agent(genome_to_build,
                                                        0,
                                                        filler_prng)
    parts_developed = develop.update_cycles(proto_parts)
    frame_selection = develop.select_frame_parts(parts_developed)
    abort_data = (agent,
                  0, 
                  0, 
                  repro_er,
                  build_er,
                  genome,
                  genome_to_build)
    if any([i == [] for i in frame_selection]):
        return abort_data
    ann_selection = develop.select_ann_parts(parts_developed, frame_selection)
    if any([i == [] for i in ann_selection]):
        return abort_data
    blueprints = blueprint.all_parts_to_send(parts_developed, frame_selection,
                                             ann_selection)
    export.export_all(blueprints[0], blueprints[1], blueprints[2],
                      blueprints[3], blueprints[4], blueprints[5],
                      blueprints[6], agent, io_file)
    fitness = simulate.run_simulation(io_file, agent, True)
    data = (agent,
            0, 
            fitness,
            repro_er,
            build_er,
            genome,
            genome_to_build)
    return da_state


def grab_data(data_file):
    with open(data_file, 'r') as fr:
        lines = [line.strip('\n') for line in fr]
    return lines


def write_data(data_file, data, part=False):
    with open(data_file, 'w+') as fw:
        for line in data:
            if not part:
                fw.write(str(line))
                fw.write('\n')
            else:
                fw.write(str(line.characteristics))
                fw.write('\n')


def check_data(og, cp):
    dbs_with_errors = list()
    for dirname, dirs, files in os.walk(og):
        for filename in files:
            og_file = os.path.join(dirname, filename)
            og_data = grab_data(og_file)
            found = False
            for dirname2, dirs2, files2 in os.walk(cp):
                for filename2 in files2:
                    if filename == filename2:
                        found = True
                        cp_file = os.path.join(dirname2, filename2)
                        cp_data = grab_data(cp_file)
                        if cp_data != og_data:
                            print("ERROR with ", og_file)
                            dbs_with_errors.append(og_file[-14:-4])
            if not found:
                print("Could not find other ", og_file)
    dbs_with_errors = sorted(set(dbs_with_errors))
    print(len(dbs_with_errors), dbs_with_errors)


# Single simulation. Will be multiprocessed
def run_one(sim_num, seeds, all_genomes, gen, build_er, repro_er, io_file, db, grav,
            random_fitness=None):
    """Develop, simulate and record one robot.

    NEW (2026-11-08) random_fitness: None for a normal run. For the random-fitness
    (drift-control) run, a list with one pre-drawn value per robot: the robot is
    developed as usual (a robot that fails to develop still gets fitness 0), but
    the physics simulation is skipped and its fitness is random_fitness[sim_num].
    """
    
    agent_seed = int(seeds[sim_num])
    agent_prng = RandomState(agent_seed)
    genome_info = all_genomes[sim_num]
    
    parent = genome_info[0]
    genome = genome_info[1]
    proto_parts, genome_to_build = initiate.setup_agent(genome,
                                                        build_er,
                                                        agent_prng)
    parts_developed = develop.update_cycles(proto_parts)
    frame_selection = develop.select_frame_parts(parts_developed)
    abort_data = (sim_num,
                  parent,
                  0,  # fit = 0 when aborted
                  repro_er,
                  build_er,
                  genome,
                  genome_to_build,
                  agent_seed)
    if any([i == [] for i in frame_selection]):
        return write_to_sql_table(db, gen, abort_data, robot_row(gen, sim_num, 0, 'aborted'))
    ann_selection = develop.select_ann_parts(parts_developed,
                                             frame_selection)
    if any([i == [] for i in ann_selection]):
        return write_to_sql_table(db, gen, abort_data, robot_row(gen, sim_num, 0, 'aborted'))
    blueprints = blueprint.all_parts_to_send(parts_developed,
                                             frame_selection,
                                             ann_selection)
    record = None
    if random_fitness is not None:
        # NEW (2026-11-08): random-fitness run -- no physics, pre-drawn fitness
        fitness = float(random_fitness[sim_num])
        robot = robot_row(gen, sim_num, fitness, 'not_simulated')
    else:
        export.export_all(blueprints[0], blueprints[1], blueprints[2],
                          blueprints[3], blueprints[4], blueprints[5],
                          blueprints[6], sim_num, io_file)
        # NEW (2026-12-28): the physics process describes the built robot in sim_<n>_robot.json;
        # remove a stale one from an earlier generation first
        record_file = os.path.join(io_file, 'sim_{}_robot.json'.format(sim_num))
        if os.path.isfile(record_file):
            os.remove(record_file)
        fitness = simulate.run_simulation(io_file, sim_num, grav=grav, seed=agent_seed)
        try:
            with open(record_file) as fr:
                record = json.load(fr)
        except (OSError, ValueError):
            record = None
        # each blueprint joint's JR_FR+/JR_FR- totals (blueprint joint k = frame_selection[1][k])
        joint_list = [i for i in parts_developed if i.__class__ == subpart.JointPart]
        fr_by_col = [[round(float(v), 4) for v in joint_list[part.joint].reg_free_rigid]
                     for part in frame_selection[1]]
        robot = (robot_row(gen, sim_num, fitness, 'ok', record, fr_by_col) if record is not None
                 else robot_row(gen, sim_num, fitness, 'no_record'))
    data = (sim_num,
            parent,
            fitness,
            repro_er,
            build_er,
            genome,
            genome_to_build,
            agent_seed)
    return write_to_sql_table(db, gen, data, robot)


def run_generations(reproduction_error_rate, build_error_rate,
                    pop_num, grav=-9.81, generations=100, agents=60,
                    initial_genomes=None, evo_seed=42, db_path=None,
                    random_fitness_seed=None, run_dir=None, resume=False):
    """Evolve one population for `generations` generations; returns the database path.

    NEW (2026-11-08) keyword arguments. All are optional and their defaults give
    the old behaviour:
      initial_genomes: list of (id, genome) to start from. Default: table
          `pop_num` of ../data/population_genes.db.
      evo_seed: seed of the run's own stream (per-generation agent seeds and
          selection). The old code always used 42.
      db_path: where to create the run's database. Default: ../data/pop...db.
      random_fitness_seed: if given, this is the random-fitness (drift-control)
          run. Robots are developed but not simulated; each robot gets a fitness
          drawn from RandomState(random_fitness_seed), uniform in [0, 1), a new
          draw for every robot in every generation. Robots that fail to develop
          still get 0. The draws are made here, in the parent process, so they
          don't depend on which robots develop or on worker scheduling.
      run_dir: if given, the final PRNG state is pickled there, and (NEW
          2026-12-27) the run's blueprint files go to its own run_dir/io/ folder
          instead of the shared ../io/ folder, so concurrent runs with the same
          population size, error rates and gravity can't overwrite each other's
          robots (entry 44). Results are unchanged (the files are temporary).
      resume: NEW (2026-12-27). If True and db_path holds a database with at
          least one complete generation, evolution continues after its last
          complete generation L instead of starting over (see _resume_state);
          rows of a partial generation L+1 are deleted first. The result is
          identical to an uninterrupted run.
    """
    main_prng = RandomState(evo_seed)
    fitness_prng = (RandomState(random_fitness_seed)
                    if random_fitness_seed is not None else None)
    start = 0
    resumed = None
    if resume and db_path is not None and os.path.isfile(db_path):
        if initial_genomes is None:
            raise ValueError('resume needs initial_genomes')
        resumed = _resume_state(db_path, evo_seed, len(initial_genomes),
                                reproduction_error_rate, random_fitness_seed, generations)
    if resumed is not None:
        start, main_prng, fitness_prng, initial_genomes = resumed
        db_name = db_path
        print("{}: resuming after generation {}".format(os.path.basename(db_path), start - 1))
    else:
        db_name = make_sql_db(pop_num,
                              reproduction_error_rate,
                              build_error_rate,
                              generations,
                              grav,
                              db_path=db_path)
    io_dir = os.path.join(run_dir, 'io') + '/' if run_dir is not None else '../io/'   # NEW (2026-12-27)
    io_file = ''.join((make_io_file(pop_num,
                                    reproduction_error_rate,
                                    build_error_rate,
                                    grav,
                                    io_dir=io_dir),
                       '/'))
    if initial_genomes is None:
        initial_genomes = list()
        for i in range(agents):
            initial_genomes.append((i,
                                    grab_pop_genome(pop_num,
                                                    i)))
    else:
        initial_genomes = list(initial_genomes)
        agents = len(initial_genomes)
    for generation in tqdm(range(start, generations), desc=os.path.basename(db_name),
                           leave=False, initial=start, total=generations):
        agent_prng_seeds = main_prng.randint(0, 1000000, agents+1)
        random_fitness = (fitness_prng.random_sample(agents).tolist()
                          if fitness_prng is not None else None)
        wrap_run_one = partial(run_one,
                               seeds=agent_prng_seeds,
                               all_genomes=initial_genomes,
                               gen=generation,
                               build_er=build_error_rate,
                               repro_er=reproduction_error_rate,
                               db=db_name,
                               io_file=io_file,
                               grav=grav,
                               random_fitness=random_fitness)
        sim_pool = mp.Pool(mp.cpu_count())
        sim_pool.map(wrap_run_one, range(agents))
        sim_pool.close()
        sim_pool.join()
        fit_data, selection_genomes = grab_sim_selection_data(db_name,
                                                              generation)
        initial_genomes = selection.next_generation(selection_genomes,
                                                    fit_data,
                                                    reproduction_error_rate,
                                                    agent_prng_seeds[-1])
        del(selection_genomes)
        del(fit_data)
    if run_dir is not None:
        pickle_file = os.path.join(run_dir, 'prng_state.p')
    else:
        cond_str = 'prng_pop{}r{:04}b{:04}.p'.format(pop_num,
                                                     int(reproduction_error_rate *
                                                         10000),
                                                     int(build_error_rate * 10000))
        pickle_dir = '../data/prng_states/'
        if not os.path.isdir(pickle_dir):
            os.makedirs(pickle_dir)
        pickle_file = ''.join((pickle_dir, cond_str))
    with open(pickle_file, 'wb+') as pfw:
        pickle.dump(main_prng, pfw)
    return db_name


def run_generation_graphic(grav, somaline, agent_id, total_agents, agent_seed=None):
    """Replay one genome with graphics.

    agent_seed: the agent's recorded seed (agent_seed column of its database
    row / CSV export). It sets the CTRNN's neural noise, so the replay only
    matches the original evaluation when it's given. (Build errors are
    irrelevant here: the somaline genome already has them applied and the
    replay develops it with error rate 0.)
    """
    main_prng = RandomState(42)
    agent_prng_seed = (main_prng.randint(0, 1000000, total_agents+1))[agent_id]
    if agent_seed is None:
        print("WARNING: no agent_seed given -- the replay uses neural-noise seed 0 "
              "and will not reproduce the original run's noise.")
    else:
        agent_prng_seed = int(agent_seed)

    io_file = ''.join((make_io_file(total_agents,
                                    0, # 0 reproduction error
                                    0, # 0 build error
                                    grav,
                                    io_dir=os.path.join(REPO_DIR, 'io') + '/'),
                       '/'))        
    
    agent_prng = RandomState(agent_prng_seed)

    # creating the list of parts to use in the simulation
    # note: the develop functions are easiest for this currently because
    # even though the error rate is 0 for test runs, its the easiest way to create
    # a list of the appropriate parts
    proto_parts, genome_to_build = initiate.setup_agent(somaline, 0, agent_prng)
    parts_developed = develop.update_cycles(proto_parts)
    frame_selection = develop.select_frame_parts(parts_developed)
    ann_selection = develop.select_ann_parts(parts_developed,
                                             frame_selection)
    blueprints = blueprint.all_parts_to_send(parts_developed,
                                             frame_selection,
                                             ann_selection)
    export.export_all(blueprints[0], blueprints[1], blueprints[2],
                      blueprints[3], blueprints[4], blueprints[5],
                      blueprints[6], agent_id, io_file)
    
    fitness = simulate.run_simulation(io_file, agent_id, test=True, grav=grav,
                                      seed=agent_seed)
    return fitness
        


def export_db_to_csv(db_file, out_dir=None, last_generation_only=False,
                     extra_columns=None):
    """Export tables from a run's SQLite database to CSV files (one per table).

    NEW (2026-11-08) keyword arguments (defaults = the old behaviour: every table,
    written next to the database):
      out_dir: folder to write the CSVs into.
      last_generation_only: export only the final generation (the highest genN).
      extra_columns: dict of constant columns put in front of every row (e.g.
          run, gravity). When given, a `generation` column is added too.
    Returns the list of CSV files written.
    """
    con = sqlite3.connect(db_file)
    con.row_factory = sqlite3.Row
    cursor = con.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [t[0] for t in cursor.fetchall()]

    if not tables:
        print(f"No tables found in {db_file}")
        con.close()
        return []

    # NEW (2026-11-08): generation tables in numeric order; optionally only the last
    gen_tables = sorted((t for t in tables if t.startswith('gen') and t[3:].isdigit()),
                        key=lambda t: int(t[3:]))
    other_tables = [t for t in tables if t not in gen_tables]
    if last_generation_only:
        tables = gen_tables[-1:]
    else:
        tables = gen_tables + other_tables

    db_dir = out_dir if out_dir is not None else os.path.dirname(db_file)
    os.makedirs(db_dir, exist_ok=True)
    db_name = os.path.basename(db_file).replace('.db', '')

    written = []
    for table_name in tables:
        csv_file = os.path.join(db_dir, f"{db_name}_{table_name}.csv")

        cursor.execute(f"SELECT * FROM {table_name}")
        rows = cursor.fetchall()

        if rows:
            col_names = [description[0] for description in cursor.description]
            prefix = {}
            if extra_columns is not None:
                prefix = dict(extra_columns)
                if table_name in gen_tables:
                    prefix['generation'] = int(table_name[3:])
            with open(csv_file, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile,
                                        fieldnames=list(prefix) + col_names)
                writer.writeheader()
                for row in rows:
                    out = dict(prefix)
                    out.update(dict(row))
                    writer.writerow(out)
            print(f"Exported {table_name} -> {csv_file}")
            written.append(csv_file)
        else:
            print(f"{table_name} is empty, skipping CSV export")

    con.close()
    return written


# ---------------------------------------------------------------------------
# NEW (2026-11-08): multi-run experiments.
#
# An experiment = one condition (population size, error rates) run `runs` times
# with evolution at every gravity value, plus one extra random-fitness run (runs + 1
# in total). Loop order (2026-11-09): for each run, for each gravity -- so run k
# starts from the same population at every gravity, and each run has its own
# population. Finished (run, gravity) pairs are skipped on restart.
# Everything is derived from one master seed:
#   * each run has its own seed set, SeedSequence(master_seed, spawn_key=(k,)):
#     k = 1..runs for the evolved runs and k = RANDOM_RUN_KEY (0) for the
#     random-fitness run, so the random run is the same whatever `runs` is;
#   * each seed set gives (genome_seed, evo_seed, fitness_seed). genome_seed
#     makes the run's own initial genomes; evo_seed drives the per-generation
#     agent seeds and selection; fitness_seed draws the random run's fitnesses;
#   * all runs' initial genomes are generated when the experiment starts and
#     saved in initial_genomes.db.
# The same master seed under another gravity value gives the same genomes and
# seeds for each run number (a paired design).
#
# Folder layout (data/experiments/<experiment name>/):
#   config.json             all settings, switches and per-run seeds
#   initial_genomes.db      one table per run
#   run_01/ ... run_NN/     run_XX.db, run_XX_gen<last>.csv, prng_state.p
#   run_<NN+1>_random/      the random-fitness run, same contents
# By default only the final generation is exported to CSV. To export every
# generation later: `python AArunit.py export-all <experiment folder>`
# (or export_experiment_csvs()).
# ---------------------------------------------------------------------------
RANDOM_RUN_KEY = 0
GENOME_LENGTH = 18000
# inside this repository, whatever folder AArunit.py is started from (as in the legacy runit.py)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS_DIR = os.path.join(REPO_DIR, 'data', 'experiments')


def run_seed_set(master_seed, run_key):
    """(genome_seed, evo_seed, fitness_seed) for one run of an experiment."""
    seq = np.random.SeedSequence(entropy=int(master_seed), spawn_key=(int(run_key),))
    genome_seed, evo_seed, fitness_seed = (int(x) for x in seq.generate_state(3))
    return {'genome_seed': genome_seed, 'evo_seed': evo_seed,
            'fitness_seed': fitness_seed}


def generate_initial_genomes(genome_seed, agents, genome_length=GENOME_LENGTH):
    """A run's own starting population: list of (id, genome)."""
    prng = RandomState(genome_seed)
    return [(i, initiate.generate_genome(genome_length, prng))
            for i in range(agents)]


def save_initial_genomes(db_file, run_name, genomes):
    conn = sqlite3.connect(db_file)
    c = conn.cursor()
    c.execute('CREATE TABLE "{}" (id INT PRIMARY KEY, genome TEXT)'.format(run_name))
    c.executemany('INSERT INTO "{}" VALUES (?, ?)'.format(run_name), genomes)
    conn.commit()
    conn.close()


def experiment_name(agents, repro_er, build_er, grav, master_seed):
    return 'pop{}r{:04}b{:04}g{}_seed{}'.format(agents,
                                                int(round(repro_er * 10000)),
                                                int(round(build_er * 10000)),
                                                grav, master_seed)


# NEW (2026-11-09): settings that must match for an existing experiment folder to
# be reused (resumed) instead of starting a new _v2, _v3, ... folder.
CONFIG_MATCH_KEYS = ('master_seed', 'runs', 'gravity', 'generations', 'agents',
                     'genome_length', 'reproduction_error_rate', 'build_error_rate',
                     'switches', 'development_constants')


def _config_matches(path, config):
    try:
        with open(os.path.join(path, 'config.json')) as fr:
            old = json.load(fr)
    except (OSError, ValueError):
        return False
    # round-trip through JSON so tuples/floats compare the way they are stored
    new = json.loads(json.dumps(config))
    # NEW (2026-12-13): a switch added after an experiment was created is
    # missing from its config.json; treat it as its legacy (no-change) value so
    # the experiment still resumes.
    for section, legacy in LEGACY_SWITCH_VALUES.items():
        if isinstance(old.get(section), dict):
            for key, value in legacy.items():
                old[section].setdefault(key, value)
    # NEW (2026-12-14): PART_WIRE_DIRECTION only matters when PART_WIRES is on
    for cfg in (old, new):
        sw = cfg.get('switches')
        if isinstance(sw, dict) and str(sw.get('PART_WIRES', '0')) == '0':
            sw.pop('PART_WIRE_DIRECTION', None)
    return all(old.get(k) == new.get(k) for k in CONFIG_MATCH_KEYS)


# NEW (2026-12-13): legacy values of switches added after 2026-12-08 (see _config_matches)
LEGACY_SWITCH_VALUES = {
    'switches': {'OUTPUT_MAP': 'pi', 'RECIPROCAL_WIRING': '0', 'FITNESS_POINT': 'base',
                 'HILL_VMAX': '6.0', 'MUSCLE_STRENGTH_SCALE': '8.0', 'MUSCLED_FREE_JOINTS': '0',
                 'WIRING_MODE': 'rotation', 'PART_WIRES': '0', 'BUILT_ONLY_WIRING': '0',
                 'PART_WIRE_DIRECTION': 'alternate', 'TENDON': '0', 'JOINT_GAP_FRACTION': '0.12',
                 'FREE_RIGID_RULE': 'sign', 'FR_RIGID_THRESHOLD': '0.5', 'FR_PSEUDOCOUNT': '1.0',
                 'TENDON_STRAIN_MIN': '0.05', 'TENDON_STRAIN_MAX': '0.8', 'TENDON_STRAIN_MODE': 'fixed'},
    'development_constants': {'WIRE_OVERPRODUCTION': 1},
}


def make_experiment_dir(name, data_dir=EXPERIMENTS_DIR, config=None):
    """Returns (folder, reused) for one gravity condition of an experiment.

    NEW (2026-11-09): an existing folder whose config.json matches `config` on
    CONFIG_MATCH_KEYS is reused, so an interrupted experiment resumes where it
    stopped. Otherwise a new folder is created (name, name_v2, name_v3, ...)."""
    base = os.path.join(data_dir, name)
    path, version = base, 1
    while os.path.exists(path):
        if config is not None and _config_matches(path, config):
            return os.path.abspath(path), True
        version += 1
        path = '{}_v{}'.format(base, version)
    os.makedirs(path)
    return os.path.abspath(path), False


def _git_commit():
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        return out.stdout.strip() or None
    except Exception:
        return None


def experiment_plan(master_seed, runs):
    """The runs of an experiment: run_01..run_NN (evolved) + run_<NN+1>_random.
    Seeds depend only on the master seed and the run number, never on gravity,
    so run k starts from the same population at every gravity."""
    plan = []
    for k in range(1, runs + 1):
        plan.append({'name': 'run_{:02d}'.format(k), 'type': 'evolved',
                     'run_key': k, **run_seed_set(master_seed, k)})
    plan.append({'name': 'run_{:02d}_random'.format(runs + 1), 'type': 'random',
                 'run_key': RANDOM_RUN_KEY,
                 **run_seed_set(master_seed, RANDOM_RUN_KEY)})
    return plan


def prepare_experiment(master_seed, runs, grav, generations, agents=60,
                       repro_er=0.0005, build_er=0.0, export_all_generations=False,
                       data_dir=EXPERIMENTS_DIR):
    """NEW (2026-11-09): creates (or reopens, to resume) the folder for one gravity
    condition: config.json and every run's initial genomes. Returns
    (folder, config, plan)."""
    plan = experiment_plan(master_seed, runs)
    config = {
        'experiment': None,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'git_commit': _git_commit(),
        'master_seed': master_seed,
        'runs': runs,
        'total_runs': runs + 1,
        'gravity': grav,
        'generations': generations,
        'agents': agents,
        'genome_length': GENOME_LENGTH,
        'reproduction_error_rate': repro_er,
        'build_error_rate': build_er,
        'random_run': ('final run: robots are developed but not simulated; '
                       'viable robots get fitness ~ U[0,1) from fitness_seed, '
                       'robots that fail to develop get 0'),
        'csv_export': 'all generations' if export_all_generations else 'final generation only',
        'switches': {k: os.environ.get(k) for k in EXPERIMENT_SWITCHES},
        'development_constants': {
            'TROPHIC_WIRING': develop.TROPHIC_WIRING,
            'WIRE_OVERPRODUCTION': getattr(develop, 'WIRE_OVERPRODUCTION', 1),  # NEW (2026-12-13)
            'MUSCLED_FREE_JOINTS': getattr(subpart, 'MUSCLED_FREE_JOINTS', None),
            'STRENGTH_MIN': getattr(subpart, 'STRENGTH_MIN', None),
            'STRENGTH_MAX': getattr(subpart, 'STRENGTH_MAX', None),
            'JOINT_MOUNT_INHIBITION': getattr(subpart, 'JOINT_MOUNT_INHIBITION', None),
            'JOINT_MOUNT_EXCLUSION_RAD': getattr(subpart, 'JOINT_MOUNT_EXCLUSION_RAD', None),
        },
        'run_plan': plan,
    }
    exp_dir, reused = make_experiment_dir(
        experiment_name(agents, repro_er, build_er, grav, master_seed), data_dir, config)
    if reused:
        with open(os.path.join(exp_dir, 'config.json')) as fr:
            config = json.load(fr)       # keep the original creation record
        print("Resuming experiment folder:", exp_dir)
        return exp_dir, config, config['run_plan']

    config['experiment'] = os.path.basename(exp_dir)
    # every run's initial genomes are generated up front from the master seed
    genomes_db = os.path.join(exp_dir, 'initial_genomes.db')
    for run in tqdm(plan, desc='Generating initial genomes (g={})'.format(grav)):
        save_initial_genomes(genomes_db, run['name'],
                             generate_initial_genomes(run['genome_seed'], agents))
    with open(os.path.join(exp_dir, 'config.json'), 'w') as fw:
        json.dump(config, fw, indent=2)
    print("Experiment folder:", exp_dir)
    return exp_dir, config, plan


def load_initial_genomes(genomes_db, run_name):
    conn = sqlite3.connect(genomes_db)
    rows = conn.execute('SELECT id, genome FROM "{}" ORDER BY id'.format(run_name)).fetchall()
    conn.close()
    return [(int(i), g) for i, g in rows]


def complete_generations(db, agents):
    """NEW (2026-12-27): the generations of a run database that hold all `agents`
    robots, in order from 0 (stops at the first incomplete one)."""
    conn = sqlite3.connect(db)
    done = []
    for g in range(100000):
        try:
            n = conn.execute('SELECT count(*) FROM gen{}'.format(g)).fetchone()[0]
        except sqlite3.OperationalError:
            break
        if n < agents:
            break
        done.append(g)
    conn.close()
    return done


def _rebuild_after(db, evo_seed, agents, last, repro_er, random_fitness_seed=None):
    """NEW (2026-12-27): the run's state after generation `last`, rebuilt exactly as
    run_generations reaches it: its own stream RandomState(evo_seed) advanced by the
    last+1 per-generation seed draws (and the random-fitness stream by last+1 draws),
    and the next population selected from generation `last`'s stored fitnesses and
    germline genomes with that generation's selection seed (its last seed draw).
    Returns (main_prng, fitness_prng, genomes for generation last+1)."""
    main_prng = RandomState(evo_seed)
    fitness_prng = RandomState(random_fitness_seed) if random_fitness_seed is not None else None
    seeds = None
    for _ in range(last + 1):
        seeds = main_prng.randint(0, 1000000, agents + 1)
        if fitness_prng is not None:
            fitness_prng.random_sample(agents)
    fit_data, selection_genomes = grab_sim_selection_data(db, last)
    genomes = selection.next_generation(selection_genomes, fit_data, repro_er, seeds[-1])
    return main_prng, fitness_prng, genomes


def _germlines(db, gen):
    conn = sqlite3.connect(db)
    rows = conn.execute('SELECT germline_genes FROM gen{}'.format(gen)).fetchall()
    conn.close()
    return sorted(r[0] for r in rows)


def _resume_state(db, evo_seed, agents, repro_er, random_fitness_seed, generations):
    """NEW (2026-12-27): (start generation, main_prng, fitness_prng, genomes) to
    continue an interrupted run from its database, or None if it can't be resumed
    safely (no complete generation, or the stored generations don't match what this
    code rebuilds, e.g. a database from different code or settings). Before
    resuming it checks the last complete generation L: for L >= 1 the germlines
    rebuilt from L-1 must equal the stored ones. Rows of any later, partial
    generation are deleted."""
    done = complete_generations(db, agents)
    if not done:
        return None
    last = done[-1]
    if last >= 1:
        _, _, check = _rebuild_after(db, evo_seed, agents, last - 1, repro_er, random_fitness_seed)
        if sorted(g[1] for g in check) != _germlines(db, last):
            print("{}: stored generation {} doesn't match a rebuild; not resuming".format(
                os.path.basename(db), last))
            return None
    conn = sqlite3.connect(db)
    for g in range(last + 1, generations):
        try:
            conn.execute('DELETE FROM gen{}'.format(g))
        except sqlite3.OperationalError:
            pass
    # NEW (2026-12-28): and the partial generation's `robots` rows (the table is created if missing,
    # so a database from before 2026-12-28 gains it)
    conn.execute(ROBOT_TABLE_SQL)
    conn.execute('DELETE FROM robots WHERE gen > ?', (last,))
    conn.commit()
    conn.close()
    main_prng, fitness_prng, genomes = _rebuild_after(db, evo_seed, agents, last, repro_er,
                                                      random_fitness_seed)
    return last + 1, main_prng, fitness_prng, genomes


def evolve_run(exp_dir, config, run, export_all_generations=False, resume=True):
    """NEW (2026-11-09): evolves one run of one gravity condition, unless it is
    already finished. A run is finished when its prng_state.p exists (written at
    the end of run_generations); if only the CSV is missing it is re-exported.
    NEW (2026-12-27) resume=True (default): a database left by an interrupted run
    is continued after its last complete generation (identical to an uninterrupted
    run; see _resume_state). It is renamed *.incomplete-<time> and the run starts
    again from generation 0 only if it can't be resumed, or with resume=False
    (the old behaviour)."""
    run_dir = os.path.join(exp_dir, run['name'])
    db_path = os.path.join(run_dir, run['name'] + '.db')
    csv_kwargs = dict(out_dir=run_dir, last_generation_only=not export_all_generations,
                      extra_columns=_csv_metadata(config, run))
    if os.path.isfile(os.path.join(run_dir, 'prng_state.p')) and os.path.isfile(db_path):
        if not any(f.endswith('.csv') for f in os.listdir(run_dir)):
            export_db_to_csv(db_path, **csv_kwargs)
        print("{} at gravity {}: already finished, skipping".format(run['name'], config['gravity']))
        return db_path
    can_resume = False
    if resume and os.path.isfile(db_path):
        n_agents = len(load_initial_genomes(os.path.join(exp_dir, 'initial_genomes.db'), run['name']))
        can_resume = _resume_state(db_path, run['evo_seed'], n_agents, config['reproduction_error_rate'],
                                   run['fitness_seed'] if run['type'] == 'random' else None,
                                   config['generations']) is not None
    if os.path.isfile(db_path) and not can_resume:
        aside = db_path + '.incomplete-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        os.rename(db_path, aside)
        print("{} at gravity {}: unfinished database moved to {}".format(
            run['name'], config['gravity'], os.path.basename(aside)))
    os.makedirs(run_dir, exist_ok=True)
    print("\n{} ({}), gravity {}".format(run['name'], run['type'], config['gravity']))
    db_file = run_generations(
        config['reproduction_error_rate'], config['build_error_rate'], config['agents'],
        grav=config['gravity'], generations=config['generations'], agents=config['agents'],
        initial_genomes=load_initial_genomes(os.path.join(exp_dir, 'initial_genomes.db'),
                                             run['name']),
        evo_seed=run['evo_seed'], db_path=db_path,
        random_fitness_seed=(run['fitness_seed'] if run['type'] == 'random' else None),
        run_dir=run_dir, resume=can_resume)
    export_db_to_csv(db_file, **csv_kwargs)
    return db_file


def run_experiments(master_seed, runs, gravity_values, generations, agents=60,
                    repro_er=0.0005, build_er=0.0, export_all_generations=False,
                    data_dir=EXPERIMENTS_DIR):
    """NEW (2026-11-09): the run loop is OUTSIDE the gravity loop:

        for run k in 1..runs:
            for each gravity:  evolve run k from its own starting population
        for each gravity:      the random-fitness run

    Run k starts from the same population (and uses the same per-generation
    seeds) at every gravity, and every run has its own population. Each gravity
    keeps its own folder (../data/experiments/<condition>g<gravity>_seed<master>/
    with run_XX/ subfolders). Finished (run, gravity) pairs are skipped, so the
    experiment can be stopped and restarted. Returns the gravity folders."""
    exps = {g: prepare_experiment(master_seed, runs, g, generations, agents, repro_er,
                                  build_er, export_all_generations, data_dir)
            for g in gravity_values}
    for k in range(runs):
        for g in gravity_values:
            exp_dir, config, plan = exps[g]
            evolve_run(exp_dir, config, plan[k], export_all_generations)
    # the random-fitness run is gravity-independent (no physics) and takes minutes
    for g in gravity_values:
        exp_dir, config, plan = exps[g]
        evolve_run(exp_dir, config, plan[-1], export_all_generations)
    return [exps[g][0] for g in gravity_values]


def run_experiment(master_seed, runs, grav, generations, agents=60,
                   repro_er=0.0005, build_er=0.0, export_all_generations=False,
                   data_dir=EXPERIMENTS_DIR):
    """One gravity condition (`runs` evolved runs + 1 random-fitness run);
    returns its folder. Kept for compatibility; see run_experiments."""
    return run_experiments(master_seed, runs, [grav], generations, agents, repro_er,
                           build_er, export_all_generations, data_dir)[0]


def _csv_metadata(config, run):
    return {'experiment': config['experiment'], 'run': run['name'],
            'run_type': run['type'], 'gravity': config['gravity'],
            'master_seed': config['master_seed']}


def export_experiment_csvs(experiment_dir, all_generations=True):
    """Re-exports the CSVs of every run in an experiment folder (by default all
    generations, as the old export did)."""
    with open(os.path.join(experiment_dir, 'config.json')) as fr:
        config = json.load(fr)
    for run in config['run_plan']:
        run_dir = os.path.join(experiment_dir, run['name'])
        db_file = os.path.join(run_dir, run['name'] + '.db')
        if not os.path.isfile(db_file):
            print("Missing", db_file)
            continue
        export_db_to_csv(db_file, out_dir=run_dir,
                         last_generation_only=not all_generations,
                         extra_columns=_csv_metadata(config, run))


# columns of the motors-off replay CSVs (motors_off/run_XX.csv), and those added to the final-generation CSVs
REPLAY_COLUMNS = ('run', 'gravity', 'generation', 'sim_num', 'simulated', 'n_joints', 'n_motor_joints',
                  'recorded_fitness', 'motors_on', 'motors_off', 'motors_on_status', 'motors_off_status')
MOTOR_CSV_COLUMNS = ('motors_on', 'motors_off')


def replay_robot(robot, io_file, grav):
    # simulates one robot with motors on, then off; robot = (sim_num, recorded fitness, somaline genome, agent_seed)
    # the somaline genome already includes build errors, so it is developed with error rate 0
    # agent_seed gives both replays the original neural noise
    sim_num, recorded, genome, agent_seed = robot
    result = {'sim_num': sim_num, 'simulated': 0, 'n_joints': 0, 'n_motor_joints': 0,
              'recorded_fitness': recorded, 'motors_on': 0.0, 'motors_off': 0.0}
    proto_parts, _ = initiate.setup_agent(genome, 0, RandomState(0))
    parts_developed = develop.update_cycles(proto_parts)
    frame_selection = develop.select_frame_parts(parts_developed)
    if any([i == [] for i in frame_selection]):
        return result
    ann_selection = develop.select_ann_parts(parts_developed, frame_selection)
    if any([i == [] for i in ann_selection]):
        return result
    blueprints = blueprint.all_parts_to_send(parts_developed, frame_selection, ann_selection)
    joints = blueprints[1]
    result.update(simulated=1, n_joints=len(joints),
                  n_motor_joints=sum(1 for j in joints if j.motor))
    record_file = os.path.join(io_file, 'sim_{}_robot.json'.format(sim_num))
    for condition in ('motors_on', 'motors_off'):
        if condition == 'motors_off':
            blueprints[1] = [j._replace(motor=False) for j in joints]
        if os.path.isfile(record_file):
            os.remove(record_file)
        export.export_all(*blueprints, sim_num, io_file)
        result[condition] = simulate.run_simulation(io_file, sim_num, grav=grav, seed=agent_seed)
        try:
            with open(record_file) as fr:
                result[condition + '_status'] = json.load(fr)['status']
        except (OSError, ValueError):
            result[condition + '_status'] = 'no_record'
    return result


def _write_csv(path, columns, rows):
    # written under a temporary name first, so an interrupted write never looks finished
    with open(path + '.tmp', 'w', newline='') as fw:
        writer = csv.DictWriter(fw, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(path + '.tmp', path)


def _summarise_replay(run_name, gravity, rows):
    # averages one run's robots (robots that failed to develop are left out)
    sim = [r for r in rows if int(r['simulated'])]
    recorded, on, off = (np.array([float(r[k]) for r in sim])
                         for k in ('recorded_fitness', 'motors_on', 'motors_off'))
    n = len(sim)
    return {'run': run_name, 'gravity': gravity, 'robots_simulated': n,
            'recorded_mean': recorded.mean() if n else 0.0,
            'motors_on_mean': on.mean() if n else 0.0,
            'motors_off_mean': off.mean() if n else 0.0,
            'robots_unchanged': int(np.isclose(on, off, rtol=1e-6).sum()),
            'robots_matching_record': int(np.isclose(on, recorded, rtol=1e-6).sum()),
            'motors_off_not_ok': sum(r['motors_off_status'] != 'ok' for r in sim)}


def motors_off_replay(experiment_dirs):
    # replays each evolved run's final generation with motors on and off (same robots: no selection or mutation)
    # writes run_XX.csv (one row per robot) and summary.csv (one row per run) to <experiment>/motors_off/
    print("\nMotors-off replay of each final generation")
    with mp.Pool(mp.cpu_count()) as pool:
        for exp_dir in experiment_dirs:
            with open(os.path.join(exp_dir, 'config.json')) as fr:
                config = json.load(fr)
            gravity, last = config['gravity'], config['generations'] - 1
            out_dir = os.path.join(exp_dir, 'motors_off')
            os.makedirs(out_dir, exist_ok=True)
            summary = []
            for run in config['run_plan']:
                if run['type'] != 'evolved':
                    continue   # the random-fitness run was never simulated
                run_csv = os.path.join(out_dir, run['name'] + '.csv')
                if os.path.isfile(run_csv):
                    with open(run_csv, newline='') as fr:
                        rows = list(csv.DictReader(fr))
                else:
                    conn = sqlite3.connect(os.path.join(exp_dir, run['name'], run['name'] + '.db'))
                    robots = conn.execute('SELECT sim_num, fitness, somaline_genes, agent_seed FROM gen{} '
                                          'ORDER BY sim_num'.format(last)).fetchall()
                    conn.close()
                    with tempfile.TemporaryDirectory() as tmp:
                        rows = pool.map(partial(replay_robot, io_file=tmp + '/', grav=gravity), robots)
                    rows = [dict(row, run=run['name'], gravity=gravity, generation=last) for row in rows]
                    _write_csv(run_csv, REPLAY_COLUMNS, rows)
                summary.append(_summarise_replay(run['name'], gravity, rows))
            _write_csv(os.path.join(out_dir, 'summary.csv'), list(summary[0]), summary)
            _add_motor_columns(exp_dir, config)
            _print_replay(gravity, summary, out_dir)


def _add_motor_columns(exp_dir, config):
    # adds MOTOR_CSV_COLUMNS to each run's final-generation CSV (replacing them if already there)
    # left blank for robots that were never simulated, including the whole random-fitness run
    last = config['generations'] - 1
    for run in config['run_plan']:
        gen_csv = os.path.join(exp_dir, run['name'], '{}_gen{}.csv'.format(run['name'], last))
        if not os.path.isfile(gen_csv):
            print("  missing, motors-off columns not added:", gen_csv)
            continue
        replayed = {}
        if run['type'] == 'evolved':
            with open(os.path.join(exp_dir, 'motors_off', run['name'] + '.csv'), newline='') as fr:
                replayed = {row['sim_num']: row for row in csv.DictReader(fr)}
        with open(gen_csv, newline='') as fr:
            reader = csv.DictReader(fr)
            columns = [c for c in reader.fieldnames if c not in MOTOR_CSV_COLUMNS]
            rows = [{c: row[c] for c in columns} for row in reader]
        for row in rows:
            row.update(dict.fromkeys(MOTOR_CSV_COLUMNS, ''))
            if run['type'] == 'evolved':
                robot = replayed[row['sim_num']]
                if int(robot['simulated']):
                    row.update(motors_on=robot['motors_on'], motors_off=robot['motors_off'])
        _write_csv(gen_csv, columns + list(MOTOR_CSV_COLUMNS), rows)


def _restore_motor_columns(experiment_dir):
    # an export rewrites the final-generation CSVs, so put any saved motors-off columns back
    if os.path.isfile(os.path.join(experiment_dir, 'motors_off', 'summary.csv')):
        with open(os.path.join(experiment_dir, 'config.json')) as fr:
            _add_motor_columns(experiment_dir, json.load(fr))


def _print_replay(gravity, summary, out_dir):
    # prints the comparison for one gravity
    total = {k: sum(s[k] for s in summary) for k in ('robots_simulated', 'robots_unchanged',
                                                     'robots_matching_record', 'motors_off_not_ok')}
    print("\nGravity {}: mean fitness {:.2f} with motors on, {:.2f} with motors off".format(
        gravity, np.mean([s['motors_on_mean'] for s in summary]),
        np.mean([s['motors_off_mean'] for s in summary])))
    print("  same score either way: {} of {} robots".format(
        total['robots_unchanged'], total['robots_simulated']))
    if total['motors_off_not_ok']:
        print("  not scored normally with motors off (fitness 0; see motors_off_status): {} robots".format(
            total['motors_off_not_ok']))
    if total['robots_matching_record'] < total['robots_simulated']:
        print("  WARNING: only {} of {} motors-on replays match the recorded fitness; were the settings "
              "or code changed since the run?".format(
                  total['robots_matching_record'], total['robots_simulated']))
    print("  results:", out_dir)


def parse_args():
    # the same options and defaults as the legacy runit.py
    p = argparse.ArgumentParser(description='Run a PyBullet EvoDevo experiment (headless).')
    p.add_argument('experiment', nargs='?', default='gravity',
                   choices=['gravity', 'error-rate', 'export-all', 'replay'],
                   help='replay: show the robot in multi_evodevo/test.txt with graphics')
    p.add_argument('folder', nargs='?', help='export-all: the experiment folder')
    p.add_argument('--runs', type=int, default=10, help='evolved runs per condition')
    p.add_argument('--generations', type=int, default=150)
    p.add_argument('--agents', type=int, default=60)
    p.add_argument('--gravity', type=int, nargs='+', default=None,
                   help='default: -4 -7 -10 -13 -16 (error-rate and replay: -10)')
    p.add_argument('--repro-error', type=float, nargs='+', default=[0.0005],
                   help='reproduction error rate; list several for error-rate')
    p.add_argument('--build-error', type=float, nargs='+', default=[0.0005],
                   help='build error rate; list several for error-rate')
    p.add_argument('--seed', type=int, default=3, help='master seed')
    p.add_argument('--export-all-generations', action='store_true',
                   help='CSV for every generation, not just the last')
    p.add_argument('--skip-motors-off', action='store_true',
                   help="don't replay the final generations with motors off at the end")
    args = p.parse_args()
    if args.experiment == 'export-all' and not args.folder:
        p.error('export-all needs an experiment folder')
    if args.experiment == 'gravity' and len(args.repro_error) + len(args.build_error) > 2:
        p.error('use error-rate to test several error rates')
    return args


def replay_test_robot(gravity, agents):
    # shows the robot in multi_evodevo/test.txt with graphics
    # line 1: its somaline genome; line 2 (optional): its agent_seed from the same row (a bare
    # integer, or "agent_seed=<n>"), needed to reproduce its neural noise exactly
    with open(os.path.join(REPO_DIR, 'multi_evodevo', 'test.txt')) as fr:
        lines = [line.strip() for line in fr if line.strip()]
    seed = int(lines[1].split('=')[-1].split(':')[-1].strip()) if len(lines) > 1 else None
    fitness = run_generation_graphic(gravity, lines[0], 0, agents, agent_seed=seed)
    print("\nAgent fitness =", fitness)


@do_cprofile
def main():
    args = parse_args()
    if args.experiment == 'export-all':
        export_experiment_csvs(args.folder, all_generations=True)
        _restore_motor_columns(args.folder)
        return 0
    if args.experiment == 'replay':
        replay_test_robot(args.gravity[0] if args.gravity else -10, args.agents)
        return 0
    gravity = args.gravity or ([-10] if args.experiment == 'error-rate'
                               else [-4, -7, -10, -13, -16])
    experiment_dirs = []
    for repro_er in args.repro_error:
        for build_er in args.build_error:
            experiment_dirs += run_experiments(
                args.seed, args.runs, gravity, args.generations,
                agents=args.agents, repro_er=repro_er, build_er=build_er,
                export_all_generations=args.export_all_generations)
    if not args.skip_motors_off:
        motors_off_replay(experiment_dirs)
    return 0


if __name__ == '__main__':
    mp.freeze_support()
    main()
