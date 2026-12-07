"""runit --- a module that integrates the other code into an
experimental run with data collection.

Author: Joshua Hawthorne-Madell
"""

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
import sys
import json
import math
import datetime
import subprocess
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
    # development (multi_evodevo/develop.py)
    'TROPHIC_WIRING': '1',
}
for _key, _value in EXPERIMENT_SWITCHES.items():
    os.environ.setdefault(_key, _value)

import part
import initiate
import develop
import blueprint
import export
import simulate
import selection
import subpart  # NEW (2026-11-08): development constants for config.json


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
    conn.commit()
    conn.close()
    return the_file


def write_to_sql_table(db, generation, data):
    conn = sqlite3.connect(db)
    c = conn.cursor()
    s = '''INSERT INTO gen{} VALUES (?, ?, ?, ?, ?, ?, ?, ?)'''.format(generation)
    c.execute(s, data)
    conn.commit()
    conn.close()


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
        return write_to_sql_table(db, gen, abort_data)
    ann_selection = develop.select_ann_parts(parts_developed,
                                             frame_selection)
    if any([i == [] for i in ann_selection]):
        return write_to_sql_table(db, gen, abort_data)
    blueprints = blueprint.all_parts_to_send(parts_developed,
                                             frame_selection,
                                             ann_selection)
    if random_fitness is not None:
        # NEW (2026-11-08): random-fitness run -- no physics, pre-drawn fitness
        fitness = float(random_fitness[sim_num])
    else:
        export.export_all(blueprints[0], blueprints[1], blueprints[2],
                          blueprints[3], blueprints[4], blueprints[5],
                          blueprints[6], sim_num, io_file)
        fitness = simulate.run_simulation(io_file, sim_num, grav=grav, seed=agent_seed)
    data = (sim_num,
            parent,
            fitness,
            repro_er,
            build_er,
            genome,
            genome_to_build,
            agent_seed)
    return write_to_sql_table(db, gen, data)


def run_generations(reproduction_error_rate, build_error_rate,
                    pop_num, grav=-9.81, generations=100, agents=60,
                    initial_genomes=None, evo_seed=42, db_path=None,
                    random_fitness_seed=None, run_dir=None):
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
      run_dir: if given, the final PRNG state is pickled there.
    """
    main_prng = RandomState(evo_seed)
    fitness_prng = (RandomState(random_fitness_seed)
                    if random_fitness_seed is not None else None)

    db_name = make_sql_db(pop_num,
                          reproduction_error_rate,
                          build_error_rate,
                          generations,
                          grav,
                          db_path=db_path)
    io_file = ''.join((make_io_file(pop_num,
                                    reproduction_error_rate,
                                    build_error_rate,
                                    grav),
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
    for generation in tqdm(range(generations), desc=os.path.basename(db_name),
                           leave=False):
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
                                    grav),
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
# Folder layout (../data/experiments/<experiment name>/):
#   config.json             all settings, switches and per-run seeds
#   initial_genomes.db      one table per run
#   run_01/ ... run_NN/     run_XX.db, run_XX_gen<last>.csv, prng_state.p
#   run_<NN+1>_random/      the random-fitness run, same contents
# By default only the final generation is exported to CSV. To export every
# generation later: `python runit.py export-all <experiment folder>`
# (or export_experiment_csvs()).
# ---------------------------------------------------------------------------
RANDOM_RUN_KEY = 0
GENOME_LENGTH = 18000
EXPERIMENTS_DIR = '../data/experiments/'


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
    return all(old.get(k) == new.get(k) for k in CONFIG_MATCH_KEYS)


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


def evolve_run(exp_dir, config, run, export_all_generations=False):
    """NEW (2026-11-09): evolves one run of one gravity condition, unless it is
    already finished. A run is finished when its prng_state.p exists (written at
    the end of run_generations); if only the CSV is missing it is re-exported.
    A database left by an interrupted run is renamed *.incomplete-<time> and the
    run starts again from generation 0."""
    run_dir = os.path.join(exp_dir, run['name'])
    db_path = os.path.join(run_dir, run['name'] + '.db')
    csv_kwargs = dict(out_dir=run_dir, last_generation_only=not export_all_generations,
                      extra_columns=_csv_metadata(config, run))
    if os.path.isfile(os.path.join(run_dir, 'prng_state.p')) and os.path.isfile(db_path):
        if not any(f.endswith('.csv') for f in os.listdir(run_dir)):
            export_db_to_csv(db_path, **csv_kwargs)
        print("{} at gravity {}: already finished, skipping".format(run['name'], config['gravity']))
        return db_path
    if os.path.isfile(db_path):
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
        run_dir=run_dir)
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


@do_cprofile
def main():
    # Ensure required directories exist
    data_dir = '../data/'
    io_dir = '../io/'

    # NEW (2026-11-08): experiment-level settings
    #   MASTER_SEED: every run's genomes, evolution seeds and the random run's
    #       fitnesses derive from it
    #   NUM_RUNS: evolved runs per condition; the experiment runs NUM_RUNS + 1
    #       times (the last is the random-fitness run)
    #   EXPORT_ALL_GENERATIONS: False = export only the final generation to CSV
    MASTER_SEED = 42
    NUM_RUNS = 10
    EXPORT_ALL_GENERATIONS = False

    thing_to_test = "1"#str(input("What type of experiment do you want to run? (Select one of the following)\n1. Gravi=[]ty\n2. Error Rate\n3. Test simulation with graphics (note: from an existing experiment)\n4. Export all generations of an existing experiment to CSV)\n")).lower()

    if thing_to_test == "1" or thing_to_test == "2":
        if not os.path.isdir(data_dir):
            os.makedirs(data_dir)
            print(f"✓ Created directory: {data_dir}")
        if not os.path.isdir(io_dir):
            os.makedirs(io_dir)
            print(f"✓ Created directory: {io_dir}")

        pop_num = 60#int(input("What population should be run? "))
        gen_num = 150#int(input("How many generations should be run? "))
        #num_trials = int(input("How many independent trials (reps) per condition? "))
    

    if thing_to_test == "1":
        rep_er = 0.0005#float(input(
            #"What reproduction error condition? "))
        build_er = 0.0005#float(input(
            #"What build error condition? "))
        # NEW (2026-11-08): each gravity value has its own folder holding NUM_RUNS
        # evolved runs + 1 random-fitness run, each in its own subfolder with CSVs
        gravity_values = [-4, -7, -10, -13, -16]
        # NEW (2026-11-09): runs loop outside the gravity loop (run_experiments);
        # finished (run, gravity) pairs are skipped, so a stopped experiment resumes
        run_experiments(MASTER_SEED, NUM_RUNS, gravity_values, gen_num, agents=pop_num,
                        repro_er=rep_er, build_er=build_er,
                        export_all_generations=EXPORT_ALL_GENERATIONS)
        return 0


    elif thing_to_test == "2":
        rep_cond_start = int(input(
            "Start with which reproduction error condition? "))
        build_cond_start = int(input(
            "Start with which build error condition? "))
        rep_cond_end = int(input(
            "End with which reproduction error condition? "))
        build_cond_end = int(input(
            "End with which build error condition? "))
        for rep_er_cond in range(rep_cond_start, rep_cond_end+1, 5):
            rep_er = rep_er_cond / 10000.
            for build_er_cond in range(build_cond_start, build_cond_end+1, 5):
                build_er = build_er_cond / 10000.
                print("Start condition ", [rep_er, build_er])
                # NEW (2026-11-08): one multi-run experiment per condition
                run_experiment(MASTER_SEED, NUM_RUNS, -10, gen_num, agents=pop_num,
                               repro_er=rep_er, build_er=build_er,
                               export_all_generations=EXPORT_ALL_GENERATIONS)
        return 0


    elif thing_to_test == "3":
        #str(input("Please ensure that the test file has the somaline gene code copied and pasted in."))

        # line 1: the agent's somaline genome; line 2 (optional): its
        # agent_seed from the same database/CSV row (a bare integer, or
        # "agent_seed=<n>"), needed to reproduce its neural noise exactly
        with open("../EVODEVO-MODELING/multi_evodevo/test.txt", "r") as file:
            test_lines = [line.strip() for line in file if line.strip()]
        somaline_genes = test_lines[0]
        replay_seed = None
        if len(test_lines) > 1:
            replay_seed = int(test_lines[1].split('=')[-1].split(':')[-1].strip())

        grav_val = -10#int(input(
            #"What was the gravity condition? "))
        num = 0#int(input(
            #"Input the agent index (ex: 0 is the first agent). "))
        total = 60#int(input(
            #"Input the total number of agents during that trial. "))
        fitness = run_generation_graphic(grav_val, somaline_genes, num, total,
                                         agent_seed=replay_seed)
        print("")
        print("="*70)
        print(f"Agent fitness = {fitness}")
        print("="*70)
        print("")
        return 0


    elif thing_to_test == "4":
        # NEW (2026-11-08): export every generation of an existing experiment
        experiment_dir = input("Experiment folder (e.g. ../data/experiments/<name>): ").strip()
        export_experiment_csvs(experiment_dir, all_generations=True)
        return 0


    else:
        return "Error. Stopping experiment"


# Script to run 1 population through all conditions, serially
if __name__ == '__main__':
    # for some reason mutliprocessing was failing without freeze support :/
    mp.freeze_support() 
    # NEW (2026-11-08): `python runit.py export-all <experiment folder>` exports
    # every generation of an existing experiment to CSV without running anything
    if len(sys.argv) == 3 and sys.argv[1] == 'export-all':
        export_experiment_csvs(sys.argv[2], all_generations=True)
    else:
        main()