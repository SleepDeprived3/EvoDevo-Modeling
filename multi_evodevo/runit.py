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
from numpy.random import RandomState
import cProfile
import argparse
import datetime
import json
import subprocess
import tempfile

import numpy as np
from tqdm import tqdm

import part
import initiate
import develop
import blueprint
import export
import simulate
import selection

# experiment constants
RANDOM_RUN_KEY = 0
GENOME_LENGTH = 18000
EXPERIMENTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'experiments')
SIMULATOR = 'legacy C++ (Bullet 2.82, headless)'
# settings used to resume runs
CONFIG_MATCH_KEYS = ('master_seed', 'runs', 'gravity', 'generations', 'agents',
                     'genome_length', 'reproduction_error_rate', 'build_error_rate',
                     'simulator')
# parts of each developed robot, counted as in the PyBullet version's `robots` table
PART_COLUMNS = ('n_bodies', 'n_sensors', 'n_neurons', 'n_wires')
ROBOT_TABLE_SQL = ('CREATE TABLE IF NOT EXISTS robots (gen INT, sim_num INT, status TEXT, fitness REAL, '
                   + ', '.join(c + ' INT' for c in PART_COLUMNS) + ', PRIMARY KEY (gen, sim_num))')
# columns of the motors-off replay CSVs
REPLAY_COLUMNS = ('run', 'gravity', 'generation', 'sim_num', 'simulated', 'n_joints',
                  'n_motor_joints', 'recorded_fitness', 'motors_on', 'motors_off')
# motors-off columns added to the final-generation CSVs
MOTOR_CSV_COLUMNS = ('motors_on', 'motors_off')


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
    if not os.path.isdir(io_file):
        os.makedirs(io_file)
    return io_file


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
        # explicit database path (one per run of an experiment)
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
        # agent_seed: the robot's own seed (drives its build errors)
        s = '''CREATE TABLE gen{} (sim_num INT PRIMARY KEY,
        parent INT, fitness REAL, reproduction_error_rate REAL,
        buidling_error_rate REAL, germline_genes TEXT,
        somaline_genes TEXT, agent_seed INT)'''.format(i)
        c.execute(s)
    c.execute(ROBOT_TABLE_SQL)
    conn.commit()
    conn.close()
    return the_file


def part_counts(blueprints):
    # bodies, sensors, neurons and wires of a developed robot
    # a wire is a non-zero connection in the finished network (parallel wires are one connection)
    bodies, sensors, s2n, n2n, s2j, n2j = (blueprints[i] for i in (0, 2, 3, 4, 5, 6))
    wires = sum(1 for matrix in (s2n, n2n, s2j, n2j) for row in matrix for w in row if w != 0)
    return len(bodies), len(sensors), len(n2n), wires


def write_robot_rows(c, rows):
    # rows of (gen, sim_num, status, fitness, *part_counts)
    c.execute(ROBOT_TABLE_SQL)
    c.executemany('INSERT OR REPLACE INTO robots VALUES ({})'.format(
        ', '.join('?' * (4 + len(PART_COLUMNS)))), rows)


def write_to_sql_table(db, generation, data, status, counts=(None,) * len(PART_COLUMNS)):
    # writes one robot to its generation's table and to the robots table
    conn = sqlite3.connect(db, timeout=60)
    c = conn.cursor()
    s = '''INSERT INTO gen{} VALUES (?, ?, ?, ?, ?, ?, ?, ?)'''.format(generation)
    c.execute(s, data)
    write_robot_rows(c, [(generation, data[0], status, data[2], *counts)])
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


# Run and view one agent
def test_one_agent(pop, gen, build_er, repro_er, version, agent):
    db = '../data/pop{}r{:04}b{:04}.db'.format(pop,
                                               int(repro_er * 10000),
                                               int(build_er * 10000))
    if version != 0:
        index = db.find('.db')
        insert = ''.join((' (', str(version), ')'))
        db = ''.join((db[:index], insert, db[index:]))
    print(db)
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
                  0,  # PARENT_HOLDER
                  0,  # fit = 0 when aborted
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
            0,  # PARENT_HOLDER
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


def run_one(sim_num, seeds, all_genomes, gen, build_er, repro_er, io_file, db, grav,random_fitness=None):
    # carry out one single simulation run (can be multiprocessed)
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
        return write_to_sql_table(db, gen, abort_data, 'aborted')
    ann_selection = develop.select_ann_parts(parts_developed,
                                             frame_selection)
    if any([i == [] for i in ann_selection]):
        return write_to_sql_table(db, gen, abort_data, 'aborted')
    blueprints = blueprint.all_parts_to_send(parts_developed,
                                             frame_selection,
                                             ann_selection)
    if random_fitness is not None:
        fitness = float(random_fitness[sim_num])
    else:
        export.export_all(blueprints[0], blueprints[1], blueprints[2],
                          blueprints[3], blueprints[4], blueprints[5],
                          blueprints[6], sim_num, io_file)
        fitness = simulate.run_simulation(io_file, sim_num, grav=grav)
    data = (sim_num,
            parent,
            fitness,
            repro_er,
            build_er,
            genome,
            genome_to_build,
            agent_seed)
    status = 'ok' if random_fitness is None else 'not_simulated'
    return write_to_sql_table(db, gen, data, status, part_counts(blueprints))


def run_generations(reproduction_error_rate, build_error_rate,
                    pop_num, grav=-9.81, generations=100, agents=60,
                    initial_genomes=None, evo_seed=42, db_path=None,
                    random_fitness_seed=None, run_dir=None, resume=False):
    # Evolve one population for `generations` generations; returns the database path.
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
    io_dir = os.path.join(run_dir, 'io') + '/' if run_dir is not None else '../io/'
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
    # one worker pool for the whole run (starting one per generation is slow on macOS)
    with mp.Pool(mp.cpu_count()) as sim_pool:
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
            sim_pool.map(wrap_run_one, range(agents))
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


def export_db_to_csv(db_file, out_dir=None, last_generation_only=True,
                     extra_columns=None):
    # Export tables from a run's SQLite database to CSV files (one per table).
    con = sqlite3.connect(db_file)
    con.row_factory = sqlite3.Row
    cursor = con.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [t[0] for t in cursor.fetchall()]

    if not tables:
        print(f"No tables found in {db_file}")
        con.close()
        return []

    # generation tables in numeric order; optionally only the last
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
            # part counts from the robots table go at the end of each generation's rows
            counts = {}
            if table_name in gen_tables:
                if 'robots' in other_tables:
                    cursor.execute('SELECT sim_num, {} FROM robots WHERE gen = ?'.format(
                        ', '.join(PART_COLUMNS)), (int(table_name[3:]),))
                    counts = {row['sim_num']: dict(row) for row in cursor.fetchall()}
                col_names += PART_COLUMNS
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
                    out.update(counts.get(out.get('sim_num'), {}))
                    writer.writerow(out)
            print(f"Exported {table_name} -> {csv_file}")
            written.append(csv_file)
        else:
            print(f"{table_name} is empty, skipping CSV export")

    con.close()
    return written


def run_seed_set(master_seed, run_key):
    # ___ finds the genome, evo, and fitness seeds 
    seq = np.random.SeedSequence(entropy=int(master_seed), spawn_key=(int(run_key),))
    genome_seed, evo_seed, fitness_seed = (int(x) for x in seq.generate_state(3))
    return {'genome_seed': genome_seed, 'evo_seed': evo_seed, 'fitness_seed': fitness_seed}


def generate_initial_genomes(genome_seed, agents, genome_length=GENOME_LENGTH):
    # creates the starting population of genomes
    prng = RandomState(genome_seed)
    return [(i, initiate.generate_genome(genome_length, prng)) for i in range(agents)]


def save_initial_genomes(db_file, run_name, genomes):
    # writes genomes (the first time) to the db
    conn = sqlite3.connect(db_file)
    c = conn.cursor()
    c.execute('CREATE TABLE "{}" (id INT PRIMARY KEY, genome TEXT)'.format(run_name))
    c.executemany('INSERT INTO "{}" VALUES (?, ?)'.format(run_name), genomes)
    conn.commit()
    conn.close()


def experiment_name(agents, repro_er, build_er, grav, master_seed):
    # names the experiment using the experiment single run information
    return 'pop{}r{:04}b{:04}g{}_seed{}'.format(agents,
                                                int(round(repro_er * 10000)),
                                                int(round(build_er * 10000)),
                                                grav, master_seed)


def _config_matches(path, config):
    # finds whether a config matches a run to resume
    try:
        with open(os.path.join(path, 'config.json')) as fr:
            old = json.load(fr)
    except (OSError, ValueError):
        return False
    # compare the full config
    new = json.loads(json.dumps(config))
    return all(old.get(k) == new.get(k) for k in CONFIG_MATCH_KEYS)


def make_experiment_dir(name, data_dir=EXPERIMENTS_DIR, config=None):
    # creates a new folder for an experiment (and returns the path) or uses an existing folder if resuming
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
    # ____
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        return out.stdout.strip() or None
    except Exception:
        return None


def experiment_plan(master_seed, runs):
    # creates a plan list containing individual information for each run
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
    # creates the run folder, config file, and genome plan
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
        'simulator': SIMULATOR,
        'run_plan': plan,
    }
    exp_dir, reused = make_experiment_dir(
        experiment_name(agents, repro_er, build_er, grav, master_seed), data_dir, config)
    if reused:
        with open(os.path.join(exp_dir, 'config.json')) as fr:
            # keep the original creation record
            config = json.load(fr)       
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
    # the robot db holding all robot generations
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
    # ___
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
    # continue an interrupted run from its database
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
    conn.execute(ROBOT_TABLE_SQL)
    conn.execute('DELETE FROM robots WHERE gen > ?', (last,))
    conn.commit()
    conn.close()
    main_prng, fitness_prng, genomes = _rebuild_after(db, evo_seed, agents, last, repro_er,
                                                      random_fitness_seed)
    return last + 1, main_prng, fitness_prng, genomes


def develop_and_count(robot):
    # (sim_num, part counts) of a stored robot, rebuilt from its somaline genome; None if it fails to develop
    sim_num, genome = robot
    proto_parts, _ = initiate.setup_agent(genome, 0, RandomState(0))
    parts_developed = develop.update_cycles(proto_parts)
    frame_selection = develop.select_frame_parts(parts_developed)
    if any([i == [] for i in frame_selection]):
        return sim_num, None
    ann_selection = develop.select_ann_parts(parts_developed, frame_selection)
    if any([i == [] for i in ann_selection]):
        return sim_num, None
    return sim_num, part_counts(blueprint.all_parts_to_send(parts_developed, frame_selection,
                                                            ann_selection))


def fill_part_counts(db, gen, run_type):
    # adds a generation's missing robots rows (databases made before the robots table); True if any were added
    conn = sqlite3.connect(db, timeout=60)
    conn.execute(ROBOT_TABLE_SQL)
    stored = conn.execute('SELECT sim_num, fitness, somaline_genes FROM gen{0} WHERE sim_num NOT IN '
                          '(SELECT sim_num FROM robots WHERE gen = {0})'.format(gen)).fetchall()
    if stored:
        print("  counting the parts of generation {}'s robots".format(gen))
        with mp.Pool(mp.cpu_count()) as pool:
            counts = dict(pool.map(develop_and_count, [(n, genome) for n, _, genome in stored]))
        built = 'ok' if run_type == 'evolved' else 'not_simulated'
        write_robot_rows(conn, [(gen, n, built, fitness, *counts[n]) if counts[n] else
                                (gen, n, 'aborted', fitness, *(None,) * len(PART_COLUMNS))
                                for n, fitness, _ in stored])
    conn.commit()
    conn.close()
    return bool(stored)


def evolve_run(exp_dir, config, run, export_all_generations=False, resume=True):
    # evolve on run of the gravity condition
    run_dir = os.path.join(exp_dir, run['name'])
    db_path = os.path.join(run_dir, run['name'] + '.db')
    csv_kwargs = dict(out_dir=run_dir, last_generation_only=not export_all_generations,
                      extra_columns=_csv_metadata(config, run))
    if os.path.isfile(os.path.join(run_dir, 'prng_state.p')) and os.path.isfile(db_path):
        print("{} at gravity {}: already finished, skipping".format(run['name'], config['gravity']))
        added = fill_part_counts(db_path, config['generations'] - 1, run['type'])
        if added or not any(f.endswith('.csv') for f in os.listdir(run_dir)):
            export_db_to_csv(db_path, **csv_kwargs)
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
    # allows for experimental repetition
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
    # run one experiment in full (in conjunction with the config below :)
    return run_experiments(master_seed, runs, [grav], generations, agents, repro_er,
                           build_er, export_all_generations, data_dir)[0]


def _csv_metadata(config, run):
    return {'experiment': config['experiment'], 'run': run['name'],
            'run_type': run['type'], 'gravity': config['gravity'],
            'master_seed': config['master_seed']}


def export_experiment_csvs(experiment_dir, all_generations=True):
    # re-exports the CSVs of every run in an experiment folder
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
    _restore_motor_columns(experiment_dir, config)


def _restore_motor_columns(experiment_dir, config):
    # an export rewrites the final-generation CSVs, so put any saved motors-off columns back
    summary_csv = os.path.join(experiment_dir, 'motors_off', 'summary.csv')
    if os.path.isfile(summary_csv):
        _add_motor_columns(experiment_dir, config)


def replay_robot(robot, io_file, grav):
    # simulates one robot with motors on, then off; robot = (sim_num, recorded fitness, somaline genome)
    sim_num, recorded, genome = robot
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
    for condition in ('motors_on', 'motors_off'):
        if condition == 'motors_off':
            blueprints[1] = [j._replace(motor=False) for j in joints]
        export.export_all(*blueprints, sim_num, io_file)
        result[condition] = simulate.run_simulation(io_file, sim_num, grav=grav)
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
            'robots_matching_record': int(np.isclose(on, recorded, rtol=1e-6).sum())}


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
                    conn = sqlite3.connect(os.path.join(exp_dir, run['name'],
                                                        run['name'] + '.db'))
                    robots = conn.execute('SELECT sim_num, fitness, somaline_genes FROM gen{} '
                                          'ORDER BY sim_num'.format(last)).fetchall()
                    conn.close()
                    with tempfile.TemporaryDirectory() as tmp:
                        rows = pool.map(partial(replay_robot, io_file=tmp + '/', grav=gravity),
                                        robots)
                    rows = [dict(row, run=run['name'], gravity=gravity, generation=last)
                            for row in rows]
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


def _print_replay(gravity, summary, out_dir):
    # prints the comparison for one gravity
    total = {k: sum(s[k] for s in summary)
             for k in ('robots_simulated', 'robots_unchanged', 'robots_matching_record')}
    print("\nGravity {}: mean fitness {:.2f} with motors on, {:.2f} with motors off".format(
        gravity, np.mean([s['motors_on_mean'] for s in summary]),
        np.mean([s['motors_off_mean'] for s in summary])))
    print("  same score either way: {} of {} robots".format(
        total['robots_unchanged'], total['robots_simulated']))
    if total['robots_matching_record'] < total['robots_simulated']:
        print("  WARNING: only {} of {} motors-on replays match the recorded fitness; was the "
              "simulator rebuilt or changed since the run?".format(
                  total['robots_matching_record'], total['robots_simulated']))
    print("  results:", out_dir)


def parse_args():
    p = argparse.ArgumentParser(description='Run a legacy EvoDevo experiment (headless).')
    p.add_argument('experiment', nargs='?', default='gravity',
                   choices=['gravity', 'error-rate', 'export-all'])
    p.add_argument('folder', nargs='?', help='export-all: the experiment folder')
    # defaults = the current version's settings
    p.add_argument('--runs', type=int, default=10, help='evolved runs per condition')
    p.add_argument('--generations', type=int, default=150)
    p.add_argument('--agents', type=int, default=60)
    p.add_argument('--gravity', type=int, nargs='+', default=None,
                   help='default: -4 -7 -10 -13 -16 (error-rate: -10)')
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


@do_cprofile
def main():
    args = parse_args()
    if args.experiment == 'export-all':
        export_experiment_csvs(args.folder, all_generations=True)
        return 0
    simulate.ensure_built()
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
    else:
        for exp_dir in experiment_dirs:
            with open(os.path.join(exp_dir, 'config.json')) as fr:
                _restore_motor_columns(exp_dir, json.load(fr))
    return 0


if __name__ == '__main__':
    mp.freeze_support()
    main()
