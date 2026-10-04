"""Minimal re-implementation of multi_evodevo.runit.run_generations with a
pluggable development variant (legacy/current subpart.py) and physics engine
(legacy C++ headless / current PyBullet). Selection, mutation, seeding and
build-error handling mirror runit.py exactly.

usage: evo.py <dev_variant> <engine> <generations> <tag> [engine flags...]
"""
import sys, os, json, time
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import devtools as dt

DEV, ENGINE, GENS, TAG = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
EXTRA = sys.argv[5:]
POP, BUILD_ER, REPRO_ER, GRAV = 60, 0.005, 0.005, -10
IO = f'/home/claude/w/runs/{TAG}/io/'
OUT = f'/home/claude/w/runs/{TAG}/'
_py_overrides = {}


def init_worker():
    dt.setup(DEV)
    # optional python-engine ablations, passed as KEY=VALUE constants
    if ENGINE == 'py':
        import physics_engine_MULTI as pe
        import pyablate
        pyablate.apply(pe, EXTRA)
        for kv in [x for x in EXTRA if x != 'SENSORFIX' and not x.startswith('CLOCK=')]:
            k, v = kv.split('=')
            if k == 'SETTLE':
                _py_overrides['settle'] = v == '1'
            elif k == 'STEPS':
                _py_overrides['steps'] = int(v)
            else:
                setattr(pe, k, eval(v))


def run_one(args):
    sim_num, seed, genome = args
    bp = dt.build(genome, BUILD_ER, seed, IO, sim_num)
    if bp is None:
        return sim_num, 0.0, None
    morph = dict(nb=len(bp[0]), nj=len(bp[1]),
                 motor=sum(1 for j in bp[1] if j.motor),
                 rigid=sum(1 for j in bp[1] if j.lower_limit == j.upper_limit),
                 sizes=[float(b.size) for b in bp[0]])
    try:
        if ENGINE == 'legacy':
            fit = dt.run_legacy(IO, sim_num, GRAV, flags=EXTRA)['fitness']
        else:
            fit = dt.run_py(IO, sim_num, GRAV, steps=_py_overrides.get('steps', 1000),
                            settle=_py_overrides.get('settle', True))['fitness']
    except Exception as e:
        fit = 0.0
    if fit != fit or fit > 1e6:
        fit = 0.0
    return sim_num, float(fit), morph


def main():
    os.makedirs(IO, exist_ok=True)
    from numpy.random import RandomState
    dt.setup(DEV)
    m = dt._mods
    init_prng = RandomState(24)
    genomes = [(i, m['initiate'].generate_genome(18000, init_prng)) for i in range(POP)]
    main_prng = RandomState(42)
    log = []
    pool = mp.Pool(2, initializer=init_worker)
    t0 = time.time()
    for gen in range(GENS):
        seeds = main_prng.randint(0, 1000000, POP + 1)
        res = pool.map(run_one, [(i, int(seeds[i]), genomes[i][1]) for i in range(POP)])
        res.sort()
        fits = [r[1] for r in res]
        morphs = [r[2] for r in res]
        best = max(range(POP), key=lambda i: fits[i])
        log.append(dict(gen=gen, fits=fits, morphs=morphs, best=best))
        if gen % 10 == 0 or gen == GENS - 1:
            ok = [mm for mm in morphs if mm]
            print(f'[{TAG}] gen {gen} best {fits[best]:.2f} mean {sum(fits)/POP:.2f} '
                  f'mean_bodies {sum(x["nb"] for x in ok)/max(1,len(ok)):.2f} '
                  f't={time.time()-t0:.0f}s', flush=True)
        if gen == GENS - 1:
            json.dump(dict(genomes=genomes, seeds=[int(s) for s in seeds], fits=fits),
                      open(OUT + 'final_gen.json', 'w'))
        genomes = m['selection'].next_generation(genomes, fits, REPRO_ER, seeds[-1])
    json.dump(log, open(OUT + 'log.json', 'w'))
    pool.close()


if __name__ == '__main__':
    main()
