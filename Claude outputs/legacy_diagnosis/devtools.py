"""Shared helpers: develop genomes into blueprint files and run them in
either engine. Import AFTER calling setup(dev_variant)."""
import os, sys, subprocess, io, contextlib, re

W = '/home/claude/w'
LEGACY_APP = f'{W}/legacy_headless/legacy_app282'
PYSIM_DIR = f'{W}/EvoDevo-Modeling/simulation/python_sim'

_mods = {}

def setup(dev_variant='current', pysim_dir=None):
    d = f'{W}/dev_{dev_variant}'
    sys.path.insert(0, d)
    sys.path.insert(0, pysim_dir or PYSIM_DIR)
    import initiate, develop, blueprint, export, selection
    _mods.update(initiate=initiate, develop=develop, blueprint=blueprint,
                 export=export, selection=selection)
    return _mods


def build(genome, build_er, seed, io_dir, sim_num):
    """Develop + export. Returns blueprint tuple or None if development aborted."""
    from numpy.random import RandomState
    m = _mods
    prng = RandomState(seed)
    proto, _ = m['initiate'].setup_agent(genome, build_er, prng)
    parts = m['develop'].update_cycles(proto)
    frame = m['develop'].select_frame_parts(parts)
    if any(i == [] for i in frame):
        return None
    ann = m['develop'].select_ann_parts(parts, frame)
    if any(i == [] for i in ann):
        return None
    bp = m['blueprint'].all_parts_to_send(parts, frame, ann)
    os.makedirs(io_dir, exist_ok=True)
    m['export'].export_all(bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6], sim_num, io_dir if io_dir.endswith('/') else io_dir + '/')
    return bp


def run_legacy(io_dir, sim_num, grav, flags=(), trace=None):
    io_dir = io_dir if io_dir.endswith('/') else io_dir + '/'
    cmd = [LEGACY_APP, '-f' + io_dir, f'-n{sim_num}', f'-g{grav}', *flags]
    if trace:
        cmd.append('--trace=' + trace)
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    mm = re.search(r'fitness=(\S+) sensor_fires=(\d+) max_abs_cmd=(\S+)', out)
    if not mm:
        return dict(fitness=0.0, sensor_fires=0, max_cmd=0.0, crashed=True)
    f = float(mm.group(1))
    if f != f:  # nan
        f = 0.0
    return dict(fitness=f, sensor_fires=int(mm.group(2)), max_cmd=float(mm.group(3)), crashed=False)


def run_py(io_dir, sim_num, grav, steps=1000, settle=True, diagnostics_path=None, quiet=True):
    import main as pymain
    buf = io.StringIO()
    ctx = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
    with ctx:
        pymain.run_simulation(os.path.abspath(io_dir), sim_num, grav, headless=True,
                              max_steps=steps, diagnostics_path=diagnostics_path, settle=settle)
    with open(os.path.join(os.path.abspath(io_dir), f'sim_{sim_num}.dat')) as f:
        return dict(fitness=float(f.readline().strip()), log=buf.getvalue())
