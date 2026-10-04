# Legacy vs PyBullet: why toppling wins (2026-10-02)

Tools used for the investigation in the project doc
`claude/legacy-locomotion-root-cause.md`. Nothing in `simulation/` or
`multi_evodevo/` was modified.

- `legacy_headless.cpp`: a GL-free copy of `simulation/legacy_cpp_sim/NoiseWorld`
  (physics, ANN, actuation and fitness copied verbatim, including the `IDs`
  user-pointer scheme, `(4/3)` integer division and the sensor x/y column bug).
  Added only: ablation flags (`--no-motor`, `--no-linked-collide`, `--fix-ids`,
  `--impulse=`, `--steps=`) and `--trace=` (per-step base pos, KE, PE, hinge angles).
  Build against Bullet 2.82 (tag `2.82` of bulletphysics/bullet3):
  `g++ -O2 -std=c++17 -I<bullet>/src legacy_headless.cpp <libs> -o legacy_app282`
- `devtools.py`: develops a genome with either `multi_evodevo` variant
  (`dev_current` = today's subpart.py, `dev_legacy` = subpart.py from commit 46415151)
  and runs it in either engine.
- `evo.py`: re-implements `runit.run_generations` (same selection, mutation,
  seeding, pop 60, build/repro error 0.005, gravity -10) with a pluggable
  dev variant and engine. Usage: `evo.py <legacy|current> <legacy|py> <gens> <tag> [flags]`
- `pyablate.py`: experiment-only controller patches (`CLOCK=f` pacemaker input,
  `SENSORFIX`). Neither touches fitness.
- `analyze_final.py` / `analyze_py.py`: replay a run's final generation and
  measure energy gain, motor/collision ablations, target variability, etc.
- `results/`: per-generation summaries and winner analyses for all five runs.
