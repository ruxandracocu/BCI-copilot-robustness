# MODIFIED: new file. Regenerates every statistic, table and figure from the raw results, with one command.
# Needs only numpy, pandas, matplotlib and PyYAML (no training, no models). Reads results/*.csv and configs;
# rewrites results/stats.csv, results/stats_ext.csv, results/table_tests.csv, paper/tables/*.tex and figures/.
# Then compares the new statistics and tables with the ones that were there before, value by value.
# Usage (from the repository root): python SJtools/copilot/reproduce.py
# Not covered: figures/trajectories, which needs trained models (python -m SJtools.copilot.plot_trajectories).
import os, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
os.chdir(ROOT)
STEPS = [('Tests H1, H2, Q1-Q3', ['stats']), ('Tests A-D', ['stats_ext']), ('Tests E-G and Paper Fig. 7', ['stats_efg']), ('Tables', ['make_tables']),
         ('Paper Fig. 1 (schematic)', ['plot_schematic']), ('Paper Figs. 2-6', ['plot_paper']),
         ('Extra: noise grid', ['plot_grid', 'noise']), ('Extra: delay grid', ['plot_grid', 'delay']),
         ('Extra: noise grid, follow-up', ['plot_grid', 'noise', 'normal', 'hard', 'harddr', 'easy']),
         ('Extra: learning curves', ['plot_curves']),
         ('Extra: learning curves, follow-up', ['plot_curves', 'normal', 'hard', 'harddr', 'easy']),
         ('Extra: summary', ['plot_summary']), ('Extra: analyses A-D', ['plot_ext'])]
CHECK = ['results/stats.csv', 'results/stats_ext.csv', 'results/stats_efg.csv', 'results/table_tests.csv',
         'paper/tables/tab_tests.tex', 'paper/tables/tab_descriptive.tex']
NUM = re.compile(r'-?\d+\.\d+(?:[eE][-+]?\d+)?|-?\d+')

before = tempfile.mkdtemp()
for f in CHECK:
    if os.path.exists(f):
        shutil.copy(f, os.path.join(before, os.path.basename(f)))
os.makedirs('figures', exist_ok=True)
env = dict(os.environ, MPLBACKEND='Agg')
failed = []
for name, (script, *args) in STEPS:
    t = time.time()
    r = subprocess.run([sys.executable, '-m', 'SJtools.copilot.' + script, *args], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    print(f"{'ok    ' if r.returncode == 0 else 'FAILED'} {name:36s} {time.time() - t:5.1f} s")
    if r.returncode:
        failed.append(name); print(r.stdout[-2000:])

print('\nComparison with the included statistics and tables:')
for f in CHECK:
    old = os.path.join(before, os.path.basename(f))
    if not os.path.exists(old) or not os.path.exists(f):
        print(f'  no earlier copy to compare   {f}'); continue
    a, b = open(old).read(), open(f).read()
    na, nb = [[float(x) for x in NUM.findall(s)] for s in (a, b)]
    worst = max([abs(x - y) for x, y in zip(na, nb)], default=0) if len(na) == len(nb) else float('inf')
    same = NUM.sub('#', a) == NUM.sub('#', b) and worst <= 1e-3        # tolerance: last printed digit
    print(f"  {'identical' if a == b else 'same within 0.001' if same else 'DIFFERENT':28s} {f}")
    if not same: failed.append(f)
shutil.rmtree(before)
print('\nEverything regenerated.' if not failed else '\nPROBLEMS: ' + ', '.join(failed))
sys.exit(bool(failed))
