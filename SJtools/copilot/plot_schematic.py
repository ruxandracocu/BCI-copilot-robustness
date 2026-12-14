# MODIFIED: new file. Paper schematic (Fig 0): task layout and the copilot control loop.
# Geometry is read from the task file used in training (configs/common.args: -extra_targets_yaml=dir-8.yaml,
# -center_out_back adds a centre target). The cursor update is the one in
# modules/SJutil/TaskCopilotActionType/CTarget.py (K=1, power=2, eps=0.01, temperature 1 from common.args).
# The cursor, arrows and charge sizes in panel (a) are illustrative, not data.
# Writes new files only: figures/paper_fig0_schematic (.pdf, .png). Usage: python SJtools/copilot/plot_schematic.py
import glob
import numpy as np
import yaml
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, FancyArrowPatch

mpl.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
INK, MUTED, USER, COP, TGT = '#333333', '#888888', '#f47230', '#257de0', '#00b894'

# ---------- geometry from the training task file ----------
path = [p for p in glob.glob('**/dir-8.yaml', recursive=True)][0]
info = yaml.safe_load(open(path))['targetsInfo']
targets = {k: (np.array(v[0]), np.array(v[1])) for k, v in info.items()}
targets['centre'] = (np.zeros(2), list(targets.values())[0][1])          # added by -center_out_back

fig = plt.figure(figsize=(7.16, 2.45))
axA = fig.add_axes([0.0, 0.0, 0.27, 0.92])
axB = fig.add_axes([0.30, 0.0, 0.70, 0.92])

# ---------- (a) task ----------
axA.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec=MUTED, lw=0.6))
goal = 'B1'
charges = {k: 0.03 for k in targets}; charges.update({goal: 0.55, 'A1': 0.15, 'A3': 0.12})   # illustrative
for k, (pos, size) in targets.items():
    is_goal = k == goal
    axA.add_patch(Rectangle(pos - size / 2, *size, fc=TGT if is_goal else 'white', ec=TGT if is_goal else MUTED,
                            lw=0.8, alpha=0.9 if is_goal else 1))
    axA.add_patch(Circle(pos, 0.04 + 0.16 * charges[k], fc=COP, ec='none', alpha=0.45, zorder=3))
cur = np.array([0.32, -0.12])
axA.add_patch(Circle(cur, 0.045, fc=INK, ec='none', zorder=5))
axA.annotate('', cur + np.array([0.25, 0.22]), cur, arrowprops=dict(arrowstyle='-|>', color=USER, lw=1.2))
axA.annotate('', cur + np.array([0.33, 0.06]), cur, arrowprops=dict(arrowstyle='-|>', color=COP, lw=1.2))
axA.text(cur[0] + 0.02, cur[1] + 0.3, r'$v_{\mathrm{user}}$', color=USER, fontsize=8, ha='right')
axA.text(cur[0] + 0.16, cur[1] - 0.06, r'$v_{\mathrm{cop}}$', color=COP, fontsize=8, va='top')
axA.text(cur[0] - 0.08, cur[1] - 0.14, 'cursor', ha='right', fontsize=7, color=INK)
axA.text(targets[goal][0][0], targets[goal][0][1] + 0.17, 'goal', ha='center', va='bottom', fontsize=7, color=INK)
axA.text(0, -1.06, '8 outer targets + centre; hold 2 s to hit;\nout to a target, then back to centre.\nBlue disc size = charge (illustrative)', ha='center',
         va='top', fontsize=6.5, color=INK)
axA.set(xlim=(-1.08, 1.08), ylim=(-1.55, 1.08), aspect='equal'); axA.axis('off')
fig.text(0.0, 0.97, '(a)', fontweight='bold', fontsize=8)

# ---------- (b) control loop ----------
axB.set(xlim=(-0.12, 10.12), ylim=(0, 4.2)); axB.axis('off')
fig.text(0.30, 0.97, '(b)', fontweight='bold', fontsize=8)

def box(x, y, w, h, title, body, color):
    axB.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc='white',
                                 ec=color, lw=1.0))
    axB.text(x + w / 2, y + h - 0.14, title, ha='center', va='top', fontsize=7.5, fontweight='bold', color=INK)
    axB.text(x + w / 2, y + h - 0.45, body, ha='center', va='top', fontsize=6.1, color=INK, linespacing=1.35)

def arrow(p, q, label='', color=INK, rad=0.0, lx=0, ly=0.1, ha='center'):
    axB.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, color=color, lw=0.9,
                                  connectionstyle=f'arc3,rad={rad}'))
    if label:
        axB.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha=ha, va='bottom', fontsize=6.3, color=INK)

box(0.0, 2.25, 3.0, 1.85, 'Simulated user',
    'aims at the goal with angle error\n' r'$\sim N(0,\ (\pi/3)\times$noise$)$' ', redrawn\n'
    'every 15-30 ticks, plus jitter\n' r'$\sim N(0,\ 0.03\times$noise$)$' ' per tick;\n'
    'decoder softmax ' r'$\rightarrow v_{\mathrm{user}}$', USER)
box(3.5, 2.25, 3.0, 1.85, 'RL copilot',
    'RecurrentPPO: LSTM (256)\n' r'$\rightarrow$' ' MLP 64-64 (actor, critic)\nobserves p and ' r'$v_{\mathrm{user}}$' '\n(4 numbers);\n'
    'never sees the goal', COP)
box(7.0, 2.25, 3.0, 1.85, 'Charges ' r'$\rightarrow$' ' cursor',
    'c = softmax over 9 targets\n' r'$v_{\mathrm{cop}} = s\,\sum_i c_i\,\frac{g_i - p}{\|g_i - p\|^2 + 0.01}$'
    '\n' r'$p \leftarrow \mathrm{clip}(p + v_{\mathrm{user}} + v_{\mathrm{cop}})$', TGT)
arrow((3.04, 3.25), (3.46, 3.25), r'$v_{\mathrm{user}}$', USER, ly=0.08)
arrow((6.54, 3.25), (6.96, 3.25), 'c', COP, ly=0.08)
arrow((8.5, 2.25), (1.5, 2.25), '', MUTED, rad=-0.32)
axB.text(5.0, 1.02, 'new cursor position p (seen by the user and the copilot)', ha='center', va='top', fontsize=6.3, color=INK)

# training conditions strip
conds = ('Training users (one group of 8 copilots each):  Easy x0.75 | Baseline x1 | Hard x1.3  (fixed);  '
         'Narrow DR 0.5-1.5 | Hard DR 0.8-1.8 | Wide DR 0.5-2.5  (noise drawn uniformly each trial)')
axB.text(5.0, 0.3, conds, ha='center', va='center', fontsize=6.1, color=INK, wrap=True,
         bbox=dict(boxstyle='round,pad=0.3', fc='#f3f3f3', ec='none'))

for ext in ['pdf', 'png']:
    fig.savefig(f'figures/paper_fig0_schematic.{ext}', dpi=300)
print('wrote figures/paper_fig0_schematic; targets from', path, '; n targets =', len(targets))
