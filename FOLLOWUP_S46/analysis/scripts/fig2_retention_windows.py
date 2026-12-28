"""Figure 2: conservative lower bounds on error retention by the 0.80 threshold, four observation windows.

Input: window_bounds.csv written by audit_windows_indep.py (argv[1]). Output folder: argv[2].
Uses the publication design of build/figures.py (colours, font, banding, header style).
Windows (endpoints inclusive on the right; iterations t of 500-update logging windows):
  (a) start -> s, start -> T ;  (b) 0.2T < t <= s, 0.2T < t <= T.  s = source-validation checkpoint of the run."""
import math, sys
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
ink, blue, gold, grey, pale = '#152e45', '#006c77', '#ae4a13', '#57677a', '#eff4f7'
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.6, 'axes.labelcolor': ink, 'text.color': ink,
                     'xtick.color': grey, 'ytick.color': ink, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#b6c5cc',
                     'ytick.major.size': 0, 'xtick.major.size': 3})
order = ['prostate', 'fundus', 'MNMS', 'BUSI']
names = ['Prostate', 'Fundus', 'M&Ms', 'BUSI']
seeds, colours, markers = [42, 1337, 2024], [blue, gold, grey], ['o', 's', '^']
panels = [('start_to_s', 'whole'), ('after20_to_s', 'last80')]

d = pd.read_csv(src).query("stage=='v19A' and gate=='fixmatch'")
assert len(d) == 4 * 3 * 5, len(d)


def floor1(x):
    return math.floor(10 * x) / 10


f = plt.figure(figsize=(7.05, 4.55))
axes = [f.add_axes([.215, .135, .355, .70]), f.add_axes([.612, .135, .355, .70])]
summary = []
for k, a in enumerate(axes):
    a.set_xlim(0, 100)
    a.set_xticks(range(0, 101, 20))
    a.set_ylim(7.5, -.5)
    a.set_axisbelow(True)
    a.grid(axis='x', color='#dce5e9', lw=.6)
    ticks, labels = [], []
    for i, ds in enumerate(order):
        if i % 2 == 0:
            a.axhspan(2 * i - .5, 2 * i + 1.5, color=pale, zorder=-3, lw=0)
        for j, w in enumerate(panels[k]):
            y = 2 * i + j
            g = d[(d.dataset == ds) & (d.window == w)].set_index('seed').loc[seeds]
            assert ((g.selected > 0.2 * g['T']) & (g.selected < g['T'])).all()
            x = g.lower_bound_pct.to_numpy()
            for z in range(3):
                a.plot(x[z], y + .22 * (z - 1), marker=markers[z], color=colours[z], ms=4.8, ls='none',
                       markeredgecolor='white', markeredgewidth=.3, zorder=3)
            ticks.append(y)
            labels.append('to checkpoint' if j == 0 else 'to end')
            lo = floor1(x.min())
            summary.append((names[i], w, lo, floor1(x.max())))
            if k == 1:
                a.text(4, y, f'≥ {lo:.1f}%', ha='left', va='center', weight='bold', color=blue, fontsize=9.2)
    a.set_yticks(ticks, labels=labels if k == 0 else [''] * len(ticks), fontsize=8.6, color=grey)
    a.tick_params(axis='y', pad=4)
    a.text(0, 1.025, ['(a)  From the first update', '(b)  After the first 20% of updates'][k],
           transform=a.transAxes, va='bottom', ha='left', weight='bold', fontsize=9.6)
for i, n in enumerate(names):
    axes[0].text(-.30, 2 * i + .5, n, transform=axes[0].get_yaxis_transform(), ha='right', va='center',
                 weight='bold')
f.text(.59, .035, 'Lower bound on erroneous pixel occurrences retained (%)', ha='center')
f.legend([Line2D([], [], marker=m, ls='none', ms=5, color=c) for m, c in zip(markers, colours)],
         [f'Seed {s}' for s in seeds], ncol=3, loc='upper left', bbox_to_anchor=(.205, .995), frameon=False,
         handletextpad=.35, columnspacing=1.6, borderaxespad=0)
f.savefig(out / 'Fig2_retention_windows.pdf', metadata={'CreationDate': None})
f.savefig(out / 'Fig2_retention_windows.png', dpi=300)
for row in summary:
    print(*row)
