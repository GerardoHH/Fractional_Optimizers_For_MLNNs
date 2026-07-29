import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PTS = {
    'SGD':     {'GL': (0.020, 0.0000), 'clip': (3.528, -0.0130), 'ES': (0.007,  0.0000)},
    'ADAM':    {'GL': (0.343, 0.0000), 'clip': (3.574, -0.0333), 'ES': (0.199,  0.0000)},
    'RMSPROP': {'GL': (0.259, 0.0000), 'clip': (1.949, -0.0278), 'ES': (0.162, -0.0002)},
}
FAM_LABEL = {'SGD': 'SGD family', 'ADAM': 'Adam family', 'RMSPROP': 'RMSProp family'}
FAM_COLOR = {'SGD': '#0072B2', 'ADAM': '#D55E00', 'RMSPROP': '#009E73'}
REG_MARK  = {'GL': 'o', 'clip': 'X', 'ES': 's'}
REG_LABEL = {'GL': 'GL fractional', 'clip': 'gradient clipping', 'ES': 'early stopping'}

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.linewidth': 0.8})
fig, ax = plt.subplots(figsize=(5.4, 4.4))

ax.axhspan(-0.005, 0.005, color='0.93', zorder=0)
ax.axhline(0, color='0.6', lw=0.8, ls='--')
ax.text(3.6, 0.0016, 'accuracy preserved', fontsize=7, color='0.4', ha='right')

for fam, regs in PTS.items():
    col = FAM_COLOR[fam]
    xs = [regs[r][0] for r in ('ES', 'GL', 'clip')]
    ys = [regs[r][1] for r in ('ES', 'GL', 'clip')]
    ax.plot(xs, ys, '-', color=col, lw=0.8, alpha=0.35, zorder=1)
    for r in ('GL', 'clip', 'ES'):
        x, y = regs[r]
        ax.scatter(x, y, s=95 if r == 'GL' else 70, marker=REG_MARK[r],
                   facecolor=col if r == 'GL' else 'white', edgecolor=col,
                   linewidth=1.6, zorder=3)

from matplotlib.lines import Line2D
fam_handles = [Line2D([], [], color=FAM_COLOR[f], lw=6, label=FAM_LABEL[f]) for f in PTS]
reg_handles = [Line2D([], [], color='0.35', marker=REG_MARK[r], ls='',
                      mfc=('0.35' if r == 'GL' else 'white'), mec='0.35', ms=8,
                      label=REG_LABEL[r]) for r in ('GL', 'clip', 'ES')]
leg1 = ax.legend(handles=fam_handles, loc='lower left', frameon=False, fontsize=7.5)
ax.add_artist(leg1)
ax.legend(handles=reg_handles, loc='lower right', frameon=False, fontsize=7.5)

ax.set_xlabel(r'volume compression vs. baseline  $\log_{10}(V_\mathrm{base}/V_\mathrm{method})$  (median)')
ax.set_ylabel(r'accuracy change vs. baseline (median)')
ax.set_xlim(-0.2, 3.9)
ax.set_ylim(-0.042, 0.010)
ax.annotate('compresses without cost', xy=(0.34, 0.0), xytext=(1.1, -0.006),
            fontsize=7.5, color='0.3',
            arrowprops=dict(arrowstyle='->', lw=0.7, color='0.4'))
ax.annotate('compresses but degrades', xy=(3.55, -0.033), xytext=(1.6, -0.033),
            fontsize=7.5, color='0.3',
            arrowprops=dict(arrowstyle='->', lw=0.7, color='0.4'))
fig.tight_layout()
fig.savefig('fig_pareto_regularizers.pdf', bbox_inches='tight')
if '--png' in sys.argv:
    fig.savefig('fig_pareto_regularizers.png', dpi=300, bbox_inches='tight')
print('Listo: fig_pareto_regularizers.pdf')
