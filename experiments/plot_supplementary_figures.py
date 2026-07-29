import os, sys, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CR = os.path.join(PROJECT_ROOT, 'comparison_results')
SAVE_PNG = '--png' in sys.argv

DATASETS = [('YEAST', 'Yeast'), ('RICE', 'Rice'), ('OPTDIG', 'Optdigits'),
            ('SATIM', 'Satimage'), ('PENDIG', 'pendigits'), ('BEAN', 'Dry_bean')]
FAMS  = [('sgd', 'FSGD vs SGD'), ('adam', 'FAdam vs Adam'), ('rmsprop', 'FRMSProp vs RMSProp')]
COLOR = {'sgd': '#0072B2', 'adam': '#D55E00', 'rmsprop': '#009E73'}

plt.rcParams.update({'font.size': 9, 'font.family': 'serif',
                     'axes.linewidth': 0.8, 'figure.dpi': 110})

def load(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)

def unit_log_volumes(weights_file):
    w = load(weights_file)
    wmin, wmax = np.asarray(w[0], np.float64), np.asarray(w[1], np.float64)
    edges = wmax - wmin
    ok = np.all(edges > 0, axis=1)
    logv = np.sum(np.log10(edges[ok]), axis=1)
    return logv, int((~ok).sum())

def ckpt(dirname, fam):
    return os.path.join(CR, dirname, fam, '_checkpoint')

def save(fig, name):
    fig.savefig(f'{name}.pdf', bbox_inches='tight')
    if SAVE_PNG:
        fig.savefig(f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  {name}.pdf' + (' (+png)' if SAVE_PNG else ''))

fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.4), sharey=True)
xpos = np.arange(len(DATASETS))
for ax, (fam, title) in zip(axes, FAMS):
    for x, (alias, dirn) in zip(xpos, DATASETS):
        c = ckpt(dirn, fam)
        vb, nb = unit_log_volumes(os.path.join(c, 'baseline_model.weights'))
        vf, nf = unit_log_volumes(os.path.join(c, 'best_model.weights'))
        for data, dx, col in [(vb, -0.19, '0.55'), (vf, +0.19, COLOR[fam])]:
            parts = ax.violinplot([data], positions=[x + dx], widths=0.34,
                                  showmedians=True, showextrema=False)
            for b in parts['bodies']:
                b.set_facecolor(col); b.set_alpha(0.65); b.set_edgecolor('none')
            parts['cmedians'].set_color('black'); parts['cmedians'].set_linewidth(1)
    ax.set_xticks(xpos); ax.set_xticklabels([a for a, _ in DATASETS],
                                            fontsize=7.5, rotation=30)
    ax.set_title(title, fontsize=9)
    ax.axhline(np.log10(3.4e38), color='0.75', lw=0.8, ls=':')
axes[0].set_ylabel(r'$\log_{10}$ unit hyperbox volume')
axes[0].text(0.02, np.log10(3.4e38) + 1.5, 'float32 overflow', fontsize=6.5, color='0.5')
from matplotlib.patches import Patch
axes[2].legend(handles=[Patch(facecolor='0.55', alpha=0.65, label='baseline'),
                        Patch(facecolor='0.2', alpha=0.65, label='fractional (family color)')],
               frameon=False, fontsize=7.5, loc='lower left')
fig.tight_layout()
save(fig, 'fig_vol_distributions')

fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.0), sharex=True)
for ax, (alias, dirn) in zip(axes.ravel(), DATASETS):
    for fam, _ in FAMS:
        c = ckpt(dirn, fam)
        cfg = load(os.path.join(c, 'best_config.pkl'))
        a, M = cfg['alpha'], cfg['memory_length']
        frac = load(os.path.join(c, f'grid_a{a:g}_M{M}.pkl'))['history']['val_accuracy']
        base = load(os.path.join(c, 'lr_baseline.pkl'))['history']['val_accuracy']
        ep = np.arange(1, len(base) + 1)
        ax.plot(ep, base, ls='--', color=COLOR[fam], lw=0.9, alpha=0.55)
        ax.plot(np.arange(1, len(frac) + 1), frac, ls='-', color=COLOR[fam], lw=1.1,
                label=f'{fam.upper()} frac ' + r'$(\alpha{=}%g, M{=}%d)$' % (a, M))
    ax.set_title(alias, fontsize=9)
    ax.legend(frameon=False, fontsize=5.6, loc='lower right')
for ax in axes[1]: ax.set_xlabel('epoch')
for ax in axes[:, 0]: ax.set_ylabel('validation accuracy')
fig.suptitle('dashed: tuned integer-order baseline;  solid: selected fractional (same initial weights)',
             fontsize=8, y=1.005)
fig.tight_layout()
save(fig, 'fig_convergence')

print('Listo: 2 figuras suplementarias en PDF.')
