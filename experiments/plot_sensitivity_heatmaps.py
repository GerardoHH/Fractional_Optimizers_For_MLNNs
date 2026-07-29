import os, sys, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CR = os.path.join(PROJECT_ROOT, 'comparison_results')
SAVE_PNG = '--png' in sys.argv

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
MEMS   = [2, 3, 5, 7, 8, 10, 15, 30]
DIRS   = {'YEAST': 'Yeast', 'RICE': 'Rice', 'OPTDIG': 'Optdigits',
          'SATIM': 'Satimage', 'PENDIG': 'pendigits', 'BEAN': 'Dry_bean'}

SELECTION = [
    ('OPTDIG', 'sgd',     'best'),     ('YEAST', 'adam',    'best'),
    ('OPTDIG', 'adam',    'best'),     ('BEAN',  'adam',    'moderate'),
    ('OPTDIG', 'rmsprop', 'moderate'), ('SATIM', 'sgd',     'moderate'),
    ('SATIM',  'adam',    'worst'),    ('RICE',  'rmsprop', 'worst'),
    ('YEAST',  'sgd',     'worst'),
]
FAMNAME = {'sgd': 'FSGD', 'adam': 'FAdam', 'rmsprop': 'FRMSProp'}

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'figure.dpi': 110})

def load(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)

for alias, fam, group in SELECTION:
    ck = os.path.join(CR, DIRS[alias], fam, '_checkpoint')
    grid = np.full((len(ALPHAS), len(MEMS)), np.nan)
    for i, a in enumerate(ALPHAS):
        for j, M in enumerate(MEMS):
            p = os.path.join(ck, f'grid_a{a:g}_M{M}.pkl')
            if os.path.exists(p):
                grid[i, j] = load(p)['final_val_acc']
    cfg  = load(os.path.join(ck, 'best_config.pkl'))
    base = load(os.path.join(ck, 'lr_baseline.pkl'))['final_val_acc']

    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    im = ax.imshow(grid, aspect='auto', cmap='viridis', origin='upper')
    vmin, vmax = np.nanmin(grid), np.nanmax(grid)
    for i in range(len(ALPHAS)):
        for j in range(len(MEMS)):
            v = grid[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f'{v:.2f}'.lstrip('0'), ha='center', va='center',
                    fontsize=5.6,
                    color='white' if v < vmin + 0.55 * (vmax - vmin) else 'black')
    i_s, j_s = ALPHAS.index(cfg['alpha']), MEMS.index(cfg['memory_length'])
    ax.add_patch(plt.Rectangle((j_s - 0.5, i_s - 0.5), 1, 1, fill=False,
                               edgecolor='red', lw=1.8))
    ax.set_xticks(range(len(MEMS)), [str(m) for m in MEMS], fontsize=7.5)
    ax.set_yticks(range(len(ALPHAS)), [f'{a:g}' for a in ALPHAS], fontsize=7.5)
    ax.set_xlabel('memory length $M$')
    ax.set_ylabel(r'fractional order $\alpha$')
    ax.set_title(f'{alias} - {FAMNAME[fam]}   '
                 f'(baseline val acc = {base:.3f})', fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('validation accuracy', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    name = f'heatmap_{alias}_{fam}'
    fig.savefig(f'{name}.pdf', bbox_inches='tight')
    if SAVE_PNG:
        fig.savefig(f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  {name}.pdf  [{group}]')

print('Listo: 9 heatmaps independientes en PDF.')
