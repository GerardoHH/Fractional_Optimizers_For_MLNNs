import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RANKS = {'Adam': 2.352, 'FAdam': 2.685, 'RMSProp': 2.759,
         'FRMSProp': 2.796, 'SGD': 5.185, 'FSGD': 5.222}
CD = 1.451
FRAC = {'FAdam', 'FRMSProp', 'FSGD'}

plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
fig, ax = plt.subplots(figsize=(6.0, 2.6))
lo, hi = 1, 6
ax.set_xlim(hi + 0.2, lo - 0.2)
ax.set_ylim(0, 1)
ax.spines[['left', 'right', 'bottom']].set_visible(False)
ax.get_yaxis().set_visible(False)
ax.xaxis.set_ticks_position('top')
ax.set_xticks(range(lo, hi + 1))
ax.tick_params(labelsize=8)

y_cd = 0.92
ax.plot([hi, hi - CD], [y_cd, y_cd], '-', color='0.2', lw=1.6)
for x in (hi, hi - CD):
    ax.plot([x, x], [y_cd - 0.03, y_cd + 0.03], '-', color='0.2', lw=1.6)
ax.text(hi - CD / 2, y_cd + 0.05, f'CD = {CD:.3f}', ha='center', fontsize=8)

axis_y = 0.78
srt = sorted(RANKS.items(), key=lambda t: t[1])
left = srt[:3]; right = srt[3:]
for i, (name, r) in enumerate(left):
    y = 0.60 - 0.16 * i
    ax.plot([r, r], [axis_y, y], '-', color='0.25', lw=1)
    ax.plot([r, lo - 0.15], [y, y], '-', color='0.25', lw=1)
    ax.text(lo - 0.18, y, f'{name} ({r:.2f})', ha='left', va='center', fontsize=8.5,
            style='italic' if name in FRAC else 'normal')
for i, (name, r) in enumerate(right):
    y = 0.60 - 0.16 * i
    ax.plot([r, r], [axis_y, y], '-', color='0.25', lw=1)
    ax.plot([r, hi + 0.15], [y, y], '-', color='0.25', lw=1)
    ax.text(hi + 0.18, y, f'({r:.2f}) {name}', ha='right', va='center', fontsize=8.5,
            style='italic' if name in FRAC else 'normal')
ax.plot([lo, hi], [axis_y, axis_y], '-', color='0.2', lw=1.2)

cliques = [['Adam', 'FAdam', 'RMSProp', 'FRMSProp'], ['SGD', 'FSGD']]
for j, cl in enumerate(cliques):
    xs = [RANKS[n] for n in cl]
    y = axis_y - 0.075 * (j + 1)
    ax.plot([min(xs) - 0.04, max(xs) + 0.04], [y, y], '-', color='0.1', lw=3, solid_capstyle='round')
fig.tight_layout()
fig.savefig('fig_cd_diagram.pdf', bbox_inches='tight')
if '--png' in sys.argv:
    fig.savefig('fig_cd_diagram.png', dpi=300, bbox_inches='tight')
print('Listo: fig_cd_diagram.pdf')
