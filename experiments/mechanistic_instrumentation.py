import os, sys, argparse, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from Datasource.DatasetsLoader import load_dataset
from model.dendral.MLNN import BaselineMLNN
from model.fractional.FactionalCalculus import FractionalCalculus as FC

RUNS = [
    ('WINE',   'wine',      0.005,  0.7, 15),
    ('YEAST',  'yeast',     0.0005, 0.2,  5),
    ('OPTDIG', 'optdigits', 0.01,   0.4,  8),
    ('BEAN',   'dry_bean',  0.001,  0.5,  7),
]
MORPH_UNITS = 500
BATCH       = 32
SEED        = 42
COLOR = {'morph': '#D55E00', 'linear': '#0072B2'}

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'figure.dpi': 110})


def flat(grads):
    return tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def acf(x, max_lag=40):
    x = np.asarray(x, np.float64); x = x - x.mean()
    v = (x * x).mean()
    return np.array([1.0] + [(x[:-k] * x[k:]).mean() / v for k in range(1, max_lag + 1)])


def run_one(alias, name, eta, alpha, M, epochs, save_png):
    tf.random.set_seed(SEED); np.random.seed(SEED)
    d = load_dataset(name)
    Xtr, ytr = d['X_train'].astype('float32'), d['y_train']
    C = int(len(np.unique(np.concatenate([d['y_train'], d['y_val'], d['y_test']]))))
    model = BaselineMLNN(morphological_units=MORPH_UNITS, num_classes=C)
    _ = model(Xtr[:2])

    if C == 2:
        loss_fn = tf.keras.losses.BinaryCrossentropy()
        ytr_t = ytr.astype('float32').reshape(-1, 1)
    else:
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
        ytr_t = ytr.astype('int64')

    blocks = {'morph':  model.morphological_layer.trainable_variables,
              'linear': model.output_layer.trainable_variables}
    all_vars = blocks['morph'] + blocks['linear']
    nm = len(blocks['morph'])

    omega = FC.compute_gl_weights(alpha, M).astype(np.float64)
    S_M, L2 = float(omega.sum()), float(np.sqrt((omega ** 2).sum()))
    opt = tf.keras.optimizers.Adam(learning_rate=eta)

    buf  = {b: collections.deque(maxlen=M - 1) for b in blocks}
    prev = {b: {'g': None, 'f': None} for b in blocks}
    u    = {}
    log  = {b: {k: [] for k in ('ng', 'nf', 'cg', 'cf', 'pg', 'pf')} for b in blocks}

    ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr_t)) \
                        .shuffle(len(Xtr), seed=SEED).batch(BATCH)
    for ep in range(epochs):
        for xb, yb in ds:
            with tf.GradientTape() as tape:
                loss = loss_fn(yb, model(xb, training=True))
            grads = tape.gradient(loss, all_vars)
            raw = {'morph': flat(grads[:nm]).numpy().astype(np.float64),
                   'linear': flat(grads[nm:]).numpy().astype(np.float64)}
            filt = {}
            for b in blocks:
                g = raw[b]
                f = omega[0] * g
                for j, past in enumerate(buf[b], start=1):
                    f = f + omega[j] * past
                filt[b] = f
                if b not in u:
                    rng = np.random.default_rng(SEED)
                    v = rng.normal(size=g.shape); u[b] = v / np.linalg.norm(v)
                L = log[b]
                L['ng'].append(np.linalg.norm(g)); L['nf'].append(np.linalg.norm(f))
                L['cg'].append(cosine(g, prev[b]['g']) if prev[b]['g'] is not None else np.nan)
                L['cf'].append(cosine(f, prev[b]['f']) if prev[b]['f'] is not None else np.nan)
                L['pg'].append(float(u[b] @ g)); L['pf'].append(float(u[b] @ f))
                prev[b] = {'g': g, 'f': f}
                buf[b].appendleft(g)
            flat_all = np.concatenate([filt['morph'], filt['linear']])
            out, i = [], 0
            for v_ in all_vars:
                n = int(np.prod(v_.shape))
                out.append(tf.constant(flat_all[i:i + n].reshape(v_.shape), tf.float32)); i += n
            opt.apply_gradients(zip(out, all_vars))
        if (ep + 1) % 25 == 0:
            print(f'  [{alias}] epoca {ep+1}/{epochs}')

    np.savez(f'mechanistic_{alias}.npz', omega=omega, S_M=S_M, L2=L2,
             **{f'{b}_{k}': np.array(log[b][k]) for b in blocks for k in log[b]})

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))
    steps_ep = max(1, len(log['morph']['ng']) // epochs)
    for b in blocks:
        r = np.array(log[b]['nf']) / np.maximum(np.array(log[b]['ng']), 1e-30)
        med = [np.median(r[i:i + steps_ep]) for i in range(0, len(r), steps_ep)]
        axes[0].plot(med, color=COLOR[b], lw=1.2, label=f'{b} block')
    axes[0].axhline(S_M, ls='--', color='0.3', lw=1)
    axes[0].axhline(L2, ls=':', color='0.3', lw=1)
    axes[0].text(0.98, S_M, r'$S_M$ (persistent)', ha='right', va='bottom',
                 fontsize=7, color='0.25', transform=axes[0].get_yaxis_transform())
    axes[0].text(0.98, L2, r'$\|c\|_2$ (white noise)', ha='right', va='bottom',
                 fontsize=7, color='0.25', transform=axes[0].get_yaxis_transform())
    axes[0].set_xlabel('epoch'); axes[0].set_ylabel(r'$\|\tilde g\|/\|g\|$ (median per epoch)')
    axes[0].legend(frameon=False, fontsize=7.5)

    b = 'morph'
    for key, lab, col in [('cg', 'raw $g_t$', '0.45'), ('cf', r'filtered $\tilde g_t$', COLOR[b])]:
        c = np.array(log[b][key])
        med = [np.nanmedian(c[i:i + steps_ep]) for i in range(0, len(c), steps_ep)]
        axes[1].plot(med, color=col, lw=1.2, label=lab)
    axes[1].axhline(0, color='0.85', lw=0.7)
    axes[1].set_xlabel('epoch'); axes[1].set_ylabel(r'$\cos(\cdot_t,\cdot_{t-1})$  (morph block)')
    axes[1].legend(frameon=False, fontsize=7.5)

    axes[2].plot(acf(log[b]['pg']), color='0.45', lw=1.2, label='raw')
    axes[2].plot(acf(log[b]['pf']), color=COLOR[b], lw=1.2, label='filtered')
    axes[2].axhline(0, color='0.85', lw=0.7)
    axes[2].set_xlabel('lag (iterations)'); axes[2].set_ylabel('gradient ACF (morph block)')
    axes[2].legend(frameon=False, fontsize=7.5)

    fig.suptitle(f'{alias} - FAdam ' + r'$(\alpha{=}%g,\ M{=}%d)$' % (alpha, M), fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f'fig_mechanistic_{alias}.pdf', bbox_inches='tight')
    if save_png:
        fig.savefig(f'fig_mechanistic_{alias}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    rm = np.median(np.array(log['morph']['nf']) / np.maximum(np.array(log['morph']['ng']), 1e-30))
    rl = np.median(np.array(log['linear']['nf']) / np.maximum(np.array(log['linear']['ng']), 1e-30))
    print(f'  {alias}: razon mediana morph={rm:.3f}  linear={rl:.3f}  |  S_M={S_M:.3f}  ||c||2={L2:.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--png', action='store_true')
    ap.add_argument('--only', type=str, default=None, help='alias unico, p.ej. WINE')
    args = ap.parse_args()
    for alias, name, eta, alpha, M, in RUNS:
        if args.only and alias != args.only.upper():
            continue
        print(f'== {alias} ==')
        run_one(alias, name, eta, alpha, M, args.epochs, args.png)
    print('Listo.')
