import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tensorflow as tf
from tensorflow import keras

from Datasource.DatasetsLoader import load_dataset
from model.fair_comparison import FairComparisonRunner, set_all_seeds

CONFIGS = {
 'IRIS': ('iris', {'sgd': (0.005, 0.1, 2), 'adam': (0.005, 0.8, 30), 'rmsprop': (0.001, 0.1, 2)}),
 'WINE': ('wine', {'sgd': (0.1, 0.1, 5), 'adam': (0.005, 0.7, 15), 'rmsprop': (0.01, 0.2, 3)}),
 'PARK': ('parkinsons', {'sgd': (0.001, 0.1, 2), 'adam': (0.005, 0.1, 2), 'rmsprop': (0.001, 0.1, 2)}),
 'WPBC': ('wpbc', {'sgd': (0.001, 0.1, 2), 'adam': (0.01, 0.1, 2), 'rmsprop': (0.0001, 0.95, 15)}),
 'SONAR': ('sonar', {'sgd': (0.1, 0.1, 2), 'adam': (0.001, 0.1, 2), 'rmsprop': (0.001, 0.1, 5)}),
 'SEEDS': ('seeds', {'sgd': (0.05, 0.1, 2), 'adam': (0.0005, 0.1, 2), 'rmsprop': (0.0005, 0.1, 2)}),
 'SPECTF': ('spectf_heart', {'sgd': (0.1, 0.1, 3), 'adam': (0.01, 0.1, 2), 'rmsprop': (0.001, 0.1, 2)}),
 'HEART': ('heart', {'sgd': (0.1, 0.4, 30), 'adam': (0.01, 0.2, 30), 'rmsprop': (0.005, 0.1, 8)}),
 'IONO': ('ionosphere', {'sgd': (0.1, 0.2, 8), 'adam': (0.005, 0.1, 2), 'rmsprop': (0.005, 0.1, 2)}),
 'WDBC': ('breast_cancer', {'sgd': (0.05, 0.1, 5), 'adam': (0.005, 0.3, 3), 'rmsprop': (0.01, 0.2, 2)}),
 'PIMA': ('diabetes', {'sgd': (0.005, 0.2, 30), 'adam': (0.0005, 0.1, 7), 'rmsprop': (0.0005, 0.1, 2)}),
 'RAISIN': ('raisin', {'sgd': (0.05, 0.1, 2), 'adam': (0.0005, 0.1, 2), 'rmsprop': (0.0005, 0.1, 2)}),
 'GERMAN': ('german_credit', {'sgd': (0.01, 0.1, 2), 'adam': (0.001, 0.1, 7), 'rmsprop': (0.001, 0.1, 2)}),
 'CMC': ('cmc', {'sgd': (0.1, 0.1, 2), 'adam': (0.001, 0.2, 3), 'rmsprop': (0.005, 0.1, 2)}),
 'YEAST': ('yeast', {'sgd': (0.05, 0.1, 2), 'adam': (0.0005, 0.2, 5), 'rmsprop': (0.001, 0.1, 3)}),
 'DIGITS': ('digits', {'sgd': (0.1, 0.1, 2), 'adam': (0.01, 0.3, 2), 'rmsprop': (0.005, 0.1, 5)}),
 'SEGM': ('segment', {'sgd': (0.1, 0.3, 3), 'adam': (0.005, 0.1, 2), 'rmsprop': (0.01, 0.2, 7)}),
 'RICE': ('rice', {'sgd': (0.005, 0.1, 2), 'adam': (0.0001, 0.2, 5), 'rmsprop': (0.0001, 0.1, 7)}),
 'SPAM': ('spambase', {'sgd': (0.1, 0.1, 2), 'adam': (0.01, 0.1, 10), 'rmsprop': (0.001, 0.1, 2)}),
 'PAGE': ('page_blocks', {'sgd': (0.1, 0.2, 2), 'adam': (0.005, 0.1, 2), 'rmsprop': (0.01, 0.4, 10)}),
 'OPTDIG': ('optdigits', {'sgd': (0.1, 0.1, 2), 'adam': (0.01, 0.4, 8), 'rmsprop': (0.005, 0.1, 2)}),
 'SATIM': ('satimage', {'sgd': (0.1, 0.3, 2), 'adam': (0.005, 0.2, 7), 'rmsprop': (0.001, 0.2, 2)}),
 'PENDIG': ('pendigits', {'sgd': (0.1, 0.1, 2), 'adam': (0.005, 0.1, 7), 'rmsprop': (0.005, 0.1, 2)}),
 'PHISH': ('phishing', {'sgd': (0.05, 0.1, 30), 'adam': (0.001, 0.2, 2), 'rmsprop': (0.005, 0.1, 2)}),
 'BEAN': ('dry_bean', {'sgd': (0.05, 0.1, 2), 'adam': (0.001, 0.5, 7), 'rmsprop': (0.0005, 0.5, 2)}),
 'HTRU2': ('htru2', {'sgd': (0.1, 0.1, 3), 'adam': (0.005, 0.1, 7), 'rmsprop': (0.001, 0.1, 5)}),
 'LETTER': ('letter_recognition', {'sgd': (0.1, 0.1, 2), 'adam': (0.001, 0.2, 2), 'rmsprop': (0.005, 0.2, 8)}),
}
MORPH_UNITS, BATCH, PATIENCE = 500, 32, 30
OUT = 'ablation_results'


def unit_volumes(model):
    w = model.morphological_layer.get_weights()
    wmin, wmax = np.asarray(w[0], np.float64), np.asarray(w[1], np.float64)
    edges = wmax - wmin
    ok = np.all(edges > 0, axis=1)
    v = np.prod(edges[ok], axis=1)
    return v, int((~ok).sum())


def evaluate(model, X, y, C):
    yhat = model(X.astype('float32'), training=False).numpy()
    pred = (yhat.ravel() > 0.5).astype(int) if C == 2 else yhat.argmax(1)
    return float((pred == y.astype(int)).mean())


def train(model, d, C, max_epochs, early):
    if C == 2:
        ytr = d['y_train'].astype('float32'); yva = d['y_val'].astype('float32')
    else:
        ytr = d['y_train'].astype('int64');   yva = d['y_val'].astype('int64')
    cbs = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE,
                                         restore_best_weights=True)] if early else []
    h = model.fit(d['X_train'].astype('float32'), ytr,
                  validation_data=(d['X_val'].astype('float32'), yva),
                  epochs=max_epochs, batch_size=BATCH, verbose=0, callbacks=cbs)
    return len(h.history['loss']), h.history


def run_pair(alias, fam, d, C, cfg, seed, max_epochs):
    eta, alpha, M = cfg
    out = {}
    for arm in ('es_base', 'es_frac', 'clip_base'):
        runner = FairComparisonRunner(morphological_units=MORPH_UNITS,
                                      num_classes=C, seed=seed)
        runner.prepare(d['X_train'])
        set_all_seeds(seed)
        if arm == 'es_frac':
            model = runner.create_fractional_model(fam, eta, alpha, M)
        elif arm == 'clip_base':
            model = runner.create_baseline_model(fam, eta)
            opt = {'sgd': keras.optimizers.SGD, 'adam': keras.optimizers.Adam,
                   'rmsprop': keras.optimizers.RMSprop}[fam](learning_rate=eta, clipnorm=1.0)
            model.compile(optimizer=opt)
        else:
            model = runner.create_baseline_model(fam, eta)
        ep, hist = train(model, d, C, max_epochs, early=(arm != 'clip_base'))
        v, ndeg = unit_volumes(model)
        out[arm] = dict(epochs=ep,
                        train_acc=hist['accuracy'][-1], val_acc=hist['val_accuracy'][-1],
                        test_acc=evaluate(model, d['X_test'], d['y_test'], C),
                        gap=hist['accuracy'][-1] - hist['val_accuracy'][-1],
                        vols=v, degenerate=ndeg)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=str, default=None)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-epochs', type=int, default=500)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for alias, (name, fams) in CONFIGS.items():
        if args.only and alias != args.only.upper():
            continue
        d = load_dataset(name)
        C = int(len(np.unique(np.concatenate([d['y_train'], d['y_val'], d['y_test']]))))
        for fam, cfg in fams.items():
            path = os.path.join(OUT, f'{alias}_{fam}_seed{args.seed}.npz')
            if os.path.exists(path):
                print(f'skip {alias}/{fam} (ya existe)'); continue
            print(f'== {alias} / {fam}  eta={cfg[0]} alpha={cfg[1]} M={cfg[2]} ==')
            r = run_pair(alias, fam, d, C, cfg, args.seed, args.max_epochs)
            np.savez(path, **{f'{a}_{k}': v for a, dd in r.items() for k, v in dd.items()})
            print('   ' + ' | '.join(f"{a}: ep={dd['epochs']} test={dd['test_acc']:.4f}"
                                     for a, dd in r.items()))
    print('Listo.')
