import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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

MORPH_UNITS, BATCH, EPOCHS = 500, 32, 500
OUT = 'multiseed_results'


def unit_volumes(model):
    w = model.morphological_layer.get_weights()
    wmin, wmax = np.asarray(w[0], np.float64), np.asarray(w[1], np.float64)
    edges = wmax - wmin
    ok = np.all(edges > 0, axis=1)
    return np.prod(edges[ok], axis=1), int((~ok).sum())


def evaluate(model, X, y, C):
    yhat = model(X.astype('float32'), training=False).numpy()
    pred = (yhat.ravel() > 0.5).astype(int) if C == 2 else yhat.argmax(1)
    return float((pred == y.astype(int)).mean())


def train(model, d, C):
    ytr = d['y_train'].astype('float32' if C == 2 else 'int64')
    yva = d['y_val'].astype('float32' if C == 2 else 'int64')
    h = model.fit(d['X_train'].astype('float32'), ytr,
                  validation_data=(d['X_val'].astype('float32'), yva),
                  epochs=EPOCHS, batch_size=BATCH, verbose=0)
    return h.history


def run_pair(fam, d, C, cfg, seed):
    eta, alpha, M = cfg
    out = {}
    for arm in ('base', 'frac'):
        runner = FairComparisonRunner(morphological_units=MORPH_UNITS,
                                      num_classes=C, seed=seed)
        runner.prepare(d['X_train'])
        set_all_seeds(seed)
        model = (runner.create_fractional_model(fam, eta, alpha, M) if arm == 'frac'
                 else runner.create_baseline_model(fam, eta))
        hist = train(model, d, C)
        v, ndeg = unit_volumes(model)
        out[arm] = dict(train_acc=hist['accuracy'][-1], val_acc=hist['val_accuracy'][-1],
                        test_acc=evaluate(model, d['X_test'], d['y_test'], C),
                        gap=hist['accuracy'][-1] - hist['val_accuracy'][-1],
                        epochs=len(hist['loss']), vols=v, degenerate=ndeg)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--only', type=str, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    todo = [(a, n, f, c) for a, (n, fams) in CONFIGS.items()
            for f, c in fams.items() if not args.only or a == args.only.upper()]
    total = len(todo) * len(args.seeds)
    done = 0
    for alias, name, fam, cfg in todo:
        d = load_dataset(name)
        C = int(len(np.unique(np.concatenate([d['y_train'], d['y_val'], d['y_test']]))))
        for seed in args.seeds:
            done += 1
            path = os.path.join(OUT, f'{alias}_{fam}_seed{seed}.npz')
            if os.path.exists(path):
                print(f'[{done}/{total}] skip {alias}/{fam}/s{seed}'); continue
            print(f'[{done}/{total}] {alias}/{fam}/s{seed}  eta={cfg[0]} alpha={cfg[1]} M={cfg[2]}')
            r = run_pair(fam, d, C, cfg, seed)
            np.savez(path, **{f'{a}_{k}': v for a, dd in r.items() for k, v in dd.items()})
            print('        base: test=%.4f | frac: test=%.4f' %
                  (r['base']['test_acc'], r['frac']['test_acc']))
    print('Campana multi-semilla completa.')
