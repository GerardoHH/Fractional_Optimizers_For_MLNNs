OFFLINE_DATASETS = ["IRIS", "WINE", "WDBC", "DIGITS"]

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


PAPER_TABLE3 = {
    "IRIS":   {"sgd": (0.8667, 0.8667), "adam": (0.9333, 0.9333), "rmsprop": (0.9333, 0.9000)},
    "WINE":   {"sgd": (0.9167, 0.9167), "adam": (0.9167, 0.8333), "rmsprop": (1.0000, 1.0000)},
    "WDBC":   {"sgd": (0.8070, 0.8246), "adam": (0.9298, 0.9211), "rmsprop": (0.9211, 0.9386)},
    "DIGITS": {"sgd": (0.5333, 0.5361), "adam": (0.9250, 0.9306), "rmsprop": (0.9167, 0.9139)},
}

PAPER_TABLE4 = {
    "IRIS":   {"sgd": (2.4e-1, 2.4e-1), "adam": (5.0e-1, 2.5e-1), "rmsprop": (3.9e-1, 3.8e-1)},
    "WINE":   {"sgd": (1.4e-2, 1.3e-2), "adam": (1.7e+1, 2.4e-2), "rmsprop": (3.7e+1, 1.7e+1)},
    "WDBC":   {"sgd": (0.0,    0.0),    "adam": (3.4e12, 5.6e09), "rmsprop": (1.1e10, 9.2e09)},
    "DIGITS": {"sgd": (0.0,    0.0),    "adam": (1.7e24, 1.2e21), "rmsprop": (4.9e16, 8.3e14)},
}

PAPER_TABLE5 = {
    "sgd":     {"d_val_acc": -0.0050, "p_acc": 1.7e-2, "d_log10V": -0.027, "p_vol": 1.0e-2},
    "adam":    {"d_val_acc": +0.0000, "p_acc": 1.00,   "d_log10V": -0.824, "p_vol": 1.3e-7},
    "rmsprop": {"d_val_acc": +0.0000, "p_acc": 1.00,   "d_log10V": -0.345, "p_vol": 1.1e-4},
}

FAMILIES = ["sgd", "adam", "rmsprop"]
FAMILY_LABEL = {"sgd": "SGD/FSGD", "adam": "Adam/FAdam", "rmsprop": "RMSProp/FRMSProp"}
