import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer, load_digits,
    make_moons, make_circles, make_classification, make_blobs
)


class DatasetLoader:
    
    AVAILABLE_DATASETS = [
        'two_moons', 'circles', 'blobs', 'xor', 'spiral',
        'iris2d', 'banknote2d', 'haberman2d', 'seeds2d', 'iris_hard2d',
        'iris', 'wine', 'breast_cancer', 'digits',
        'diabetes', 'heart', 'parkinsons',
        'ionosphere', 'sonar', 'seeds',
        'german_credit', 'spectf_heart', 'spambase',
        'magic_gamma', 'segment',
        'letter_recognition', 'pendigits', 'optdigits', 'satimage',
        'yeast', 'ecoli', 'cmc', 'dermatology',
        'pima', 'wpbc', 'qsar_biodeg', 'climate_model',
        'eeg_eye_state', 'musk_v1', 'hill_valley',
        'mushroom', 'tic_tac_toe', 'wine_quality', 'page_blocks',
        'htru2', 'rice', 'dry_bean', 'raisin', 'phishing', 'abalone',
        'noisy_moons', 'noisy_circles',
        'high_dim_easy', 'high_dim_hard'
    ]
    
    def __init__(self, val_size: float = 0.2, test_size: float = 0.2,
                 random_state: int = 42, scale: bool = True):
        if not 0 < val_size < 1:
            raise ValueError(f"val_size must be in (0, 1), got {val_size}")
        if not 0 < test_size < 1:
            raise ValueError(f"test_size must be in (0, 1), got {test_size}")
        if val_size + test_size >= 1:
            raise ValueError(
                f"val_size + test_size must be < 1, got "
                f"{val_size} + {test_size} = {val_size + test_size}"
            )

        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state
        self.scale = scale
        self.scaler = StandardScaler() if scale else None
    
    def load(self, name: str, n_samples: int = 1000, **kwargs) -> Dict:
        loader_map = {
            'two_moons': self._load_two_moons,
            'circles': self._load_circles,
            'blobs': self._load_blobs,
            'xor': self._load_xor,
            'iris2d': self._load_iris2d,
            'banknote2d': self._load_banknote2d,
            'haberman2d': self._load_haberman2d,
            'seeds2d': self._load_seeds2d,
            'iris_hard2d': self._load_iris_hard2d,
            'spiral': self._load_spiral,
            'iris': self._load_iris,
            'wine': self._load_wine,
            'breast_cancer': self._load_breast_cancer,
            'digits': self._load_digits,
            'diabetes': self._load_diabetes,
            'heart': self._load_heart,
            'parkinsons': self._load_parkinsons,
            'ionosphere': self._load_ionosphere,
            'sonar': self._load_sonar,
            'seeds': self._load_seeds,
            'german_credit': self._load_german_credit,
            'spectf_heart': self._load_spectf_heart,
            'spambase': self._load_spambase,
            'magic_gamma': self._load_magic_gamma,
            'segment': self._load_segment,
            'letter_recognition': self._load_letter_recognition,
            'pendigits':          self._load_pendigits,
            'optdigits':          self._load_optdigits,
            'satimage':           self._load_satimage,
            'yeast':              self._load_yeast,
            'ecoli':              self._load_ecoli,
            'cmc':                self._load_cmc,
            'dermatology':        self._load_dermatology,
            'pima':               self._load_pima,
            'wpbc':               self._load_wpbc,
            'qsar_biodeg':        self._load_qsar_biodeg,
            'climate_model':      self._load_climate_model,
            'eeg_eye_state':      self._load_eeg_eye_state,
            'musk_v1':            self._load_musk_v1,
            'hill_valley':        self._load_hill_valley,
            'mushroom':           self._load_mushroom,
            'tic_tac_toe':        self._load_tic_tac_toe,
            'wine_quality':       self._load_wine_quality,
            'page_blocks':        self._load_page_blocks,
            'htru2':              self._load_htru2,
            'rice':               self._load_rice,
            'dry_bean':           self._load_dry_bean,
            'raisin':             self._load_raisin,
            'phishing':           self._load_phishing,
            'abalone':            self._load_abalone,
            'noisy_moons': self._load_noisy_moons,
            'noisy_circles': self._load_noisy_circles,
            'high_dim_easy': self._load_high_dim_easy,
            'high_dim_hard': self._load_high_dim_hard,
        }
        
        if name not in loader_map:
            raise ValueError(f"Unknown dataset: {name}. Available: {self.AVAILABLE_DATASETS}")
        
        return loader_map[name](n_samples=n_samples, **kwargs)
    
    def _prepare_data(self, X: np.ndarray, y: np.ndarray, info: Dict) -> Dict:
        if hasattr(X, 'toarray'):
            X = X.toarray()

        X = np.asarray(X)

        try:
            X = X.astype(np.float64)
        except (ValueError, TypeError):
            from sklearn.preprocessing import OrdinalEncoder
            encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            X = encoder.fit_transform(X)
            X = X.astype(np.float64)

        if np.any(np.isnan(X)):
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy='mean')
            X = imputer.fit_transform(X)

        y = np.asarray(y)
        le = LabelEncoder()
        y = le.fit_transform(y)
        n_classes = len(le.classes_)

        if n_classes < 2:
            raise ValueError(
                f"Dataset '{info.get('name', '?')}' has only {n_classes} "
                f"class(es) after loading. This usually means the label "
                f"binarization rule did not match the raw label format "
                f"(e.g. comparing target=='2' when labels are integers or "
                f"different strings). Check the loader."
            )

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        val_size_relative = self.val_size / (1.0 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_relative,
            random_state=self.random_state,
            stratify=y_temp
        )

        all_classes = set(range(n_classes))
        for split_name, y_split in [('train', y_train), ('val', y_val), ('test', y_test)]:
            present = set(np.unique(y_split).tolist())
            missing = all_classes - present
            if missing:
                raise ValueError(
                    f"Dataset '{info.get('name', '?')}' split '{split_name}' "
                    f"is missing class(es) {sorted(missing)} "
                    f"(present: {sorted(present)}, expected: {sorted(all_classes)}). "
                    f"The split is too small or too imbalanced for stratification. "
                    f"Consider a larger split size or a dataset with more samples per class."
                )

        if self.scale:
            X_train = self.scaler.fit_transform(X_train)
            X_val   = self.scaler.transform(X_val)
            X_test  = self.scaler.transform(X_test)

            train_mean = np.abs(X_train.mean(axis=0)).max()
            train_std  = X_train.std(axis=0)
            nonconst = train_std > 1e-8
            std_dev_from_one = np.abs(train_std[nonconst] - 1.0).max() if nonconst.any() else 0.0
            assert train_mean < 1e-4, (
                f"Train mean not ~0 after scaling (max |mean|={train_mean:.2e}); "
                f"scaling failed for '{info.get('name', '?')}'."
            )
            assert std_dev_from_one < 1e-4, (
                f"Train std not ~1 after scaling (max |std-1|={std_dev_from_one:.2e}); "
                f"scaling failed for '{info.get('name', '?')}'."
            )

        X_train = X_train.astype(np.float32)
        X_val   = X_val.astype(np.float32)
        X_test  = X_test.astype(np.float32)

        if n_classes == 2:
            y_train = y_train.reshape(-1, 1).astype(np.float32)
            y_val   = y_val.reshape(-1, 1).astype(np.float32)
            y_test  = y_test.reshape(-1, 1).astype(np.float32)
        else:
            y_train = y_train.astype(np.int64)
            y_val   = y_val.astype(np.int64)
            y_test  = y_test.astype(np.int64)

        def _balance(y_arr):
            flat = y_arr.flatten()
            classes, counts = np.unique(flat, return_counts=True)
            return {int(c): int(n) for c, n in zip(classes, counts)}

        def _moments(X_arr):
            return {
                'mean_abs_max': float(np.abs(X_arr.mean(axis=0)).max()),
                'std_mean':     float(X_arr.std(axis=0).mean()),
            }

        info['n_train'] = len(X_train)
        info['n_val']   = len(X_val)
        info['n_test']  = len(X_test)
        info['n_features'] = X_train.shape[1]
        info['n_classes'] = n_classes
        info['class_balance_train'] = _balance(y_train)
        info['class_balance_val']   = _balance(y_val)
        info['class_balance_test']  = _balance(y_test)
        if self.scale:
            info['standardization'] = {
                'train': _moments(X_train),
                'val':   _moments(X_val),
                'test':  _moments(X_test),
            }

        return {
            'X_train': X_train,
            'X_val':   X_val,
            'X_test':  X_test,
            'y_train': y_train,
            'y_val':   y_val,
            'y_test':  y_test,
            'info':    info
        }

    def _fetch_openml_safe(self, name: str, version: int = 1):
        import os
        import time
        import pickle
        from sklearn.datasets import fetch_openml

        cache_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'openml_cache'
        )
        os.makedirs(cache_dir, exist_ok=True)

        safe_name = name.replace('/', '_').replace('\\', '_')
        cache_file = os.path.join(
            cache_dir, f"{safe_name}_v{version}_liac-arff.pkl"
        )

        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    X, y_raw = pickle.load(f)
                return X, y_raw
            except Exception as e:
                print(f"  (warning: cache file {cache_file} is corrupt: {e}. "
                      f"Deleting and re-fetching.)")
                try:
                    os.remove(cache_file)
                except OSError:
                    pass

        last_exc = None
        delays = [2, 4, 8]
        for attempt, delay in enumerate([0] + delays):
            if delay > 0:
                print(f"  (OpenML fetch retry {attempt}/{len(delays)} after "
                      f"{delay}s for '{name}')")
                time.sleep(delay)
            try:
                try:
                    data = fetch_openml(name=name, version=version,
                                        as_frame=False, parser='liac-arff')
                except TypeError:
                    data = fetch_openml(name=name, version=version,
                                        as_frame=False)
                try:
                    with open(cache_file, 'wb') as f:
                        pickle.dump((data.data, data.target), f)
                except Exception as e:
                    print(f"  (warning: could not write cache file {cache_file}: {e})")
                return data.data, data.target
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                is_network = any(s in msg for s in [
                    'http', '503', '502', '504', 'timeout', 'connection',
                    'temporarily', 'urlopen', 'network',
                ])
                if not is_network:
                    break

        raise RuntimeError(
            f"Could not fetch OpenML dataset '{name}' (version {version}) "
            f"after {len(delays) + 1} attempt(s): "
            f"{type(last_exc).__name__}: {last_exc}. "
            f"No local cache available at {cache_file}. "
            f"OpenML may be down (HTTP 503 is common). Try again later, or "
            f"manually place a (X, y_raw) pickle at the cache path above. "
            f"The previous code silently substituted synthetic data here, "
            f"which produces non-reproducible, non-publishable results."
        )

    def _fetch_ucirepo_safe(self, dataset_id: int, name_for_cache: str):
        import os
        import time
        import pickle

        cache_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'ucirepo_cache'
        )
        os.makedirs(cache_dir, exist_ok=True)
        safe_name = name_for_cache.replace('/', '_').replace('\\', '_')
        cache_file = os.path.join(cache_dir, f"{safe_name}_id{dataset_id}.pkl")

        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    X, y_raw = pickle.load(f)
                return X, y_raw
            except Exception as e:
                print(f"  (warning: cache file {cache_file} is corrupt: {e}. "
                      f"Deleting and re-fetching.)")
                try: os.remove(cache_file)
                except OSError: pass

        try:
            from ucimlrepo import fetch_ucirepo
        except ImportError:
            raise RuntimeError(
                "The 'ucimlrepo' package is required for UCI-Direct datasets "
                "(letter_recognition, pendigits, optdigits, satimage, yeast, "
                "ecoli, cmc, dermatology, pima, wpbc, qsar_biodeg, "
                "climate_model, eeg_eye_state, musk_v1, hill_valley). "
                "Install it once with:    pip install ucimlrepo"
            )

        import numpy as np
        last_exc = None
        delays = [2, 4, 8]
        for attempt, delay in enumerate([0] + delays):
            if delay > 0:
                print(f"  (UCI fetch retry {attempt}/{len(delays)} after "
                      f"{delay}s for id={dataset_id} '{name_for_cache}')")
                time.sleep(delay)
            try:
                ds = fetch_ucirepo(id=dataset_id)
                X = ds.data.features.values
                y_raw = ds.data.targets.iloc[:, 0].values
                try:
                    with open(cache_file, 'wb') as f:
                        pickle.dump((X, y_raw), f)
                except Exception as e:
                    print(f"  (warning: could not write cache file {cache_file}: {e})")
                return X, y_raw
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                is_network = any(s in msg for s in [
                    'http', '503', '502', '504', 'timeout', 'connection',
                    'temporarily', 'urlopen', 'network', 'connect',
                ])
                if not is_network:
                    break

        raise RuntimeError(
            f"Could not fetch UCI dataset id={dataset_id} ('{name_for_cache}') "
            f"after {len(delays) + 1} attempt(s): "
            f"{type(last_exc).__name__}: {last_exc}. "
            f"No local cache available at {cache_file}. "
            f"UCI's archive may be temporarily down. Try again later, or "
            f"manually place a (X, y_raw) pickle at the cache path above."
        )

    @staticmethod
    def _encode_categorical_features(X):
        from sklearn.preprocessing import LabelEncoder
        try:
            arr = np.asarray(X)
        except Exception:
            arr = np.asarray(X.values if hasattr(X, 'values') else X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

        if arr.dtype.kind in ('i', 'u', 'f'):
            return arr.astype(np.float32, copy=False)

        n, d = arr.shape
        out = np.empty((n, d), dtype=np.float32)
        for j in range(d):
            col = arr[:, j]
            try:
                out[:, j] = np.asarray(col, dtype=np.float64)
                continue
            except (ValueError, TypeError):
                pass
            str_col = np.array([
                'NA_MISSING' if (v is None or (isinstance(v, float) and np.isnan(v))
                                  or str(v).strip() in ('?', '', 'NA', 'nan'))
                else str(v)
                for v in col
            ])
            le = LabelEncoder()
            out[:, j] = le.fit_transform(str_col).astype(np.float32)
        return out

    def inspect_openml_target(self, name: str, version: int = 1):
        X, y_raw = self._fetch_openml_safe(name, version)
        y_arr = np.asarray(y_raw)
        cls, cnt = np.unique(y_arr, return_counts=True)
        print(f"  OpenML dataset    : {name} (v{version})")
        print(f"  target dtype      : {y_arr.dtype}")
        print(f"  target classes    : {dict(zip([str(c) for c in cls[:10]], cnt[:10].tolist()))}")
        try:
            shape = X.shape
        except AttributeError:
            shape = (len(X), '?')
        print(f"  feature shape     : {shape}")
        return X, y_raw

    @staticmethod
    def _binarize_explicit(y_raw, positive_label):
        y_raw = np.asarray(y_raw)
        candidates = positive_label if isinstance(positive_label, (list, tuple)) \
                     else [positive_label]

        attempts = []
        for cand in candidates:
            mask = (y_raw == cand)
            if mask.sum() == 0:
                mask = (y_raw.astype(str) == str(cand))
            if mask.sum() == 0:
                try:
                    pos_num = float(cand)
                    y_num = y_raw.astype(float)
                    mask = (y_num == pos_num)
                except (ValueError, TypeError):
                    pass

            n_pos = int(mask.sum())
            n_tot = int(len(y_raw))
            attempts.append((cand, n_pos))
            if 0 < n_pos < n_tot:
                return mask.astype(int)

        uniques = np.unique(y_raw)[:10]
        raise ValueError(
            f"None of the candidate positive labels produced a valid binary "
            f"split. Tried (label, n_matched): {attempts}. "
            f"The raw labels look like {uniques.tolist()} with dtype={y_raw.dtype}. "
            f"Use loader.inspect_openml_target(name, version) to see the actual "
            f"label format, then update the loader."
        )

    
    def _load_two_moons(self, n_samples: int = 1000, noise: float = 0.1, **kwargs) -> Dict:
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=self.random_state)
        info = {'name': 'Two Moons', 'type': 'synthetic', 'noise': noise}
        return self._prepare_data(X, y, info)
    
    def _load_circles(self, n_samples: int = 1000, noise: float = 0.1, **kwargs) -> Dict:
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=self.random_state)
        info = {'name': 'Circles', 'type': 'synthetic', 'noise': noise}
        return self._prepare_data(X, y, info)
    
    def _load_blobs(self, n_samples: int = 1000, centers: int = 2, **kwargs) -> Dict:
        X, y = make_blobs(n_samples=n_samples, centers=centers, random_state=self.random_state)
        info = {'name': 'Blobs', 'type': 'synthetic', 'centers': centers}
        return self._prepare_data(X, y, info)
    
    def _load_xor(self, n_samples: int = 1000, noise: float = 0.1, **kwargs) -> Dict:
        np.random.seed(self.random_state)
        n_per_class = n_samples // 4
        
        X1 = np.random.randn(n_per_class, 2) * 0.5 + np.array([0, 0])
        X2 = np.random.randn(n_per_class, 2) * 0.5 + np.array([2, 2])
        X3 = np.random.randn(n_per_class, 2) * 0.5 + np.array([0, 2])
        X4 = np.random.randn(n_per_class, 2) * 0.5 + np.array([2, 0])
        
        X = np.vstack([X1, X2, X3, X4])
        y = np.array([0] * n_per_class + [0] * n_per_class + [1] * n_per_class + [1] * n_per_class)
        
        X += np.random.randn(*X.shape) * noise
        
        info = {'name': 'XOR', 'type': 'synthetic', 'noise': noise}
        return self._prepare_data(X, y, info)
    

    @staticmethod
    def _top2_features(X, y):
        from sklearn.feature_selection import f_classif
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).flatten()
        Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        try:
            scores, _ = f_classif(Xc, y)
            scores = np.nan_to_num(scores, nan=-np.inf)
        except Exception:
            scores = Xc.var(axis=0)
        idx = np.argsort(scores)[::-1][:2]
        idx = np.sort(idx)
        return X[:, idx], idx

    def _load_iris2d(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(53, 'iris')
        X = np.asarray(X_raw, dtype=np.float64)
        y = np.asarray(y_raw).flatten()
        classes = [c for c in np.unique(y)][:2]
        mask = np.isin(y, classes)
        X, y = X[mask], y[mask]
        y = self._binarize_explicit(y, [classes[1]])
        X2, idx = self._top2_features(X, y)
        info = {'name': 'Iris-2D (setosa/versicolor)', 'type': 'UCI-2D',
                'feature_idx': idx.tolist()}
        return self._prepare_data(X2, y, info)

    def _load_banknote2d(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(267, 'banknote')
        X = np.asarray(X_raw, dtype=np.float64)
        y = self._binarize_explicit(np.asarray(y_raw).flatten(), ['1', 1])
        X2, idx = self._top2_features(X, y)
        info = {'name': 'Banknote-2D', 'type': 'UCI-2D',
                'feature_idx': idx.tolist()}
        return self._prepare_data(X2, y, info)

    def _load_haberman2d(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(43, 'haberman')
        X = np.asarray(X_raw, dtype=np.float64)
        y = self._binarize_explicit(np.asarray(y_raw).flatten(), ['2', 2])
        X2, idx = self._top2_features(X, y)
        info = {'name': 'Haberman-2D', 'type': 'UCI-2D',
                'feature_idx': idx.tolist()}
        return self._prepare_data(X2, y, info)

    def _load_seeds2d(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(236, 'seeds')
        X = np.asarray(X_raw, dtype=np.float64)
        y = np.asarray(y_raw).flatten()
        classes = [c for c in np.unique(y)]
        keep = [classes[0], classes[-1]]
        mask = np.isin(y, keep)
        X, y = X[mask], y[mask]
        y = self._binarize_explicit(y, [keep[1]])
        X2, idx = self._top2_features(X, y)
        info = {'name': 'Seeds-2D (Kama/Canadian)', 'type': 'UCI-2D',
                'feature_idx': idx.tolist()}
        return self._prepare_data(X2, y, info)

    def _load_iris_hard2d(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(53, 'iris')
        X = np.asarray(X_raw, dtype=np.float64)
        y = np.asarray(y_raw).flatten()
        classes = [c for c in np.unique(y)]
        keep = classes[1:3] if len(classes) >= 3 else classes[:2]
        mask = np.isin(y, keep)
        X, y = X[mask], y[mask]
        y = self._binarize_explicit(y, [keep[1]])
        X2, idx = self._top2_features(X, y)
        info = {'name': 'Iris-hard-2D (versicolor/virginica)', 'type': 'UCI-2D',
                'feature_idx': idx.tolist()}
        return self._prepare_data(X2, y, info)

    def _load_spiral(self, n_samples: int = 1000, noise: float = 0.5, **kwargs) -> Dict:
        np.random.seed(self.random_state)
        n_per_class = n_samples // 2
        
        theta1 = np.linspace(0, 4 * np.pi, n_per_class)
        r1 = theta1
        X1 = np.column_stack([r1 * np.cos(theta1), r1 * np.sin(theta1)])
        
        theta2 = np.linspace(0, 4 * np.pi, n_per_class)
        r2 = theta2
        X2 = np.column_stack([r2 * np.cos(theta2 + np.pi), r2 * np.sin(theta2 + np.pi)])
        
        X = np.vstack([X1, X2])
        y = np.array([0] * n_per_class + [1] * n_per_class)
        
        X += np.random.randn(*X.shape) * noise
        
        info = {'name': 'Spiral', 'type': 'synthetic', 'noise': noise}
        return self._prepare_data(X, y, info)
    
    def _load_noisy_moons(self, n_samples: int = 1000, **kwargs) -> Dict:
        return self._load_two_moons(n_samples=n_samples, noise=0.3)
    
    def _load_noisy_circles(self, n_samples: int = 1000, **kwargs) -> Dict:
        return self._load_circles(n_samples=n_samples, noise=0.2)
    
    
    def _load_iris(self, **kwargs) -> Dict:
        data = load_iris()
        X = data.data
        y = data.target
        info = {'name': 'Iris', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_wine(self, **kwargs) -> Dict:
        data = load_wine()
        X = data.data
        y = data.target
        info = {'name': 'Wine', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_breast_cancer(self, **kwargs) -> Dict:
        data = load_breast_cancer()
        X = data.data
        y = data.target
        info = {'name': 'Breast Cancer', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_digits(self, **kwargs) -> Dict:
        data = load_digits()
        X = data.data
        y = data.target
        info = {'name': 'Digits', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    
    def _load_diabetes(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('diabetes', version=1)
        y = self._binarize_explicit(y_raw, ['tested_positive', '1', 1])
        info = {'name': 'Pima Diabetes', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_heart(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('heart-statlog', version=1)
        y = self._binarize_explicit(y_raw, ['present', '2', 2])
        info = {'name': 'Heart Disease', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_parkinsons(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('parkinsons', version=1)
        y = np.asarray(y_raw)
        info = {'name': 'Parkinsons', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    
    def _load_ionosphere(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('ionosphere', version=1)
        y = self._binarize_explicit(y_raw, ['g', 'good', '1', 1])
        info = {'name': 'Ionosphere', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_sonar(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('sonar', version=1)
        y = self._binarize_explicit(y_raw, ['Mine', 'M', '1', 1])
        info = {'name': 'Sonar', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    
    def _load_seeds(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('seeds', version=1)
        y = np.asarray(y_raw)
        info = {'name': 'Seeds', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    
    def _load_german_credit(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('credit-g', version=1)
        y = self._binarize_explicit(y_raw, ['good', '1', 1])
        info = {'name': 'German Credit', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_spectf_heart(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('SPECTF', version=1)
        y = np.asarray(y_raw)
        info = {'name': 'SPECTF Heart', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_spambase(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('spambase', version=1)
        y = np.asarray(y_raw)
        info = {'name': 'Spambase', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_magic_gamma(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('MagicTelescope', version=1)
        y = self._binarize_explicit(y_raw, ['g', 'gamma', '1', 1])
        info = {'name': 'MAGIC Gamma', 'type': 'UCI'}
        return self._prepare_data(X, y, info)
    
    def _load_segment(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_openml_safe('segment', version=1)
        y = np.asarray(y_raw)
        info = {'name': 'Segment', 'type': 'UCI'}
        return self._prepare_data(X, y, info)


    def _load_letter_recognition(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(59, 'letter_recognition')
        info = {'name': 'Letter Recognition', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_pendigits(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(81, 'pendigits')
        info = {'name': 'Pendigits', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_optdigits(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(80, 'optdigits')
        info = {'name': 'Optdigits', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_satimage(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(146, 'satimage')
        info = {'name': 'Satimage', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_yeast(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(110, 'yeast')
        info = {'name': 'Yeast', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_ecoli(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(39, 'ecoli')
        info = {'name': 'Ecoli', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_cmc(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(30, 'cmc')
        info = {'name': 'CMC', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_dermatology(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(33, 'dermatology')
        info = {'name': 'Dermatology', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_pima(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(34, 'pima')
        info = {'name': 'Pima Diabetes (UCI)', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_wpbc(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(16, 'wpbc')
        y = self._binarize_explicit(y_raw, ['R', 'recur', '1', 1])
        info = {'name': 'WPBC (Prognostic)', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    def _load_qsar_biodeg(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(254, 'qsar_biodeg')
        y = self._binarize_explicit(y_raw, ['RB', 'ready', '1', 1])
        info = {'name': 'QSAR Biodegradation', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    def _load_climate_model(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(252, 'climate_model')
        info = {'name': 'Climate Model Crashes', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_eeg_eye_state(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(264, 'eeg_eye_state')
        info = {'name': 'EEG Eye State', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_musk_v1(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(74, 'musk_v1')
        info = {'name': 'Musk v1', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_hill_valley(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(166, 'hill_valley')
        info = {'name': 'Hill-Valley', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)


    def _load_mushroom(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(73, 'mushroom')
        X = self._encode_categorical_features(X_raw)
        y = self._binarize_explicit(np.asarray(y_raw), ['p', 'poisonous', '1', 1])
        info = {'name': 'Mushroom', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    def _load_tic_tac_toe(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(101, 'tic_tac_toe')
        X = self._encode_categorical_features(X_raw)
        y = self._binarize_explicit(np.asarray(y_raw), ['positive', '1', 1])
        info = {'name': 'Tic-Tac-Toe', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    def _load_wine_quality(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(186, 'wine_quality')
        X = self._encode_categorical_features(X_raw)
        info = {'name': 'Wine Quality', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw).astype(int), info)

    def _load_page_blocks(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(78, 'page_blocks')
        info = {'name': 'Page Blocks', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_htru2(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(372, 'htru2')
        info = {'name': 'HTRU2 Pulsar', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_rice(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(545, 'rice')
        y = self._binarize_explicit(np.asarray(y_raw), ['Cammeo', '1', 1])
        info = {'name': 'Rice (Cammeo/Osmancik)', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    def _load_dry_bean(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(602, 'dry_bean')
        info = {'name': 'Dry Bean', 'type': 'UCI-Direct'}
        return self._prepare_data(X, np.asarray(y_raw), info)

    def _load_raisin(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(850, 'raisin')
        y = self._binarize_explicit(np.asarray(y_raw), ['Besni', '1', 1])
        info = {'name': 'Raisin', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    def _load_phishing(self, **kwargs) -> Dict:
        X, y_raw = self._fetch_ucirepo_safe(327, 'phishing')
        y = self._binarize_explicit(np.asarray(y_raw), ['1', 1])
        info = {'name': 'Phishing Websites', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    def _load_abalone(self, **kwargs) -> Dict:
        X_raw, y_raw = self._fetch_ucirepo_safe(1, 'abalone')
        X = self._encode_categorical_features(X_raw)
        rings = np.asarray(y_raw).astype(int).flatten()
        y = np.zeros(rings.shape[0], dtype=int)
        y[(rings >= 9) & (rings <= 10)] = 1
        y[rings >= 11] = 2
        info = {'name': 'Abalone (age class)', 'type': 'UCI-Direct'}
        return self._prepare_data(X, y, info)

    
    def _load_high_dim_easy(self, n_samples: int = 1000, **kwargs) -> Dict:
        X, y = make_classification(
            n_samples=n_samples,
            n_features=50,
            n_informative=10,
            n_redundant=10,
            n_clusters_per_class=1,
            class_sep=1.5,
            random_state=self.random_state
        )
        info = {'name': 'High-Dim Easy', 'type': 'synthetic', 'n_features': 50}
        return self._prepare_data(X, y, info)
    
    def _load_high_dim_hard(self, n_samples: int = 1000, **kwargs) -> Dict:
        X, y = make_classification(
            n_samples=n_samples,
            n_features=50,
            n_informative=5,
            n_redundant=20,
            n_clusters_per_class=3,
            class_sep=0.5,
            flip_y=0.1,
            random_state=self.random_state
        )
        info = {'name': 'High-Dim Hard', 'type': 'synthetic', 'n_features': 50}
        return self._prepare_data(X, y, info)


def load_dataset(name: str, **kwargs) -> Dict:
    loader = DatasetLoader(**kwargs)
    return loader.load(name)


def get_all_datasets(n_samples: int = 1000, **kwargs) -> Dict[str, Dict]:
    loader = DatasetLoader(**kwargs)
    datasets = {}
    
    for name in DatasetLoader.AVAILABLE_DATASETS:
        try:
            datasets[name] = loader.load(name, n_samples=n_samples)
        except Exception as e:
            print(f"Warning: Could not load {name}: {e}")
    
    return datasets


def get_benchmark_datasets(**kwargs) -> Dict[str, Dict]:
    benchmark_names = [
        'two_moons', 'circles', 'xor', 'spiral',
        'iris', 'wine', 'breast_cancer',
        'high_dim_easy', 'high_dim_hard'
    ]
    
    loader = DatasetLoader(**kwargs)
    datasets = {}
    
    for name in benchmark_names:
        datasets[name] = loader.load(name, n_samples=1000)
    
    return datasets
