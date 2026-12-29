"""
feature_extraction.py — Canonical feature pipeline, mirroring pathos.ipynb exactly.

This module is the single source of truth for feature extraction in deployment.
Any change to the extraction logic must be reflected in the notebook and vice versa.

Feature vector layout (132 features):
    ECG  : 20  (15 time + 5 spectral)
    EDA  : 23  (15 time + 5 spectral + 3 SCR)
    EMG  : 20  (15 time + 5 spectral)
    Resp : 20  (15 time + 5 spectral)
    Temp : 20  (15 time + 5 spectral)
    ACC_mag : 20  (15 time + 5 spectral)
    ACC_axes:  6  (mean+std for x, y, z)
    ACC_corr:  3  (xy, xz, yz Pearson r)
    ─────────────────────────────────────
    Total   : 132
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from scipy import stats

# ── Canonical sampling rate (matches WESAD chest device) ─────────────────────
WESAD_FS   = 700
WIN_SEC    = 60
WIN_N      = WIN_SEC * WESAD_FS   # 42 000 samples
STEP_N     = WIN_N // 2           # 50% overlap

BASE_LBL   = 1   # WESAD raw label: baseline
STRESS_LBL = 2   # WESAD raw label: TSST stress

# ── Feature name components ───────────────────────────────────────────────────
_T_NAMES = [
    'mean', 'std', 'min', 'max', 'range', 'median', 'iqr',
    'p10', 'p90', 'rms', 'skew', 'kurt', 'mad', 'zcr', 'slope',
]
_F_NAMES = ['pow', 'peak_hz', 'centroid', 'entropy', 'rolloff']

# ── Filter coefficients (built once at import time for WESAD_FS) ─────────────
def _sos_bp(lo, hi, fs, order=4):
    nyq = fs / 2.0
    return butter(order, [lo / nyq, hi / nyq], btype='band', output='sos')

def _sos_lp(cut, fs, order=4):
    nyq = fs / 2.0
    return butter(order, cut / nyq, btype='low', output='sos')

_ECG_SOS  = _sos_bp(0.5,  40,  WESAD_FS)
_EDA_SOS  = _sos_lp(5,    WESAD_FS)
_EMG_SOS  = _sos_bp(20,  300,  WESAD_FS)
_RESP_SOS = _sos_bp(0.1,  0.8, WESAD_FS, order=2)
_ACC_SOS  = _sos_bp(0.3,  20,  WESAD_FS)


# ── Signal preprocessing ──────────────────────────────────────────────────────

def preprocess(chest: dict) -> dict:
    """Filter raw WESAD chest signals.

    Parameters
    ----------
    chest : dict
        Raw chest signals from the WESAD pickle file.
        Keys: 'ECG', 'EDA', 'EMG', 'Resp', 'Temp', 'ACC'

    Returns
    -------
    dict with the same keys; all values are float64 numpy arrays.
    """
    def _clean(arr: np.ndarray) -> np.ndarray:
        return np.nan_to_num(arr.flatten().astype(float),
                             nan=0.0, posinf=0.0, neginf=0.0)

    acc_raw = chest['ACC'].astype(float)
    for i in range(3):
        acc_raw[:, i] = np.nan_to_num(acc_raw[:, i],
                                      nan=0.0, posinf=0.0, neginf=0.0)

    return dict(
        ECG  = sosfiltfilt(_ECG_SOS,  _clean(chest['ECG'])),
        EDA  = sosfiltfilt(_EDA_SOS,  _clean(chest['EDA'])),
        EMG  = sosfiltfilt(_EMG_SOS,  _clean(chest['EMG'])),
        Resp = sosfiltfilt(_RESP_SOS, _clean(chest['Resp'])),
        Temp = _clean(chest['Temp']),
        ACC  = np.column_stack([
            sosfiltfilt(_ACC_SOS, acc_raw[:, i]) for i in range(3)
        ]),
    )


# ── Feature extraction primitives ────────────────────────────────────────────

def _time(x: np.ndarray) -> list:
    """15 time-domain statistics for a 1-D array."""
    n     = len(x)
    zcr   = float(np.sum((x[:-1] * x[1:]) < 0) / max(n - 1, 1))
    slope = float(np.polyfit(np.arange(n), x, 1)[0]) if np.std(x) > 1e-12 else 0.0
    return [
        float(np.mean(x)),
        float(np.std(x)),
        float(np.min(x)),
        float(np.max(x)),
        float(np.ptp(x)),
        float(np.median(x)),
        float(np.percentile(x, 75) - np.percentile(x, 25)),
        float(np.percentile(x, 10)),
        float(np.percentile(x, 90)),
        float(np.sqrt(np.mean(x ** 2))),
        float(stats.skew(x)),
        float(stats.kurtosis(x)),
        float(np.mean(np.abs(np.diff(x)))),
        zcr,
        slope,
    ]


def _freq(x: np.ndarray, fs: float = WESAD_FS) -> list:
    """5 spectral features via Welch PSD estimate."""
    nperseg = min(2048, len(x) // 2)
    f, psd  = welch(x, fs=fs, nperseg=nperseg)
    tot     = np.sum(psd) + 1e-12
    norm    = psd / tot
    cs      = np.cumsum(psd)
    ri      = min(int(np.searchsorted(cs, 0.85 * cs[-1])), len(f) - 1)
    return [
        float(tot),
        float(f[int(np.argmax(psd))]),
        float(np.dot(f, norm)),
        float(-np.dot(norm, np.log(norm + 1e-12))),
        float(f[ri]),
    ]


def _scr(eda: np.ndarray) -> list:
    """3 skin-conductance response proxy features."""
    mu    = np.mean(eda)
    above = eda > mu
    pk    = np.where(
        above[1:-1] & (eda[1:-1] > eda[:-2]) & (eda[1:-1] > eda[2:])
    )[0] + 1
    if len(pk) == 0:
        return [0, 0.0, 0.0]
    amps = eda[pk] - mu
    return [len(pk), float(np.mean(amps)), float(np.sum(amps))]


# ── Main featurize ────────────────────────────────────────────────────────────

def featurize(w: dict, fs: float = WESAD_FS) -> tuple:
    """Build the 132-element feature vector from a preprocessed window dict.

    Parameters
    ----------
    w : dict
        Keys: 'ECG', 'EDA', 'EMG', 'Resp', 'Temp' (1-D arrays of length WIN_N)
              'ACC' (shape WIN_N × 3)
    fs : float
        Sampling frequency used for spectral features. Must match the rate at
        which w was sampled. Default is WESAD_FS = 700 Hz.

    Returns
    -------
    fv    : np.ndarray, shape (132,), dtype float32
    names : list[str] — feature name for each element (same order)
    """
    fv, fn = [], []

    for sig in ('ECG', 'EDA', 'EMG', 'Resp', 'Temp'):
        x = w[sig]
        fv += _time(x) + _freq(x, fs=fs)
        fn += [f'{sig}_{n}' for n in _T_NAMES] + [f'{sig}_{n}' for n in _F_NAMES]

    fv += _scr(w['EDA'])
    fn += ['EDA_scr_count', 'EDA_scr_mean_amp', 'EDA_scr_total_amp']

    acc = w['ACC']
    mag = np.linalg.norm(acc, axis=1)
    fv += _time(mag) + _freq(mag, fs=fs)
    fn += [f'ACC_mag_{n}' for n in _T_NAMES] + [f'ACC_mag_{n}' for n in _F_NAMES]

    for i, ax in enumerate(('x', 'y', 'z')):
        fv += [float(np.mean(acc[:, i])), float(np.std(acc[:, i]))]
        fn += [f'ACC_{ax}_mean', f'ACC_{ax}_std']

    for (i, a), (j, b) in [
        ((0, 'x'), (1, 'y')),
        ((0, 'x'), (2, 'z')),
        ((1, 'y'), (2, 'z')),
    ]:
        r = float(np.corrcoef(acc[:, i], acc[:, j])[0, 1])
        fv.append(0.0 if np.isnan(r) else r)
        fn.append(f'ACC_{a}{b}_corr')

    return np.array(fv, dtype=np.float32), fn


# ── Canonical feature name list (generated once at import) ───────────────────
_dummy_w = {k: np.zeros(WIN_N) for k in ('ECG', 'EDA', 'EMG', 'Resp', 'Temp')}
_dummy_w['ACC'] = np.zeros((WIN_N, 3))
_, FEATURE_NAMES = featurize(_dummy_w)
N_FEATURES = len(FEATURE_NAMES)   # must be 132

assert N_FEATURES == 132, f"Expected 132 features, got {N_FEATURES}"


# ── Window extraction from a loaded WESAD subject ────────────────────────────

def extract_windows(chest: dict, labels: np.ndarray,
                    win_n: int = WIN_N, step_n: int = STEP_N,
                    purity_thr: float = 0.95) -> tuple:
    """Slide window over one subject's data and return feature matrix + labels.

    Only windows where ≥purity_thr of samples share the same label AND that
    label is BASE_LBL or STRESS_LBL are included.

    Returns
    -------
    X : np.ndarray, shape (n_windows, 132), float32
    y : np.ndarray, shape (n_windows,), int   — 0=baseline, 1=stress
    """
    proc = preprocess(chest)
    n    = len(labels)
    rows, lbls = [], []

    for s in range(0, n - win_n + 1, step_n):
        e              = s + win_n
        wlbl           = labels[s:e]
        vals, cnts     = np.unique(wlbl, return_counts=True)
        maj            = int(vals[np.argmax(cnts)])
        if float(np.max(cnts)) / win_n < purity_thr:
            continue
        if maj not in (BASE_LBL, STRESS_LBL):
            continue
        win = {k: proc[k][s:e] for k in ('ECG', 'EDA', 'EMG', 'Resp', 'Temp')}
        win['ACC'] = proc['ACC'][s:e]
        fv, _ = featurize(win)
        rows.append(fv)
        lbls.append(0 if maj == BASE_LBL else 1)   # remap to binary

    X = np.nan_to_num(np.vstack(rows), nan=0.0, posinf=0.0, neginf=0.0) \
        if rows else np.empty((0, N_FEATURES), dtype=np.float32)
    y = np.array(lbls, dtype=int)
    return X, y
