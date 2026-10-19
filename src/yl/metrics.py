"""Ayrım, kalibrasyon, bootstrap güven aralıkları ve karar eğrisi analizi."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config as C


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y, p):
    """Kalibrasyon eğimi (ideal 1) ve kesişimi / calibration-in-the-large (ideal 0)."""
    lp = _logit(p)
    fam = sm.families.Binomial()
    slope = sm.GLM(y, sm.add_constant(lp), family=fam).fit().params[1]
    intercept = sm.GLM(y, np.ones_like(lp), family=fam, offset=lp).fit().params[0]
    return float(slope), float(intercept)


def performance(y, p, y_dm=None, w=None):
    d = dict(auroc=roc_auc_score(y, p, sample_weight=w),
             auprc=average_precision_score(y, p, sample_weight=w),
             brier=brier_score_loss(y, p, sample_weight=w))
    if w is None:
        d["cal_slope"], d["cal_intercept"] = calibration_slope_intercept(y, p)
    if y_dm is not None:
        d["auroc_dm"] = roc_auc_score(y_dm, p, sample_weight=w)
    return d


def bootstrap(stat_fn, n, n_boot=C.N_BOOT, seed=C.SEED):
    """stat_fn(idx) -> dict. Yüzdelik %95 GA ile tahmin tablosu döndürür."""
    rng = np.random.default_rng(seed)
    point = pd.Series(stat_fn(np.arange(n)))
    reps = pd.DataFrame([stat_fn(rng.integers(0, n, n)) for _ in range(n_boot)])
    return pd.DataFrame({"estimate": point,
                         "ci_low": reps.quantile(0.025),
                         "ci_high": reps.quantile(0.975)})


def performance_ci(y, p, y_dm=None, n_boot=C.N_BOOT, seed=C.SEED):
    return bootstrap(lambda i: performance(y[i], p[i], None if y_dm is None else y_dm[i]),
                     len(y), n_boot, seed)


def decision_curve(y, p, thresholds=None):
    """Net fayda: TP/n - FP/n * pt/(1-pt). 'Herkese test' ve 'kimseye test' referanslarıyla."""
    thresholds = np.arange(0.05, 0.71, 0.01) if thresholds is None else thresholds
    n, prev = len(y), y.mean()
    rows = []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        odds = t / (1 - t)
        rows.append(dict(threshold=round(t, 2), net_benefit=tp / n - fp / n * odds,
                         treat_all=prev - (1 - prev) * odds, treat_none=0.0))
    return pd.DataFrame(rows)


def fmt_ci(est, lo, hi, d=3):
    return f"{est:.{d}f} ({lo:.{d}f}-{hi:.{d}f})"
