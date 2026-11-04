"""İkili sınıflandırma için split-conformal tahmin: marjinal ve Mondrian (sınıf koşullu).

Uygunsuzluk skoru s = 1 - p(gerçek sınıf). Bir sınıf k, 1 - p(k|x) <= q_k ise kümeye girer.
Küme {0} veya {1} -> karar; {0,1} -> laboratuvara yönlendir; {} (yalnızca Mondrian'da olası) -> yönlendir.
"""
import numpy as np


def scores(p, y):
    return np.where(y == 1, 1 - p, p)


def conformal_quantile(s, alpha):
    """ceil((n+1)(1-alpha))/n sonlu örnek düzeltmeli kantil; 'higher' garantiyi korur."""
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def fit(p_cal, y_cal, alpha, method="marginal"):
    """Eşikleri (q0, q1) döndürür. marginal: tek eşik; mondrian: her sınıf için ayrı eşik."""
    s = scores(p_cal, y_cal)
    if method == "marginal":
        q = conformal_quantile(s, alpha)
        return q, q
    if method == "mondrian":
        return conformal_quantile(s[y_cal == 0], alpha), conformal_quantile(s[y_cal == 1], alpha)
    raise ValueError(method)


def predict_sets(p, q0, q1):
    """Her kişi için (0 kümede mi, 1 kümede mi) boolean dizileri."""
    return p <= q0, (1 - p) <= q1


def evaluate(in0, in1, y, w=None):
    """Kapsama (genel ve sınıf bazında), yönlendirme oranı ve karar verilenlerde performans."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)

    def wmean(mask, sel=None):
        sel = np.ones(len(y), bool) if sel is None else sel
        return np.sum(w[sel] * mask[sel]) / np.sum(w[sel]) if sel.any() else np.nan

    size = in0.astype(int) + in1.astype(int)
    covered = np.where(y == 1, in1, in0)
    decided = size == 1
    pred = in1.astype(int)
    correct = pred == y
    return dict(
        coverage=wmean(covered),
        coverage_pos=wmean(covered, y == 1),
        coverage_neg=wmean(covered, y == 0),
        refer_rate=wmean(~decided),
        empty_rate=wmean(size == 0),
        acc_decided=wmean(correct, decided),
        sens_decided=wmean(pred == 1, decided & (y == 1)),
        spec_decided=wmean(pred == 0, decided & (y == 0)),
        missed_pos_rate=wmean(decided & (pred == 0), y == 1),  # pozitiflerin "negatif" denip geçilme oranı
        # Küme türlerinin oranları (hakem R1): yalnızca {0} testten kurtarır; {1} doğrulama testine,
        # {0,1} laboratuvara yönlendirilir. refer_rate = set01_rate + empty_rate.
        set0_rate=wmean(in0 & ~in1),
        set1_rate=wmean(in1 & ~in0),
        set01_rate=wmean(in0 & in1),
    )


def fit_groupwise(p_cal, y_cal, g_cal, alpha, method="mondrian"):
    """Grup koşullu konformal: her grup (ör. etnisite) için ayrı (q0, q1).
    method='mondrian' ile grup x sınıf koşullu garanti verir."""
    return {g: fit(p_cal[g_cal == g], y_cal[g_cal == g], alpha, method) for g in np.unique(g_cal)}


def predict_sets_groupwise(p, g, thresholds):
    in0, in1 = np.zeros(len(p), bool), np.zeros(len(p), bool)
    for grp, (q0, q1) in thresholds.items():
        m = g == grp
        in0[m], in1[m] = predict_sets(p[m], q0, q1)
    return in0, in1


def run(p_cal, y_cal, p_test, y_test, alpha, method="marginal", w=None):
    q0, q1 = fit(p_cal, y_cal, alpha, method)
    in0, in1 = predict_sets(p_test, q0, q1)
    return dict(method=method, alpha=alpha, q0=q0, q1=q1, **evaluate(in0, in1, y_test, w))
