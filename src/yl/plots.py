"""Makale şekilleri. Her fonksiyon figure döndürür; kaydetme defterde yapılır."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

from . import config as C
from .metrics import decision_curve


def save(fig, figures_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{figures_dir}/{name}.{ext}", dpi=300, bbox_inches="tight")


def fig_roc_cal_dca(y, probs):
    """Şekil 2: ROC, güvenilirlik diyagramı ve karar eğrisi. A4 tek sütunda okunabilsin diye
    2x2 düzen ve büyük yazı; dördüncü hücre ortak açıklama (legend) için kullanılır."""
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                         "xtick.labelsize": 12, "ytick.labelsize": 12})
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.5))
    ax = [axs[0, 0], axs[0, 1], axs[1, 0]]
    for name, p in probs.items():
        lab = C.MODEL_LABELS.get(name, name)
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{lab} (AUROC {roc_auc_score(y, p):.3f})")
        fo, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[1].plot(mp, fo, "o-", ms=4, label=lab)
        dca = decision_curve(y, p)
        ax[2].plot(dca.threshold, dca.net_benefit, label=lab)
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8)
    ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="A. ROC")
    ax[1].plot([0, 1], [0, 1], "k--", lw=.8)
    ax[1].set(xlabel="Predicted probability", ylabel="Observed proportion", title="B. Calibration")
    ax[2].plot(dca.threshold, dca.treat_all, "k:", lw=1, label="Test all")
    ax[2].axhline(0, color="k", lw=.8, label="Test none")
    ax[2].set(xlabel="Threshold probability", ylabel="Net benefit", title="C. Decision curve",
              ylim=(-0.05, max(0.05, y.mean() + 0.02)), xlim=(0.05, float(dca.threshold.max())))
    ax[2].set_xticks([0.05, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax[0].legend(frameon=False, fontsize=11, loc="lower right")
    handles, labels = ax[2].get_legend_handles_labels()
    axs[1, 1].axis("off")
    axs[1, 1].legend(handles, labels, frameon=False, fontsize=13, loc="center")
    fig.tight_layout()
    return fig


def fig_shap_summary(sv, X, features):
    """Şekil 3: SHAP özeti, okunur değişken adlarıyla. Etnisite kategorik olduğu için
    renk skalası anlamsızdır; değerleri NaN yapılarak gri çizilir (renk yalnızca sürekli/ikili
    değişkenler için anlam taşır)."""
    import shap
    Xp = X[features].astype(float).copy()
    for c in C.CATEGORICAL:
        if c in Xp:
            Xp[c] = float("nan")
    names = [C.FEATURE_LABELS.get(f, f) for f in features]
    shap.summary_plot(sv, Xp.values, feature_names=names, show=False)
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP value (impact on predicted log-odds of dysglycemia)")
    return fig


def fig_alpha_tradeoff(trade, model_label):
    """α'ya göre kapsama ve yönlendirme; marjinal ve Mondrian yan yana."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for a, method in zip(ax, ["marginal", "mondrian"]):
        t = trade[trade.method == method]
        a.plot(t.alpha, t.coverage, "s-", label="Coverage")
        a.plot(t.alpha, t.coverage_pos, "^-", label="Coverage (HbA1c >= 5.7%)")
        a.plot(t.alpha, t.refer_rate, "o-", label="Referred to lab")
        a.plot(t.alpha, 1 - t.alpha, "k--", lw=.8, label="Target 1 - α")
        a.set(xlabel="α", title=f"{method.capitalize()} conformal ({model_label})")
        a.legend(frameon=False, fontsize=8)
    ax[0].set_ylabel("Proportion")
    fig.tight_layout()
    return fig
