"""notebooks/*.ipynb dosyalarını buradaki hücre tanımlarından üretir.
Defter içeriği değişecekse burayı düzenleyip yeniden çalıştır: python tools/build_notebooks.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks")

HEADER = '''# Ortam: Colab'da Drive'ı bağlar; yerelde AAJM_ROOT ortam değişkenini (yoksa üst klasörü) kullanır.
import os, sys
try:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/AAJM_nhanes"
except ImportError:
    ROOT = os.environ.get("AAJM_ROOT", os.path.abspath(".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from yl import config as C
P = C.paths(ROOT)
print("ROOT:", ROOT)'''

LOAD_COHORT = '''train = pd.read_csv(f"{P['processed']}/cohort_train.csv")
test = pd.read_csv(f"{P['processed']}/cohort_test.csv")
split = pd.read_csv(f"{P['processed']}/split.csv") if os.path.exists(f"{P['processed']}/split.csv") else None
print(f"train n={len(train)}  test n={len(test)}")'''

NOTEBOOKS = {}

# ---------------------------------------------------------------- 00
NOTEBOOKS["00_setup"] = [
    ("md", """# 00 · Kurulum ve proje yapısı

Bu defter ortamı hazırlar ve her şeyin yerinde olduğunu kontrol eder. Diğer defterlerden önce **bir kez** çalıştır.

**Proje yapısı (Google Drive → `MyDrive/AAJM_nhanes/`)**
```
src/yl/          ortak modüller: config, data, models, conformal, metrics, plots
notebooks/       00 → 04 sıralı defterler
data/raw/        CDC'den indirilen XPT dosyaları (01 indirir)
data/processed/  kohort ve split dosyaları
models/          eğitilmiş modeller (joblib)
results/         makaledeki HER sayının geldiği CSV'ler
results/figures/ şekiller (png + pdf)
```

**Kurallar:** `SEED = 42` (`src/yl/config.py`). Ayarlar yalnızca `config.py`'de değişir. Test seti (2021–2023) yalnızca 02'nin son değerlendirme adımında ve 03–04'te kullanılır; hiperparametre seçimi asla ona bakmaz."""),
    ("code", HEADER),
    ("code", '''# Colab'da lightgbm / shap / statsmodels genellikle kurulu gelir; değilse kurar.
import importlib, subprocess
for pkg in ["lightgbm", "shap", "statsmodels"]:
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

import platform, sklearn, lightgbm, shap, statsmodels
versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__,
            "shap": shap.__version__, "statsmodels": statsmodels.__version__}
pd.Series(versions).to_csv(f"{P['results']}/env_versions.csv", header=["version"])
pd.Series(versions)'''),
    ("code", '''for k, v in P.items():
    print(f"{k:10s} {v}  ({len(os.listdir(v)) if os.path.isdir(v) else '-'} öğe)")
print("\\nSEED:", C.SEED, "| ALPHA:", C.ALPHA, "| modeller:", C.MODELS, "| birincil:", C.PRIMARY_MODEL)'''),
]

# ---------------------------------------------------------------- 01
NOTEBOOKS["01_cohort"] = [
    ("md", """# 01 · Kohort, harmonizasyon ve Tablo 1

- Eğitim: NHANES 2017–Mart 2020 (`P_*`), zamansal test: 2021–2023 (`*_L`).
- Dahil etme: ≥20 yaş, diyabet tanısı yok (`DIQ010 != 1`), HbA1c ölçülmüş.
- Hedef: HbA1c ≥ 5,7 (disglisemi); ikincil: ≥ 6,5 (tanısız diyabet).

**Çıktılar:** `data/processed/cohort_{train,test}.csv`, `results/flow_counts.csv` (Şekil 1 akış şeması), `results/table1_cohort.csv`, `results/harmonization_check.csv`."""),
    ("code", HEADER),
    ("code", '''from yl import data
cohorts, flows = {}, {}
for cycle in C.CYCLES:
    raw = data.load_raw(cycle, P["raw"])
    cohorts[cycle], flows[cycle] = data.build_cohort(raw, cycle)
    cohorts[cycle].to_csv(f"{P['processed']}/cohort_{cycle}.csv", index=False)
train, test = cohorts["train"], cohorts["test"]

flow = pd.DataFrame(flows)
flow.to_csv(f"{P['results']}/flow_counts.csv")
flow'''),
    ("code", '''# Hocanın raporuyla kontrol: eğitim 6821 / %35,8, test 4948 / %31,2
for name, d in cohorts.items():
    print(f"{name:5s} n={len(d)}  disglisemi={d.y.mean():.3f}  tanısız DM={d.y_dm.mean():.3f}")
assert len(train) == 6821 and len(test) == 4948, "Kohort boyutu rapordan farklı!"'''),
    ("md", """## Tablo 1

SMD (standartlaştırılmış ortalama farkı) iki döngü arasındaki dağılım kaymasını gösterir; |SMD| > 0,1 genellikle anlamlı fark kabul edilir. Bu sütun makalede "zamansal doğrulama gerçekten farklı bir popülasyonda yapıldı" iddiasını destekler."""),
    ("code", '''t1 = data.table1(train, test)
t1.to_csv(f"{P['results']}/table1_cohort.csv", index=False)
t1'''),
    ("md", """## Harmonizasyon kontrolü

- **Aile öyküsü (`MCQ300C`)** 2021–2023'te yok → yalnızca eğitim döngüsü içinde duyarlılık analizi (04).
- **Boş zaman aktivitesi:** eğitimde evet/hayır (`PAQ650` şiddetli, `PAQ665` orta), testte sıklık (`PAD810Q`, `PAD790Q`; >0 → evet). Eşleştirme makul ama **kod kitabından teyit edilmeli**: https://wwwn.cdc.gov/nchs/nhanes/

Aşağıda iki döngüdeki oranlar ve eksiklik karşılaştırılıyor. Oranlar çok farklıysa harmonizasyon şüphelidir."""),
    ("code", '''cols = ["vig_rec", "mod_rec", "fam_dm", "told_htn", "ever_smoke", "sedentary_min"]
hc = pd.DataFrame({
    "train_yes_%": [100 * train[c].mean() if c != "sedentary_min" else np.nan for c in cols],
    "test_yes_%": [100 * test[c].mean() if c != "sedentary_min" else np.nan for c in cols],
    "train_missing_%": [100 * train[c].isna().mean() for c in cols],
    "test_missing_%": [100 * test[c].isna().mean() for c in cols],
}, index=cols).round(1)
hc.to_csv(f"{P['results']}/harmonization_check.csv")
hc'''),
]

# ---------------------------------------------------------------- 02
NOTEBOOKS["02_models"] = [
    ("md", """# 02 · Modeller: pilot yeniden üretimi, CV ile ayar, zamansal test

1. Eğitim döngüsü **fit (%75)** ve **kalibrasyon (%25)** olarak bölünür. Kalibrasyon seti yalnızca konformal eşik için kullanılır (03).
2. Pilot yeniden üretilir: hocanın sayıları (AUROC 0,737 / 0,748) tutmalı.
3. LogReg, LightGBM ve MLP **yalnızca fit seti üzerinde** 5 katlı stratifiye CV ile ayarlanır.
4. Zamansal test: AUROC, AUPRC, Brier, kalibrasyon eğimi/kesişimi, 1000 tekrarlı bootstrap %95 GA → **Tablo 2**.
5. ROC + kalibrasyon + karar eğrisi → **Şekil 2**."""),
    ("code", HEADER),
    ("code", LOAD_COHORT),
    ("code", '''from sklearn.model_selection import train_test_split
# Pilotla aynı bölme: aynı sıra, aynı stratify, aynı SEED
fit_idx, cal_idx = train_test_split(np.arange(len(train)), test_size=C.CAL_FRAC,
                                    stratify=train.y, random_state=C.SEED)
split = pd.DataFrame({"SEQN": train.SEQN, "part": "fit"})
split.loc[cal_idx, "part"] = "cal"
split.to_csv(f"{P['processed']}/split.csv", index=False)
fit, cal = train.iloc[fit_idx], train.iloc[cal_idx]
print(split.part.value_counts().to_dict(), "| fit prev:", round(fit.y.mean(), 3), "cal prev:", round(cal.y.mean(), 3))'''),
    ("md", "## 2.1 Pilot yeniden üretimi"),
    ("code", '''from sklearn.metrics import roc_auc_score
from yl import models as M
feats = C.FEATURE_SETS["pilot"]
rep = []
for name in ["logreg", "lgbm"]:
    m = M.make_pilot_model(name).fit(fit[feats], fit.y)
    auc = roc_auc_score(test.y, m.predict_proba(test[feats])[:, 1])
    rep.append(dict(model=name, auroc_now=round(auc, 4), auroc_pilot=C.PILOT_REFERENCE[name],
                    diff=round(auc - C.PILOT_REFERENCE[name], 4)))
rep = pd.DataFrame(rep); rep.to_csv(f"{P['results']}/pilot_reproduction.csv", index=False)
rep'''),
    ("md", """## 2.2 Hiperparametre ayarı (yalnızca fit seti, 5 katlı CV)

Ana özellik seti `main`: pilottan farkı, "bilmiyorum/cevapsız" (7/9) cevaplarını 0 yerine **eksik** saymak ve etnisiteyi kategorik kodlamak (LogReg/MLP'de one-hot, LightGBM'de yerel kategorik). Seçim ölçütü **Brier skoru** (ayırt edicilik + kalibrasyon); AUROC da raporlanır. Colab CPU'da toplam birkaç dakika sürer."""),
    ("code", '''import json, joblib
FEATS = C.FEATURE_SETS["main"]
searches, cv_rows = {}, []
for name in C.MODELS:
    s = M.tune(name, FEATS, fit, fit.y.values)
    searches[name] = s
    pd.DataFrame(s.cv_results_).to_csv(f"{P['results']}/cv_results_{name}.csv", index=False)
    best = s.cv_results_
    i = s.best_index_
    cv_rows.append(dict(model=name, cv_auroc=best["mean_test_auroc"][i], cv_auroc_sd=best["std_test_auroc"][i],
                        cv_brier=-best["mean_test_brier"][i]))
    print(f"{name:7s} CV Brier={-best['mean_test_brier'][i]:.4f} | CV AUROC={best['mean_test_auroc'][i]:.4f} ± {best['std_test_auroc'][i]:.4f}")
best_params = {n: {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.best_params_.items()}
               for n, s in searches.items()}
with open(f"{P['results']}/best_params.json", "w") as f:
    json.dump(best_params, f, indent=2, default=float)
cv_table = pd.DataFrame(cv_rows); cv_table.to_csv(f"{P['results']}/cv_summary.csv", index=False)
cv_table.round(4)'''),
    ("md", "## 2.3 Son modeller ve olasılıklar\n\n`best_estimator_` fit setinin tamamında yeniden eğitilmiştir. Kalibrasyon ve test olasılıkları 03 ve 04 için kaydedilir."),
    ("code", '''probs_cal = pd.DataFrame({"SEQN": cal.SEQN.values, "y": cal.y.values})
probs_test = pd.DataFrame({"SEQN": test.SEQN.values, "y": test.y.values, "y_dm": test.y_dm.values})
for name, s in searches.items():
    m = s.best_estimator_
    joblib.dump(m, f"{P['models']}/{name}.joblib")
    probs_cal[name] = m.predict_proba(cal[FEATS])[:, 1]
    probs_test[name] = m.predict_proba(test[FEATS])[:, 1]
probs_cal.to_csv(f"{P['results']}/probs_cal.csv", index=False)
probs_test.to_csv(f"{P['results']}/probs_test.csv", index=False)
probs_test.describe().round(3)'''),
    ("md", "## 2.4 Tablo 2 — zamansal test performansı (%95 bootstrap GA)"),
    ("code", '''from yl import metrics as MT
y, y_dm = probs_test.y.values, probs_test.y_dm.values
long = []
for name in C.MODELS:
    ci = MT.performance_ci(y, probs_test[name].values, y_dm)
    long.append(ci.assign(model=name).rename_axis("metric").reset_index())
long = pd.concat(long)
long.to_csv(f"{P['results']}/table2_performance_long.csv", index=False)
table2 = long.assign(value=[MT.fmt_ci(e, l, h) for e, l, h in zip(long.estimate, long.ci_low, long.ci_high)]
                     ).pivot(index="model", columns="metric", values="value")
table2 = table2.loc[C.MODELS, ["auroc", "auprc", "brier", "cal_slope", "cal_intercept", "auroc_dm"]]
table2.to_csv(f"{P['results']}/table2_performance.csv")
table2'''),
    ("md", "## 2.5 Şekil 2 — ROC, kalibrasyon, karar eğrisi"),
    ("code", '''from yl import plots
fig = plots.fig_roc_cal_dca(y, {n: probs_test[n].values for n in C.MODELS})
plots.save(fig, P["figures"], "fig2_roc_cal_dca"); plt.show()
dca = pd.concat([MT.decision_curve(y, probs_test[n].values).assign(model=n) for n in C.MODELS])
dca.to_csv(f"{P['results']}/decision_curve.csv", index=False)'''),
]

# ---------------------------------------------------------------- 03
NOTEBOOKS["03_uncertainty"] = [
    ("md", """# 03 · Konformal triyaj, alt gruplar ve SHAP

- **Marjinal konformal:** genel kapsama ≥ 1-α garantisi (hocanın pilotu).
- **Mondrian (sınıf koşullu):** pozitif ve negatif sınıf için **ayrı ayrı** ≥ 1-α garantisi. Pilotta karar verilen kişilerde duyarlılık ~%37 idi; yani marjinal yöntem pozitifleri kaçırabiliyor. Mondrian bunu sınırlar ve klinik açıdan ana sonuç adayıdır.
- Kantil `method="higher"` ile hesaplanır (sonlu örnek garantisi).

**Çıktılar:** `conformal_main.csv`, `table3_conformal_tradeoff.csv`, `conformal_ci.csv`, `subgroup_*.csv`, `shap_importance.csv`, Şekil 3 ve ek şekiller."""),
    ("code", HEADER),
    ("code", LOAD_COHORT + '''
probs_cal = pd.read_csv(f"{P['results']}/probs_cal.csv")
probs_test = pd.read_csv(f"{P['results']}/probs_test.csv")
from yl import conformal as CF
yc, yt = probs_cal.y.values, probs_test.y.values'''),
    ("md", "## 3.1 α = 0,10'da marjinal vs Mondrian"),
    ("code", '''main = pd.DataFrame([dict(model=n, **CF.run(probs_cal[n].values, yc, probs_test[n].values, yt, C.ALPHA, m))
                     for n in C.MODELS for m in ["marginal", "mondrian"]])
main.to_csv(f"{P['results']}/conformal_main.csv", index=False)
main.round(3)'''),
    ("md", "## 3.2 Tablo 3 — α takası (tüm modeller, iki yöntem)"),
    ("code", '''from yl import plots
trade = pd.DataFrame([dict(model=n, **CF.run(probs_cal[n].values, yc, probs_test[n].values, yt, a, m))
                      for n in C.MODELS for m in ["marginal", "mondrian"] for a in C.ALPHAS])
trade.to_csv(f"{P['results']}/table3_conformal_tradeoff.csv", index=False)
fig = plots.fig_alpha_tradeoff(trade[trade.model == C.PRIMARY_MODEL], C.MODEL_LABELS[C.PRIMARY_MODEL])
plots.save(fig, P["figures"], "figS_alpha_tradeoff"); plt.show()
trade[trade.model == C.PRIMARY_MODEL].round(3)'''),
    ("md", "## 3.3 Birincil model için bootstrap GA (test seti yeniden örneklenir, eşikler sabit)"),
    ("code", '''from yl import metrics as MT
pc, pt = probs_cal[C.PRIMARY_MODEL].values, probs_test[C.PRIMARY_MODEL].values
ci = []
for m in ["marginal", "mondrian"]:
    q0, q1 = CF.fit(pc, yc, C.ALPHA, m)
    in0, in1 = CF.predict_sets(pt, q0, q1)
    b = MT.bootstrap(lambda i: CF.evaluate(in0[i], in1[i], yt[i]), len(yt))
    ci.append(b.assign(method=m).rename_axis("metric").reset_index())
ci = pd.concat(ci); ci.to_csv(f"{P['results']}/conformal_ci.csv", index=False)
ci.round(3)'''),
    ("md", "## 3.4 Alt grup kapsaması ve AUROC (cinsiyet, etnisite)\n\nGaranti marjinaldir; alt gruplarda bozulup bozulmadığı adillik paragrafının dayanağıdır."),
    ("code", '''from sklearn.metrics import roc_auc_score
meta = test[["SEQN", "sex", "ethn"]].merge(probs_test, on="SEQN")
meta["sex_lab"] = meta.sex.map({1: "Male", 2: "Female"})
meta["ethn_lab"] = meta.ethn.map(C.ETHN_LABELS)
rows = []
for m in ["marginal", "mondrian"]:
    q0, q1 = CF.fit(pc, yc, C.ALPHA, m)
    for var in ["sex_lab", "ethn_lab"]:
        for g, d in meta.groupby(var):
            in0, in1 = CF.predict_sets(d[C.PRIMARY_MODEL].values, q0, q1)
            rows.append(dict(method=m, variable=var.replace("_lab", ""), group=g, n=len(d),
                             prevalence=d.y.mean(), auroc=roc_auc_score(d.y, d[C.PRIMARY_MODEL]),
                             **CF.evaluate(in0, in1, d.y.values)))
sub = pd.DataFrame(rows); sub.to_csv(f"{P['results']}/subgroup_conformal.csv", index=False)
sub[["method", "variable", "group", "n", "prevalence", "auroc", "coverage", "coverage_pos", "refer_rate"]].round(3)'''),
    ("md", "## 3.5 Şekil 3 — SHAP (LightGBM, zamansal test)"),
    ("code", '''import joblib, shap
FEATS = C.FEATURE_SETS["main"]
pipe = joblib.load(f"{P['models']}/lgbm.joblib")
lgbm = pipe.named_steps["clf"]
Xte = pipe[:-1].transform(test[FEATS])   # etnisite yerel kategorik -> SHAP'ta tek değişken (kategoriler toplanmış)
sv = shap.TreeExplainer(lgbm).shap_values(Xte)
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
imp.rename("mean_abs_shap").to_csv(f"{P['results']}/shap_importance.csv")
fig = plots.fig_shap_summary(sv, test, FEATS)
plots.save(fig, P["figures"], "fig3_shap_summary"); plt.show()
Xnum = test[FEATS].astype(float)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, f in zip(ax, ["waist", "age"]):
    shap.dependence_plot(f, sv, Xnum, ax=a, show=False, interaction_index=None)
    a.set_xlabel(C.FEATURE_LABELS[f])
fig.tight_layout(); plots.save(fig, P["figures"], "figS_shap_dependence"); plt.show()
imp.round(4)'''),
]

# ---------------------------------------------------------------- 04
NOTEBOOKS["04_sensitivity"] = [
    ("md", """# 04 · Duyarlılık analizleri

1. **NHANES örnekleme ağırlıkları** (`WTMEC2YR`): ağırlıklı AUROC/AUPRC/Brier ve ağırlıklı konformal kapsama.
2. **Harmonize aktivite** değişkenleri eklendiğinde zamansal test performansı.
3. **Aile öyküsü** (yalnızca eğitim döngüsünde): eğitim döngüsü içinde 5 katlı CV ile var/yok karşılaştırması.
4. **Etnisitesiz model:** ırk/etnisite çıkarılınca ayrım ve konformal performans ne kadar değişiyor?
5. **Etnisiteye göre grup koşullu konformal:** her etnik grup × sınıf için ayrı eşik; NH Black grubundaki kapsama kaybı düzeliyor mu?
6. **Hocanın pilotu ile karşılaştırma:** AUROC artışının kaynağı ve kaçırılan pozitif oranı.

Sonuçlar değişmiyorsa makalede tek cümle; değişiyorsa bir paragraf."""),
    ("code", HEADER),
    ("code", LOAD_COHORT + '''
import json
probs_cal = pd.read_csv(f"{P['results']}/probs_cal.csv")
probs_test = pd.read_csv(f"{P['results']}/probs_test.csv")
best_params = json.load(open(f"{P['results']}/best_params.json"))
from yl import conformal as CF, metrics as MT, models as M'''),
    ("md", "## 4.1 Örnekleme ağırlıklı değerlendirme"),
    ("code", '''w = test.set_index("SEQN").loc[probs_test.SEQN, "wt_mec"].values
y, yc = probs_test.y.values, probs_cal.y.values
rows = []
for n in C.MODELS:
    p = probs_test[n].values
    for weighted in [False, True]:
        ww = w if weighted else None
        r = MT.performance(y, p, w=ww)
        r.update(CF.run(probs_cal[n].values, yc, p, y, C.ALPHA, "mondrian", w=ww))
        rows.append(dict(model=n, weighted=weighted, **{k: r[k] for k in ["auroc", "auprc", "brier", "coverage", "coverage_pos", "refer_rate"]}))
wt = pd.DataFrame(rows); wt.to_csv(f"{P['results']}/sens_weighted.csv", index=False)
wt.round(3)'''),
    ("md", "## 4.2 Harmonize aktivite değişkenleri (zamansal test)"),
    ("code", '''from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
# 02 ile birebir aynı bölme VE satır sırası (LightGBM/MLP satır sırasına duyarlıdır)
fit_idx, cal_idx = train_test_split(np.arange(len(train)), test_size=C.CAL_FRAC,
                                    stratify=train.y, random_state=C.SEED)
fit, cal, tst = train.iloc[fit_idx], train.iloc[cal_idx], test
assert (cal.SEQN.values == probs_cal.SEQN.values).all(), "Kalibrasyon seti 02 ile uyuşmuyor"
assert (tst.SEQN.values == probs_test.SEQN.values).all(), "Test seti 02 ile uyuşmuyor"

def get_probs(fs, n):
    """Ana set ('main') için 02'nin kayıtlı olasılıkları kullanılır (03 ile tek kaynak).
    Diğer özellik setleri aynı hiperparametre ve aynı satır sırasıyla yeniden eğitilir."""
    if fs == "main":
        return probs_cal[n].values, probs_test[n].values
    feats = C.FEATURE_SETS[fs]
    m = M.make_model(n, feats, **{k: tuple(v) if isinstance(v, list) else v for k, v in best_params[n].items()})
    m.fit(fit[feats], fit.y)
    return m.predict_proba(cal[feats])[:, 1], m.predict_proba(tst[feats])[:, 1]

# Kontrol: aynı sırayla yeniden eğitim 02'nin LightGBM modelini birebir üretmeli (~0)
feats = C.FEATURE_SETS["main"]
chk = M.make_model("lgbm", feats, **best_params["lgbm"]).fit(fit[feats], fit.y)
print("main/LightGBM yeniden üretim max |Δp| =", np.abs(chk.predict_proba(tst[feats])[:, 1] - probs_test.lgbm.values).max())

rows = []
for fs in ["main", "main_activity"]:
    for n in C.MODELS:
        rows.append(dict(feature_set=fs, model=n, test_auroc=roc_auc_score(tst.y, get_probs(fs, n)[1])))
act = pd.DataFrame(rows).pivot(index="model", columns="feature_set", values="test_auroc")
act["delta"] = act.main_activity - act.main
act.to_csv(f"{P['results']}/sens_activity.csv"); act.round(4)'''),
    ("md", "## 4.3 Aile öyküsü (yalnızca eğitim döngüsü, 5 katlı CV)"),
    ("code", '''from sklearn.model_selection import StratifiedKFold, cross_val_score
cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
rows = []
for fs in ["main", "main_famhx"]:
    feats = C.FEATURE_SETS[fs]
    for n in C.MODELS:
        m = M.make_model(n, feats, **{k: tuple(v) if isinstance(v, list) else v for k, v in best_params[n].items()})
        s = cross_val_score(m, train[feats], train.y, cv=cv, scoring="roc_auc")
        rows.append(dict(feature_set=fs, model=n, cv_auroc=s.mean(), cv_sd=s.std()))
fam = pd.DataFrame(rows); fam.to_csv(f"{P['results']}/sens_family_history.csv", index=False)
print("fam_dm eksik oranı (eğitim):", round(train.fam_dm.isna().mean(), 3))
fam.pivot(index="model", columns="feature_set", values="cv_auroc").round(4)'''),
    ("md", """## 4.4 Etnisitesiz model

Etnisite SHAP'ta yaştan sonra ikinci sırada çıktı ve test setinde dağılımı belirgin biçimde kaymış durumda. Klinik kullanımda ırk değişkeni tartışmalı olduğundan, aynı hiperparametrelerle etnisite olmadan eğitilen modeli karşılaştırıyoruz. Ayrım ölçüleri bootstrap GA ile, konformal sonuçlar Mondrian α = 0,10 ile raporlanır."""),
    ("code", '''rows = []
for fs in ["main", "main_no_ethn"]:
    for n in C.MODELS:
        pc, pt = get_probs(fs, n)
        ci = MT.performance_ci(tst.y.values, pt, n_boot=C.N_BOOT)
        cf = CF.run(pc, cal.y.values, pt, tst.y.values, C.ALPHA, "mondrian")
        rows.append(dict(feature_set=fs, model=n,
                         auroc=MT.fmt_ci(*ci.loc["auroc"]), brier=round(ci.loc["brier", "estimate"], 4),
                         cal_intercept=round(ci.loc["cal_intercept", "estimate"], 3),
                         **{k: round(cf[k], 3) for k in ["coverage", "coverage_pos", "refer_rate", "missed_pos_rate"]}))
noeth = pd.DataFrame(rows); noeth.to_csv(f"{P['results']}/sens_no_ethnicity.csv", index=False)
noeth'''),
    ("md", """## 4.5 Etnisiteye göre grup koşullu konformal (birincil model)

Marjinal ve sınıf koşullu (Mondrian) garanti alt gruplarda geçerli değildir; 03'te NH Black grubunda kapsama 0,79'a düştü. Burada eşikler **her etnik grup × sınıf** için kalibrasyon setinde ayrı hesaplanır. Bedeli: küçük gruplarda kalibrasyon örneği azdır, eşikler daha oynak olur (kalibrasyon n'leri tabloda)."""),
    ("code", '''pc, pt = probs_cal[C.PRIMARY_MODEL].values, probs_test[C.PRIMARY_MODEL].values
yc_, yt_ = cal.y.values, tst.y.values
assert (yc_ == probs_cal.y.values).all() and (yt_ == probs_test.y.values).all()
gc, gt = cal.ethn.values, tst.ethn.values
sets = {"mondrian": CF.predict_sets(pt, *CF.fit(pc, yc_, C.ALPHA, "mondrian")),
        "group_mondrian": CF.predict_sets_groupwise(pt, gt, CF.fit_groupwise(pc, yc_, gc, C.ALPHA, "mondrian"))}
rows = []
for method, (in0, in1) in sets.items():
    rows.append(dict(method=method, group="All", n_cal=len(yc_), n_cal_pos=int(yc_.sum()), n_test=len(yt_),
                     **CF.evaluate(in0, in1, yt_)))
    for g in np.unique(gt):
        m, mc = gt == g, gc == g
        rows.append(dict(method=method, group=C.ETHN_LABELS[int(g)], n_cal=int(mc.sum()),
                         n_cal_pos=int(yc_[mc].sum()), n_test=int(m.sum()), **CF.evaluate(in0[m], in1[m], yt_[m])))
grp = pd.DataFrame(rows); grp.to_csv(f"{P['results']}/sens_group_conformal.csv", index=False)
grp.pivot(index="group", columns="method", values=["coverage", "coverage_pos", "refer_rate"]).round(3)'''),
    ("md", """## 4.6 Hocanın pilotu ile karşılaştırma: ne değişti, neden daha iyi?

**A. AUROC'u adım adım ayrıştırma.** Her satır bir öncekine tek bir değişiklik ekler:
1. `pilot`: hocanın defteri (etnisite sayısal, 7/9 cevapları 0, varsayılan hiperparametreler)
2. `+ethn_onehot`: etnisite kategorik olur (LogReg/MLP'de one-hot, LightGBM'de yerel kategorik)
3. `+missing_7_9`: "bilmiyor/cevapsız" cevapları 0 değil eksik sayılır
4. `+tuned`: CV ile ayarlı hiperparametreler (= 02'nin son modeli)

**B. Konformal:** hocanın yöntemi (pilot modeli, marjinal, doğrusal ara değerli kantil) ile bizimkiler (ayarlı model; marjinal ve Mondrian, `higher` kantil). Pilotta pozitif sınıf kapsaması raporlanmamıştı."""),
    ("code", '''steps = {}
for n in ["logreg", "lgbm"]:
    fp = C.FEATURE_SETS["pilot"]
    m = M.make_pilot_model(n).fit(fit[fp], fit.y)
    steps[(n, "1_pilot")] = (m.predict_proba(cal[fp])[:, 1], m.predict_proba(tst[fp])[:, 1])
    m = M.make_model(n, fp).fit(fit[fp], fit.y)
    steps[(n, "2_+ethn_onehot")] = (None, m.predict_proba(tst[fp])[:, 1])
    fm = C.FEATURE_SETS["main"]
    m = M.make_model(n, fm).fit(fit[fm], fit.y)
    steps[(n, "3_+missing_7_9")] = (None, m.predict_proba(tst[fm])[:, 1])
    steps[(n, "4_+tuned")] = (probs_cal[n].values, probs_test[n].values)
dec = pd.DataFrame([dict(model=n, step=s, auroc=roc_auc_score(tst.y, p[1])) for (n, s), p in steps.items()])
dec["gain_vs_previous"] = dec.groupby("model").auroc.diff()
dec.to_csv(f"{P['results']}/pilot_vs_ours_auroc.csv", index=False)
print("Pilot yeniden üretim:", dec[dec.step == "1_pilot"].set_index("model").auroc.round(4).to_dict(), "| beklenen:", C.PILOT_REFERENCE)
display(dec.pivot(index="step", columns="model", values="auroc").round(4))

def pilot_conformal(p_cal, y_cal, p_test, y_test, alpha):
    """Hocanın defterindeki hali: np.quantile varsayılanı (doğrusal ara değer)."""
    s = CF.scores(p_cal, y_cal); n_ = len(s)
    q = float(np.quantile(s, min(1.0, np.ceil((n_ + 1) * (1 - alpha)) / n_)))
    return dict(method="pilot_marginal_linear", alpha=alpha, q0=q, q1=q, **CF.evaluate(*CF.predict_sets(p_test, q, q), y_test))

rows = []
for n in ["logreg", "lgbm"]:
    pc, pt = steps[(n, "1_pilot")]
    rows.append(dict(model=n, source="pilot", **pilot_conformal(pc, cal.y.values, pt, tst.y.values, C.ALPHA)))
    pc, pt = steps[(n, "4_+tuned")]
    for meth in ["marginal", "mondrian"]:
        rows.append(dict(model=n, source="ours", **CF.run(pc, cal.y.values, pt, tst.y.values, C.ALPHA, meth)))
cmp = pd.DataFrame(rows); cmp.to_csv(f"{P['results']}/pilot_vs_ours_conformal.csv", index=False)
cmp[["model", "source", "method", "coverage", "coverage_pos", "coverage_neg", "refer_rate", "missed_pos_rate", "acc_decided"]].round(3)'''),
    ("md", """## 4.7 Yalnızca yaşla kurulan model

SHAP'ta yaş açık ara en güçlü öngörücü. Hakemin "AUROC'un ne kadarı yalnızca yaştan geliyor?" sorusuna cevap: aynı fit setinde tek değişkenli lojistik regresyon, zamansal testte AUROC ve bootstrap %95 GA."""),
    ("code", '''from sklearn.linear_model import LogisticRegression
m_age = LogisticRegression().fit(fit[["age"]], fit.y)
p_age = m_age.predict_proba(tst[["age"]])[:, 1]
age_ci = MT.performance_ci(tst.y.values, p_age)
age_ci = age_ci.loc[["auroc"]].assign(model="age_only").rename_axis("metric").reset_index()
age_ci.to_csv(f"{P['results']}/sens_age_only.csv", index=False)
age_ci.round(3)'''),
    ("md", """## 4.8 Alt grup kapsamaları için %95 GA (hakem R1)

Mondrian (cinsiyet ve etnisite) ve etnisiteye göre koşullu kalibrasyon (etnisite) için kapsama, disglisemide kapsama ve yönlendirme oranına 1000 tekrarlı bootstrap GA. Eşikler sabit, yalnızca ilgili alt grubun doğrulama bireyleri yeniden örneklenir. Kalibrasyon ve doğrulama n'leri de verilir."""),
    ("code", '''sexlab = {1: "Male", 2: "Female"}
rows = []
for method, (in0, in1) in sets.items():
    groups = [("ethn", gt == g, gc == g, C.ETHN_LABELS[int(g)]) for g in np.unique(gt)]
    if method == "mondrian":
        groups = [("sex", tst.sex.values == s, cal.sex.values == s, sexlab[s]) for s in (2, 1)] + groups
    for var, m, mc, lab in groups:
        ii = np.where(m)[0]
        a0, a1, ay = in0[ii], in1[ii], yt_[ii]
        b = MT.bootstrap(lambda i: CF.evaluate(a0[i], a1[i], ay[i]), len(ii))
        row = dict(method=method, variable=var, group=lab, n_cal=int(mc.sum()), n_cal_pos=int(yc_[mc].sum()),
                   n_test=len(ii), n_test_pos=int(ay.sum()))
        for k in ["coverage", "coverage_pos", "coverage_neg", "refer_rate"]:
            row.update({k: b.loc[k, "estimate"], f"{k}_lo": b.loc[k, "ci_low"], f"{k}_hi": b.loc[k, "ci_high"]})
        rows.append(row)
sgci = pd.DataFrame(rows); sgci.to_csv(f"{P['results']}/subgroup_conformal_ci.csv", index=False)
sgci[["method", "group", "n_cal", "n_test", "coverage", "coverage_lo", "coverage_hi", "coverage_pos", "coverage_pos_lo", "coverage_pos_hi"]].round(3)'''),
]


def to_ipynb(cells):
    nb_cells = []
    for kind, src in cells:
        lines = src.splitlines(keepends=True)
        if kind == "md":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                             "outputs": [], "source": lines})
    return {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}, "colab": {"provenance": []}}}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        with open(os.path.join(OUT, name + ".ipynb"), "w", encoding="utf-8") as f:
            json.dump(to_ipynb(cells), f, ensure_ascii=False, indent=1)
        print("yazıldı:", name + ".ipynb")
