"""NHANES indirme, birleştirme, kohort oluşturma ve Tablo 1."""
import os
import urllib.request

import numpy as np
import pandas as pd

from . import config as C


def fetch(cycle, module, raw_dir):
    """XPT dosyasını yoksa CDC'den indirir, DataFrame olarak döndürür."""
    f = C.CYCLES[cycle]["pattern"].format(module)
    path = os.path.join(raw_dir, f + ".xpt")
    if not os.path.exists(path):
        url = C.BASE_URL.format(yr=C.CYCLES[cycle]["yr"], f=f)
        print("indiriliyor:", url)
        urllib.request.urlretrieve(url, path + ".part")   # yarım kalan indirme tam dosya sanılmasın
        os.replace(path + ".part", path)
    df = pd.read_sas(path, format="xport")
    # read_sas XPT'deki 0'ı ~5.4e-79 olarak okur; gerçek sıfıra çevir.
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0.0)
    return df


def load_raw(cycle, raw_dir):
    """Döngünün tüm modüllerini SEQN üzerinden DEMO'ya sol birleştirir."""
    dfs = [fetch(cycle, m, raw_dir) for m in C.MODULES]
    df = dfs[0]
    for d in dfs[1:]:
        df = df.merge(d, on="SEQN", how="left")
    return df


def _col(df, name):
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def _yes(s):
    """NHANES evet/hayır: 1=evet, 2=hayır; 7/9 (cevapsız/bilmiyor) ve boş -> NaN."""
    return s.map({1.0: 1.0, 2.0: 0.0})


def _any_freq(s):
    """Sıklık sorusu (2021-2023 PAD790Q/PAD810Q): >0 ise 1; 7777/9999 -> NaN."""
    s = s.where(s < 7777)
    return pd.Series(np.where(s.isna(), np.nan, (s > 0).astype(float)), index=s.index)


def build_cohort(raw, cycle):
    """Dahil etme ölçütlerini uygular, hedefleri ve laboratuvarsız özellikleri üretir.

    Döndürür: (kohort DataFrame, akış şeması sayıları dict)
    """
    flow = {"nhanes_participants": len(raw)}
    df = raw[raw["RIDAGEYR"] >= 20]
    flow["age_20_plus"] = len(df)
    df = df[df["DIQ010"] != 1]          # NaN DIQ010 dışlanmaz (pilotla aynı)
    flow["no_diagnosed_diabetes"] = len(df)
    df = df[df["LBXGH"].notna()].copy()
    flow["hba1c_available"] = len(df)

    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int).values}, index=df.index)
    out["hba1c"] = df["LBXGH"]
    out["y"] = (df["LBXGH"] >= C.HBA1C_DYS).astype(int)
    out["y_dm"] = (df["LBXGH"] >= C.HBA1C_DM).astype(int)

    out["age"] = df["RIDAGEYR"]
    out["male"] = (df["RIAGENDR"] == 1).astype(float)
    out["bmi"] = df["BMXBMI"]
    out["waist"] = df["BMXWAIST"]
    out["sbp"] = df[[c for c in df.columns if c.startswith("BPXOSY")]].mean(axis=1)
    out["dbp"] = df[[c for c in df.columns if c.startswith("BPXODI")]].mean(axis=1)
    out["told_htn"] = _yes(df["BPQ020"])
    out["ever_smoke"] = _yes(df["SMQ020"])
    out["sedentary_min"] = df["PAD680"].where(df["PAD680"] < 7777)
    out["income_ratio"] = df["INDFMPIR"]
    out["educ"] = df["DMDEDUC2"].where(df["DMDEDUC2"] <= 5)
    out["ethn"] = df["RIDRETH3"]

    # Pilot kodlaması (yalnızca yeniden üretim kontrolü için)
    out["told_htn_pilot"] = (df["BPQ020"] == 1).astype(float)
    out["ever_smoke_pilot"] = (df["SMQ020"] == 1).astype(float)

    # Harmonize boş zaman aktivitesi -- kod kitabından doğrulanmalı
    if cycle == "train":
        out["vig_rec"] = _yes(_col(df, "PAQ650"))
        out["mod_rec"] = _yes(_col(df, "PAQ665"))
    else:
        out["vig_rec"] = _any_freq(_col(df, "PAD810Q"))
        out["mod_rec"] = _any_freq(_col(df, "PAD790Q"))
    out["fam_dm"] = _yes(_col(df, "MCQ300C"))     # 2021-2023'te yok -> tamamen NaN
    out["told_prediabetes"] = _yes(df["DIQ160"])

    # Analiz meta verisi
    out["sex"] = df["RIAGENDR"]
    out["wt_mec"] = df[C.CYCLES[cycle]["weight"]]
    out["psu"] = df["SDMVPSU"]
    out["strata"] = df["SDMVSTRA"]
    out["cycle"] = cycle
    return out.reset_index(drop=True), flow


def _smd(a, b):
    """Standartlaştırılmış ortalama farkı (dağılım kaymasının ölçüsü)."""
    a, b = a.dropna(), b.dropna()
    sd = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / sd if sd > 0 else np.nan


def table1(train, test):
    """Kohort özellikleri: eğitim vs zamansal test, eksik oranı ve SMD ile."""
    cont = {"age": "Age, years", "bmi": "BMI, kg/m2", "waist": "Waist circumference, cm",
            "sbp": "Systolic BP, mmHg", "dbp": "Diastolic BP, mmHg",
            "sedentary_min": "Sedentary time, min/day", "income_ratio": "Income-to-poverty ratio",
            "hba1c": "HbA1c, %"}
    binary = {"male": "Male", "told_htn": "Told hypertension", "ever_smoke": "Ever smoker (>=100 cig.)",
              "told_prediabetes": "Told prediabetes", "y": "Dysglycemia (HbA1c >= 5.7%)",
              "y_dm": "Undiagnosed diabetes (HbA1c >= 6.5%)"}
    rows = [dict(variable="N", train=f"{len(train)}", test=f"{len(test)}", smd=np.nan,
                 missing_train=np.nan, missing_test=np.nan)]

    def miss(s):
        return round(100 * s.isna().mean(), 1)

    for k, lab in cont.items():
        a, b = train[k], test[k]
        rows.append(dict(variable=lab, train=f"{a.mean():.1f} ({a.std():.1f})",
                         test=f"{b.mean():.1f} ({b.std():.1f})", smd=_smd(a, b),
                         missing_train=miss(a), missing_test=miss(b)))
    for k, lab in binary.items():
        a, b = train[k], test[k]
        rows.append(dict(variable=lab + ", %", train=f"{100 * a.mean():.1f}",
                         test=f"{100 * b.mean():.1f}", smd=_smd(a, b),
                         missing_train=miss(a), missing_test=miss(b)))
    for code, lab in C.ETHN_LABELS.items():
        a, b = (train["ethn"] == code).astype(float), (test["ethn"] == code).astype(float)
        rows.append(dict(variable=f"Race/ethnicity: {lab}, %", train=f"{100 * a.mean():.1f}",
                         test=f"{100 * b.mean():.1f}", smd=_smd(a, b),
                         missing_train=np.nan, missing_test=np.nan))
    t = pd.DataFrame(rows)
    t["smd"] = t["smd"].round(3)
    return t
