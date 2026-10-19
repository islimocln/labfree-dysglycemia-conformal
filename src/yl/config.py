"""Tüm defterlerin paylaştığı tek ayar noktası. Bir değeri değiştirmek gerekirse yalnızca burada değiştir."""
import os

SEED = 42

# ---- Hedef tanımı
HBA1C_DYS = 5.7   # disglisemi (birincil hedef)
HBA1C_DM = 6.5    # tanısız diyabet (ikincil hedef)

# ---- Veri: eğitim = pandemi öncesi 2017-Mar 2020, zamansal test = 2021-2023
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{f}.xpt"
CYCLES = {
    "train": dict(yr=2017, pattern="P_{}", weight="WTMECPRP"),
    "test": dict(yr=2021, pattern="{}_L", weight="WTMEC2YR"),
}
MODULES = ["DEMO", "GHB", "BMX", "BPXO", "DIQ", "SMQ", "PAQ", "BPQ", "MCQ"]

# ---- Özellik setleri
MAIN_FEATURES = ["age", "male", "bmi", "waist", "sbp", "dbp", "told_htn", "ever_smoke",
                 "sedentary_min", "income_ratio", "educ", "ethn"]
FEATURE_SETS = {
    # Hocanın pilotuyla birebir aynı kodlama (7/9 cevapları 0 sayılır); yalnızca yeniden üretim için.
    "pilot": ["age", "male", "bmi", "waist", "sbp", "dbp", "told_htn_pilot", "ever_smoke_pilot",
              "sedentary_min", "income_ratio", "educ", "ethn"],
    # Ana analiz: 7/9 (bilmiyor/cevapsız) eksik değer kabul edilir.
    "main": MAIN_FEATURES,
    # Duyarlılık: döngüler arasında harmonize edilmiş boş zaman aktivitesi.
    "main_activity": MAIN_FEATURES + ["vig_rec", "mod_rec"],
    # Duyarlılık: aile öyküsü yalnızca eğitim döngüsünde var (iç doğrulama).
    "main_famhx": MAIN_FEATURES + ["fam_dm"],
    # Duyarlılık: ırk/etnisite olmadan (SHAP'ta 2. sırada; test setinde dağılımı kaymış).
    "main_no_ethn": [f for f in MAIN_FEATURES if f != "ethn"],
}
CATEGORICAL = ["ethn"]
ETHN_LABELS = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White",
               4: "NH Black", 6: "NH Asian", 7: "Other/Multi"}
# Şekillerde okunur değişken adları (Şekil 3 ve ek şekiller)
FEATURE_LABELS = {"age": "Age (years)", "male": "Male sex", "bmi": "BMI (kg/m²)",
                  "waist": "Waist circumference (cm)", "sbp": "Systolic BP (mm Hg)",
                  "dbp": "Diastolic BP (mm Hg)", "told_htn": "Self-reported hypertension",
                  "ever_smoke": "Ever smoker", "sedentary_min": "Sedentary time (min/day)",
                  "income_ratio": "Income-to-poverty ratio", "educ": "Education level",
                  "ethn": "Race/ethnicity"}

# ---- Modelleme
MODELS = ["logreg", "lgbm", "mlp"]
MODEL_LABELS = {"logreg": "Logistic regression", "lgbm": "LightGBM", "mlp": "MLP"}
PRIMARY_MODEL = "lgbm"
CAL_FRAC = 0.25           # eğitim döngüsünden konformal kalibrasyona ayrılan pay
CV_FOLDS = 5
N_ITER = {"logreg": 20, "lgbm": 40, "mlp": 20}
LGBM_DEFAULTS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                     subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
                     random_state=SEED)

# ---- Belirsizlik
ALPHA = 0.10
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.30]
N_BOOT = 1000

# Hocanın raporundaki pilot test AUROC değerleri (yeniden üretim kontrolü)
PILOT_REFERENCE = {"logreg": 0.7366, "lgbm": 0.7481}


def paths(root):
    """Proje klasör yapısı; eksik klasörleri oluşturur."""
    p = dict(
        root=root,
        raw=os.path.join(root, "data", "raw"),
        processed=os.path.join(root, "data", "processed"),
        models=os.path.join(root, "models"),
        results=os.path.join(root, "results"),
        figures=os.path.join(root, "results", "figures"),
    )
    for k, v in p.items():
        if k != "root":
            os.makedirs(v, exist_ok=True)
    return p
