"""Model tanımları, ön işleme ve hiperparametre arama uzayları."""
import lightgbm as lgb
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C

SEARCH_SPACES = {
    "logreg": {"clf__C": loguniform(1e-3, 1e2)},
    "lgbm": {
        "clf__n_estimators": randint(100, 1000),
        "clf__learning_rate": loguniform(0.01, 0.1),
        "clf__num_leaves": randint(7, 63),
        "clf__min_child_samples": randint(20, 200),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__subsample_freq": [1],
        "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__reg_lambda": loguniform(1e-2, 10),
    },
    "mlp": {
        "clf__hidden_layer_sizes": [(16,), (32,), (32, 16), (64, 32)],
        "clf__alpha": loguniform(1e-5, 1e-1),
        "clf__learning_rate_init": loguniform(1e-4, 1e-2),
    },
}


def make_preprocessor(features):
    """Sayısal: medyan doldurma + standartlaştırma; kategorik (etnisite): one-hot.
    Tüm dönüşümler pipeline içinde olduğundan yalnızca eğitim verisinde fit edilir (sızıntı yok)."""
    cat = [f for f in features if f in C.CATEGORICAL]
    num = [f for f in features if f not in cat]
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat),
    ])


def categorical_for_lgbm(X):
    """LightGBM için etnisiteyi sıralı sayı değil, yerel kategorik değişken (pandas category) yapar.
    Kategori listesi sabittir; böylece eğitim ve test setinde aynı kodlama kullanılır."""
    X = X.copy()
    for c in C.CATEGORICAL:
        if c in X:
            X[c] = pd.Categorical(X[c], categories=list(C.ETHN_LABELS))
    return X


def make_model(name, features, **params):
    """name: 'logreg' | 'lgbm' | 'mlp'. Tüm modeller 'clf' adımlı bir Pipeline döndürür."""
    if name == "logreg":
        m = Pipeline([("pre", make_preprocessor(features)),
                      ("clf", LogisticRegression(max_iter=5000))])
    elif name == "mlp":
        m = Pipeline([("pre", make_preprocessor(features)),
                      ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3,
                                            early_stopping=True, validation_fraction=0.15,
                                            n_iter_no_change=20, max_iter=500,
                                            random_state=C.SEED))])
    elif name == "lgbm":
        # LightGBM eksik değerleri kendisi işler; ölçeklendirme gerekmez. Etnisite yerel kategorik.
        m = Pipeline([("cat", FunctionTransformer(categorical_for_lgbm)),
                      ("clf", lgb.LGBMClassifier(**{**C.LGBM_DEFAULTS, "n_jobs": 1}))])
    else:
        raise ValueError(name)
    return m.set_params(**params)


def make_pilot_model(name):
    """Hocanın pilot scriptindeki modellerin birebir kopyası."""
    if name == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, C=1.0))
    return lgb.LGBMClassifier(**C.LGBM_DEFAULTS)


def tune(name, features, X, y, n_iter=None, n_jobs=-1):
    """Yalnızca verilen (fit) set üzerinde 5 katlı stratifiye CV ile rastgele arama.
    Seçim ölçütü Brier skoru (ayırt edicilik + kalibrasyon; konformal eşikler olasılıklara dayandığı için).
    AUROC da kaydedilir. (Yalnızca AUROC ile seçimde LightGBM az ağaçlı, kötü kalibre bir ayar seçiyordu.)"""
    search = RandomizedSearchCV(
        make_model(name, features), SEARCH_SPACES[name],
        n_iter=n_iter or C.N_ITER[name],
        scoring={"auroc": "roc_auc", "brier": "neg_brier_score"}, refit="brier",
        cv=StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED),
        random_state=C.SEED, n_jobs=n_jobs)
    search.fit(X[features], y)
    return search
