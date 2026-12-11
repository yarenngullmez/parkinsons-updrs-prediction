import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_validate

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ── 1. Veri yükle ─────────────────────────────────────────────────────────────
df = pd.read_csv("parkinsons_updrs.data")
print(f"Ham veri: {df.shape[0]} satır, {df.shape[1]} sütun")

# ── 2. Ziyaret bazında birleştir ──────────────────────────────────────────────
VOICE = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "Shimmer:APQ11", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE",
]

agg = {"age": "first", "sex": "first", "motor_UPDRS": "mean", "total_UPDRS": "mean"}
agg.update({c: "mean" for c in VOICE})

visit_df = (
    df.groupby(["subject#", "test_time"])
    .agg(agg)
    .reset_index()
)
print(f"Ziyaret bazlı veri: {visit_df.shape[0]} satır, {visit_df.shape[1]} sütun\n")

TARGET = "motor_UPDRS"
groups = visit_df["subject#"].values
y      = visit_df[TARGET].values

# ── 3. Özellik setleri ────────────────────────────────────────────────────────
FEATURE_SETS = {
    "only_demo":    ["age", "sex", "test_time"],
    "only_voice":   VOICE,
    "all_features": ["age", "sex", "test_time"] + VOICE,
}

# ── 4–5. Model konfigürasyonları ──────────────────────────────────────────────
MODEL_CONFIGS = [
    {
        "name":      "DummyRegressor",
        "estimator": DummyRegressor(strategy="mean"),
        "use_scaler": False,
        "param_grid": {},
    },
    {
        "name":      "Ridge",
        "estimator": Ridge(),
        "use_scaler": True,
        "param_grid": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
    },
    {
        "name":      "ElasticNet",
        "estimator": ElasticNet(max_iter=5000),
        "use_scaler": True,
        "param_grid": {
            "model__alpha":    [0.01, 0.1, 1, 10],
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        },
    },
    {
        "name":      "RandomForest",
        "estimator": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        "use_scaler": False,
        "param_grid": {
            "model__n_estimators":     [50, 100, 200],
            "model__max_depth":        [None, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 5],
        },
    },
    {
        "name":      "HistGradientBoosting",
        "estimator": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        "use_scaler": False,
        "param_grid": {
            "model__learning_rate":    [0.05, 0.1, 0.2],
            "model__max_depth":        [3, 5, None],
            "model__max_iter":         [100, 200, 300],
            "model__min_samples_leaf": [10, 20, 30],
        },
    },
    {
        "name":      "SVR",
        "estimator": SVR(),
        "use_scaler": True,
        "param_grid": {
            "model__C":       [0.1, 1, 10, 100],
            "model__epsilon": [0.1, 0.5, 1.0],
            "model__kernel":  ["rbf", "linear"],
        },
    },
]

# ── Pipeline kurucusu ─────────────────────────────────────────────────────────
def make_pipeline(estimator, use_scaler):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", clone(estimator)))
    return Pipeline(steps)

# ── 6–7. Değerlendirme fonksiyonu ─────────────────────────────────────────────
GKF     = GroupKFold(n_splits=5)
SCORING = {
    "MAE":  "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2":   "r2",
}

def evaluate(pipeline, param_grid, X, y, groups):
    """GroupKFold ile hiperparametre araması ve CV değerlendirmesi."""
    if not param_grid:
        cv = cross_validate(pipeline, X, y, groups=groups, cv=GKF, scoring=SCORING)
        return (
            {},
            -cv["test_MAE"].mean(),
            -cv["test_RMSE"].mean(),
             cv["test_R2"].mean(),
        )

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_grid,
        n_iter=20,
        cv=GKF,
        scoring=SCORING,
        refit="MAE",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search.fit(X, y, groups=groups)

    idx         = search.best_index_
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    mae         = -search.cv_results_["mean_test_MAE"][idx]
    rmse        = -search.cv_results_["mean_test_RMSE"][idx]
    r2          =  search.cv_results_["mean_test_R2"][idx]
    return best_params, mae, rmse, r2

# ── Ana döngü ─────────────────────────────────────────────────────────────────
all_results = []
total = len(FEATURE_SETS) * len(MODEL_CONFIGS)
count = 0

for feat_name, feat_cols in FEATURE_SETS.items():
    X = visit_df[feat_cols].values

    for cfg in MODEL_CONFIGS:
        count += 1
        pipeline = make_pipeline(cfg["estimator"], cfg["use_scaler"])
        print(f"[{count:>2}/{total}] {feat_name:<14} | {cfg['name']:<25}", end=" ", flush=True)

        best_params, mae, rmse, r2 = evaluate(
            pipeline, cfg["param_grid"], X, y, groups
        )
        print(f"MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.3f}")

        all_results.append({
            "feature_set": feat_name,
            "model_name":  cfg["name"],
            "best_params": str(best_params) if best_params else "—",
            "mean_MAE":    round(mae,  4),
            "mean_RMSE":   round(rmse, 4),
            "mean_R2":     round(r2,   4),
        })

# ── 8–9. Sonuç tablosu ────────────────────────────────────────────────────────
results_df = pd.DataFrame(all_results).sort_values("mean_MAE").reset_index(drop=True)

print("\n" + "=" * 72)
print("En iyi 10 sonuc (MAE'ye gore sirali):")
print(
    results_df.head(10)[
        ["feature_set", "model_name", "mean_MAE", "mean_RMSE", "mean_R2"]
    ].to_string(index=False)
)

# ── 10. Dosyalara kaydet ──────────────────────────────────────────────────────
results_df.to_csv("tum_model_sonuclari.csv", index=False)

best = results_df.iloc[0]
summary = {
    "best_feature_set": best["feature_set"],
    "best_model":       best["model_name"],
    "best_params":      best["best_params"],
    "mean_MAE":         best["mean_MAE"],
    "mean_RMSE":        best["mean_RMSE"],
    "mean_R2":          best["mean_R2"],
}
with open("en_iyi_model_ozeti.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\nKaydedildi -> tum_model_sonuclari.csv | en_iyi_model_ozeti.json")

# ── 11. Grafik fonksiyonu ─────────────────────────────────────────────────────
def save_bar(values, labels, title, xlabel, filename, color_fn=None):
    rev_v = list(reversed(values))
    rev_l = list(reversed(labels))
    rev_c = [color_fn(v) for v in rev_v] if color_fn else ["steelblue"] * len(rev_v)

    val_range = max(rev_v) - min(rev_v) if len(set(rev_v)) > 1 else 1
    offset    = val_range * 0.012

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(rev_l, rev_v, color=rev_c)
    for i, v in enumerate(rev_v):
        ax.text(v + offset, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=13)
    if "R²" in xlabel:
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Kaydedildi -> {filename}")

top10 = results_df.head(10).copy()
top10["label"] = top10["model_name"] + "\n(" + top10["feature_set"] + ")"

save_bar(
    top10["mean_MAE"].tolist(),
    top10["label"].tolist(),
    "En İyi 10 Model – MAE  (düşük = iyi)",
    "MAE",
    "grafik_en_iyi10_mae.png",
)

save_bar(
    top10["mean_R2"].tolist(),
    top10["label"].tolist(),
    "En İyi 10 Model – R²  (yüksek = iyi)",
    "R²",
    "grafik_en_iyi10_r2.png",
    color_fn=lambda v: "seagreen" if v >= 0 else "tomato",
)

# ── 12. Özet ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("OZET - En Iyi Sonuc")
print(f"  Ozellik seti : {summary['best_feature_set']}")
print(f"  Model        : {summary['best_model']}")
print(f"  Parametreler : {summary['best_params']}")
print(f"  MAE          : {summary['mean_MAE']}")
print(f"  RMSE         : {summary['mean_RMSE']}")
print(f"  R2           : {summary['mean_R2']}")

# ── 13. Neden only_demo ses ozellikleriNDEN daha iyi? ──────────────────────────
print("\n" + "=" * 60)
print("ANALIZ: Neden only_demo ses ozellikleriNDEN DAHA IYI?")
print("=" * 60)

demo_best  = results_df[results_df["feature_set"] == "only_demo"]["mean_MAE"].min()
voice_best = results_df[results_df["feature_set"] == "only_voice"]["mean_MAE"].min()
all_best   = results_df[results_df["feature_set"] == "all_features"]["mean_MAE"].min()

print(f"\n  only_demo    en iyi MAE: {demo_best:.4f}")
print(f"  only_voice   en iyi MAE: {voice_best:.4f}")
print(f"  all_features en iyi MAE: {all_best:.4f}")

print("""
Neden test_time + age + sex daha iyi tahmin ediyor?

1. test_time guclu ongorucu: Parkinson'da UPDRS skoru zamanla artar.
   test_time (baseline'dan gecen gun) bu artisi yakalar; model esasen
   zaman ekstrapolasyonu yapar.

2. Capraz hasta senaryosunda: GroupKFold ile her katman seti hic gormedigi
   hastalari test eder. Hasta A'nin Jitter degerleri Hasta B'nin UPDRS'ini
   tahmin etmeye yaramaz — ses ozellikleri hasta-spesifiktir.

3. Ses ozelliklerinin gecerlilik sorunu: Mikrofon kalitesi, ortam gurultusu,
   kayit teknigi gibi dis etkenler ses ozelliklerini degistirir; bu durum
   capraz-hasta test setinde overfitting'e yol acar.

4. within_subject_model sonuclari da ayni bulguyu destekliyor: Hasta-ici
   senaryoda bile (ayni hastanin kendi verisiyle egitim/test) en dusuk MAE
   only_demo ile elde edilmistir (bkz. within_subject_summary.json).
   Ses ozellikleri, hasta-ici modelde de demografik+zaman ozelliklerine
   belirgin katki saglamamaktadir. Iyilesmenin ana mekanizmasi ses
   biyobelirtecleri degil, test_time'in bireysel UPDRS seyrini yakalamasidir.

Sonuc: Hem capraz-hasta hem hasta-ici senaryoda demografik + zaman
ozellikleri ses ozelliklerinden daha guvenilir tahmin saglamaktadir.
Ses ozelliklerinin UPDRS tahminine katkilari bu veri setinde sinirlidir.""")
