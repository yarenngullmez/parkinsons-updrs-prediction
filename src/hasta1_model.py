"""
Hasta 1 verisiyle regresyon modeli eğitimi
Diğer 41 hastada validation ve test
Hedef: motor_UPDRS ve total_UPDRS tahmini
"""

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ── 1. Veri yükle ──────────────────────────────────────────────────────────────
df = pd.read_csv("parkinsons_updrs.data")
print(f"Ham veri: {df.shape[0]} satır, {df.shape[1]} sütun")

EGITIM_HASTA = 1
HEDEFLER = ["motor_UPDRS", "total_UPDRS"]

VOICE = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "Shimmer:APQ11", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE",
]
DEMO = ["age", "sex", "test_time"]
ALL_FEATURES = DEMO + VOICE

# ── 2. Eğitim / test bölme ────────────────────────────────────────────────────
train_df = df[df["subject#"] == EGITIM_HASTA].copy()
test_df  = df[df["subject#"] != EGITIM_HASTA].copy()

print(f"\nEğitim seti  → Hasta {EGITIM_HASTA}: {len(train_df)} kayıt")
print(f"Test seti    → {test_df['subject#'].nunique()} hasta, {len(test_df)} kayıt")
print(f"\nHasta 1 motor_UPDRS: {train_df['motor_UPDRS'].min():.1f} – {train_df['motor_UPDRS'].max():.1f}")
print(f"Hasta 1 total_UPDRS: {train_df['total_UPDRS'].min():.1f} – {train_df['total_UPDRS'].max():.1f}")

# ── 3. Model konfigürasyonları ────────────────────────────────────────────────
MODEL_CONFIGS = [
    {
        "name": "Ridge",
        "estimator": Ridge(alpha=1.0),
        "use_scaler": True,
    },
    {
        "name": "ElasticNet",
        "estimator": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
        "use_scaler": True,
    },
    {
        "name": "RandomForest",
        "estimator": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "use_scaler": False,
    },
    {
        "name": "HistGradientBoosting",
        "estimator": HistGradientBoostingRegressor(random_state=42),
        "use_scaler": False,
    },
]

def make_pipeline(estimator, use_scaler):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", clone(estimator)))
    return Pipeline(steps)

# ── 4. Her hedef için model eğit ve test et ───────────────────────────────────
all_results   = []
best_models   = {}   # hedef -> (model_adı, pipeline, mae)

for hedef in HEDEFLER:
    print(f"\n{'='*60}")
    print(f"HEDEF: {hedef}")
    print(f"{'='*60}")
    print(f"{'Model':<25} {'Train MAE':>10} {'Test MAE':>10} {'Test R²':>10}")
    print("-" * 58)

    X_train = train_df[ALL_FEATURES].values
    y_train = train_df[hedef].values
    X_test  = test_df[ALL_FEATURES].values
    y_test  = test_df[hedef].values

    best_mae   = np.inf
    best_entry = None

    for cfg in MODEL_CONFIGS:
        pipe = make_pipeline(cfg["estimator"], cfg["use_scaler"])
        pipe.fit(X_train, y_train)

        y_train_pred = pipe.predict(X_train)
        y_test_pred  = pipe.predict(X_test)

        train_mae  = mean_absolute_error(y_train, y_train_pred)
        test_mae   = mean_absolute_error(y_test,  y_test_pred)
        test_rmse  = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_r2    = r2_score(y_test, y_test_pred)

        print(f"{cfg['name']:<25} {train_mae:>10.3f} {test_mae:>10.3f} {test_r2:>10.3f}")

        all_results.append({
            "hedef":      hedef,
            "model":      cfg["name"],
            "train_mae":  round(train_mae, 4),
            "test_mae":   round(test_mae,  4),
            "test_rmse":  round(test_rmse, 4),
            "test_r2":    round(test_r2,   4),
        })

        if test_mae < best_mae:
            best_mae   = test_mae
            best_entry = (cfg["name"], pipe, test_mae, test_rmse, test_r2, y_test_pred)

    best_models[hedef] = best_entry
    name, _, mae, rmse, r2, _ = best_entry
    print(f"\n  → En iyi model: {name}  |  MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.3f}")

# ── 5. Hasta bazlı test sonuçları (en iyi model) ─────────────────────────────
print(f"\n{'='*60}")
print("HASTA BAZLI TEST SONUÇLARI (En iyi model)")
print(f"{'='*60}")

patient_results = []
for hedef in HEDEFLER:
    name, pipe, _, _, _, _ = best_models[hedef]
    print(f"\n{hedef}  [{name}]")
    print(f"  {'Hasta':>6} {'N':>5} {'Gerçek Ort':>11} {'Tahmin Ort':>11} {'MAE':>8} {'R²':>8}")
    print(f"  {'-'*52}")

    for pid in sorted(test_df["subject#"].unique()):
        p = test_df[test_df["subject#"] == pid]
        X_p = p[ALL_FEATURES].values
        y_p = p[hedef].values
        y_pred_p = pipe.predict(X_p)

        mae_p = mean_absolute_error(y_p, y_pred_p)
        r2_p  = r2_score(y_p, y_pred_p) if len(y_p) > 1 else float("nan")
        patient_results.append({
            "hedef":       hedef,
            "subject#":    int(pid),
            "n":           len(p),
            "gercek_ort":  round(float(y_p.mean()),      3),
            "tahmin_ort":  round(float(y_pred_p.mean()), 3),
            "MAE":         round(mae_p, 3),
            "R2":          round(r2_p,  3) if not np.isnan(r2_p) else None,
        })
        print(f"  Hasta {pid:>3} {len(p):>5} {y_p.mean():>11.2f} {y_pred_p.mean():>11.2f} {mae_p:>8.3f} {r2_p:>8.3f}")

# ── 6. Dosyalara kaydet ───────────────────────────────────────────────────────
results_df  = pd.DataFrame(all_results)
patients_df = pd.DataFrame(patient_results)

results_df.to_csv("hasta1_model_sonuclari.csv",  index=False)
patients_df.to_csv("hasta1_hasta_bazli_test.csv", index=False)

ozet = {}
for hedef in HEDEFLER:
    name, _, mae, rmse, r2, _ = best_models[hedef]
    ozet[hedef] = {
        "egitim_hasta":  EGITIM_HASTA,
        "egitim_n":      len(train_df),
        "test_hasta_n":  test_df["subject#"].nunique(),
        "test_kayit_n":  len(test_df),
        "en_iyi_model":  name,
        "test_MAE":      mae,
        "test_RMSE":     rmse,
        "test_R2":       r2,
    }

with open("hasta1_ozet.json", "w", encoding="utf-8") as f:
    json.dump(ozet, f, ensure_ascii=False, indent=2)

print("\nKaydedildi:")
print("  hasta1_model_sonuclari.csv")
print("  hasta1_hasta_bazli_test.csv")
print("  hasta1_ozet.json")

# ── 7. Grafikler ──────────────────────────────────────────────────────────────

# Grafik 1: Model karşılaştırma (MAE)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, hedef in zip(axes, HEDEFLER):
    sub = results_df[results_df["hedef"] == hedef].sort_values("test_mae")
    colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(sub))]
    bars = ax.barh(sub["model"], sub["test_mae"], color=colors)
    ax.set_title(f"{hedef} — Test MAE (düşük = iyi)", fontsize=12)
    ax.set_xlabel("MAE")
    for bar, val in zip(bars, sub["test_mae"]):
        ax.text(val + 0.05, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)

plt.suptitle(f"Hasta {EGITIM_HASTA} ile eğitilen modeller — diğer hastalarda test", fontsize=13)
plt.tight_layout()
plt.savefig("hasta1_grafik_model_karsilastirma.png", dpi=150, bbox_inches="tight")
plt.close()
print("Kaydedildi: hasta1_grafik_model_karsilastirma.png")

# Grafik 2: Hasta bazlı MAE dağılımı
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

for ax, hedef in zip(axes, HEDEFLER):
    sub = patients_df[patients_df["hedef"] == hedef].sort_values("MAE")
    colors = ["#e74c3c" if mae > sub["MAE"].quantile(0.75) else
              "#f39c12" if mae > sub["MAE"].median() else
              "#2ecc71" for mae in sub["MAE"]]
    ax.bar(sub["subject#"].astype(str), sub["MAE"], color=colors, width=0.7)
    ax.axhline(sub["MAE"].mean(), color="navy", linestyle="--", linewidth=1.5,
               label=f"Ort. MAE={sub['MAE'].mean():.2f}")
    ax.set_title(f"{hedef} — Hasta bazlı MAE", fontsize=12)
    ax.set_xlabel("Hasta No")
    ax.set_ylabel("MAE")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.legend()

plt.suptitle(f"Hasta {EGITIM_HASTA} modeli — test hastalarında MAE dağılımı", fontsize=13)
plt.tight_layout()
plt.savefig("hasta1_grafik_hasta_bazli_mae.png", dpi=150, bbox_inches="tight")
plt.close()
print("Kaydedildi: hasta1_grafik_hasta_bazli_mae.png")

# Grafik 3: Gerçek vs Tahmin — ilk 5 test hastası
for hedef in HEDEFLER:
    name, pipe, _, _, _, _ = best_models[hedef]
    ornek_hastalar = sorted(test_df["subject#"].unique())[:5]

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, pid in zip(axes, ornek_hastalar):
        p = test_df[test_df["subject#"] == pid].sort_values("test_time")
        y_pred_p = pipe.predict(p[ALL_FEATURES].values)
        mae_p = mean_absolute_error(p[hedef].values, y_pred_p)

        ax.plot(p["test_time"], p[hedef].values,
                "o-", color="steelblue", linewidth=1.8, label="Gerçek")
        ax.plot(p["test_time"], y_pred_p,
                "s--", color="coral", linewidth=1.8, label="Tahmin")
        ax.set_title(f"Hasta {pid}\nMAE={mae_p:.2f}", fontsize=10)
        ax.set_xlabel("Test zamanı (gün)", fontsize=8)
        ax.set_ylabel(hedef, fontsize=8)
        ax.legend(fontsize=7)

    plt.suptitle(
        f"{hedef} — Hasta {EGITIM_HASTA} modeli [{name}] ilk 5 test hastasında",
        fontsize=12
    )
    plt.tight_layout()
    fname = f"hasta1_grafik_gercek_tahmin_{hedef}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Kaydedildi: {fname}")

print("\nTamamlandı.")
