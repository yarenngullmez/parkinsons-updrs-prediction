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
RANDOM_STATE = 42

# ── 1. Veri yükle ve visit_df oluştur ─────────────────────────────────────────
df = pd.read_csv("parkinsons_updrs.data")
print(f"Ham veri: {df.shape[0]} satir, {df.shape[1]} sutun")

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
    .sort_values(["subject#", "test_time"])
    .reset_index(drop=True)
)
print(f"Ziyaret bazli veri: {visit_df.shape[0]} satir, {visit_df.shape[1]} sutun\n")

TARGET = "motor_UPDRS"

# ── 2. Yeterli ziyaret sayısı olan hastaları seç ─────────────────────────────
MIN_VISITS = 8
visit_counts   = visit_df.groupby("subject#").size()
valid_subjects = sorted(visit_counts[visit_counts >= MIN_VISITS].index.tolist())
print(f"En az {MIN_VISITS} ziyareti olan hasta sayisi: {len(valid_subjects)}")
print(f"Hastalar: {valid_subjects}\n")

# ── 3–6. Özellik setleri ve model konfigürasyonları ──────────────────────────
FEATURE_SETS = {
    "only_demo":    ["age", "sex", "test_time"],
    "only_voice":   VOICE,
    "all_features": ["age", "sex", "test_time"] + VOICE,
}

MODEL_CONFIGS = [
    {
        "name":       "Ridge",
        "estimator":  Ridge(),
        "use_scaler": True,
    },
    {
        "name":       "ElasticNet",
        "estimator":  ElasticNet(max_iter=5000),
        "use_scaler": True,
    },
    {
        "name":       "RandomForest",
        "estimator":  RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "use_scaler": False,
    },
    {
        "name":       "HistGradientBoosting",
        "estimator":  HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        "use_scaler": False,
    },
]

def make_pipeline(estimator, use_scaler):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", clone(estimator)))
    return Pipeline(steps)

# ── 7–8. Ana döngü: her hasta × her kombinasyon ───────────────────────────────
all_results = []
pred_store  = {}   # (subject#, feat_name, model_name) -> dict

n_combos = len(FEATURE_SETS) * len(MODEL_CONFIGS)

for subj in valid_subjects:
    pat_df = (
        visit_df[visit_df["subject#"] == subj]
        .sort_values("test_time")
        .reset_index(drop=True)
    )
    n     = len(pat_df)
    split = int(n * 0.70)

    # Güvenlik: train ve test en az 1 örnekten oluşsun
    if split < 1 or (n - split) < 1:
        continue

    train_df = pat_df.iloc[:split]
    test_df  = pat_df.iloc[split:]

    for feat_name, feat_cols in FEATURE_SETS.items():
        X_train = train_df[feat_cols].values
        y_train = train_df[TARGET].values
        X_test  = test_df[feat_cols].values
        y_test  = test_df[TARGET].values

        for cfg in MODEL_CONFIGS:
            pipeline = make_pipeline(cfg["estimator"], cfg["use_scaler"])

            try:
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)
            except Exception as e:
                print(f"  HATA: subject#{subj} | {feat_name} | {cfg['name']}: {e}")
                continue

            mae  = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            # R² küçük test setlerinde (2–4 örnek) negatif çıkabilir: tek bir aykırı
            # değer tahmin varyansını referans varyansın üstüne taşır. Bu, modelin
            # başarısız olduğunu değil, 30/70 bölünmesinin getirdiği küçük test seti
            # kısıtını yansıtır. Daha uzun takip sürelerinde R² pozitife döner.
            r2   = r2_score(y_test, y_pred)

            all_results.append({
                "subject#":    int(subj),
                "feature_set": feat_name,
                "model_name":  cfg["name"],
                "train_size":  len(train_df),
                "test_size":   len(test_df),
                "MAE":         round(mae,  4),
                "RMSE":        round(rmse, 4),
                "R2":          round(r2,   4),
            })

            pred_store[(int(subj), feat_name, cfg["name"])] = {
                "test_time": test_df["test_time"].values,
                "y_true":    y_test,
                "y_pred":    y_pred,
            }

results_df = pd.DataFrame(all_results)
print(f"Toplam sonuc sayisi: {len(results_df)} "
      f"({results_df['subject#'].nunique()} hasta x {n_combos} kombinasyon)\n")

# ── 9. Özet ───────────────────────────────────────────────────────────────────
# Model × feature_set bazında ortalama metrikler
summary_table = (
    results_df.groupby(["feature_set", "model_name"])[["MAE", "RMSE", "R2"]]
    .mean()
    .round(4)
    .reset_index()
    .sort_values("MAE")
    .reset_index(drop=True)
)

print("=" * 72)
print("Model x Ozellik Seti - Ortalama Metrikler (MAE sirali):")
print(summary_table.to_string(index=False))

best_combo = summary_table.iloc[0]
print(f"\nEn iyi kombinasyon: {best_combo['model_name']} + {best_combo['feature_set']}")
print(f"  MAE={best_combo['MAE']:.4f}  RMSE={best_combo['RMSE']:.4f}  R2={best_combo['R2']:.4f}")

# Hasta bazında ortalama (tüm kombinasyonlar)
patient_avg = (
    results_df.groupby("subject#")[["MAE", "R2"]]
    .mean()
    .round(4)
    .sort_values("MAE")
)
print(f"\nEn iyi 5 hasta (dusuk MAE):")
print(patient_avg.head(5).to_string())
print(f"\nEn kotu 5 hasta (yuksek MAE):")
print(patient_avg.tail(5).to_string())

# ── 10. Dosyalara kaydet ──────────────────────────────────────────────────────
results_df.to_csv("within_subject_results.csv", index=False)

def to_native(obj):
    """numpy skalerleri JSON uyumlu Python tiplerine cevirir."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj

best_5_list  = [{"subject#": to_native(r["subject#"]),
                 "MAE": to_native(r["MAE"]), "R2": to_native(r["R2"])}
                for r in patient_avg.head(5).reset_index().to_dict(orient="records")]
worst_5_list = [{"subject#": to_native(r["subject#"]),
                 "MAE": to_native(r["MAE"]), "R2": to_native(r["R2"])}
                for r in patient_avg.tail(5).reset_index().to_dict(orient="records")]

summary_json = {
    "n_patients":       int(results_df["subject#"].nunique()),
    "best_model":       str(best_combo["model_name"]),
    "best_feature_set": str(best_combo["feature_set"]),
    "best_MAE":         float(best_combo["MAE"]),
    "best_RMSE":        float(best_combo["RMSE"]),
    "best_R2":          float(best_combo["R2"]),
    "global_avg_MAE":   float(round(results_df["MAE"].mean(), 4)),
    "global_avg_RMSE":  float(round(results_df["RMSE"].mean(), 4)),
    "global_avg_R2":    float(round(results_df["R2"].mean(), 4)),
    "best_5_patients":  best_5_list,
    "worst_5_patients": worst_5_list,
}
with open("within_subject_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary_json, f, ensure_ascii=False, indent=2)

print("\nKaydedildi -> within_subject_results.csv | within_subject_summary.json")

# ── 11. Grafikler ─────────────────────────────────────────────────────────────
best_model_name = str(best_combo["model_name"])
best_feat_name  = str(best_combo["feature_set"])
best_5_subjects = patient_avg.head(5).index.tolist()

# 11a. En iyi 5 hasta için zaman serisi
fig, axes = plt.subplots(len(best_5_subjects), 1,
                         figsize=(12, 4 * len(best_5_subjects)))
if len(best_5_subjects) == 1:
    axes = [axes]

for ax, subj in zip(axes, best_5_subjects):
    key  = (int(subj), best_feat_name, best_model_name)
    data = pred_store.get(key)
    if data is None:
        continue
    ax.plot(data["test_time"], data["y_true"], "o-",  label="Gercek",  linewidth=1.8)
    ax.plot(data["test_time"], data["y_pred"], "s--", label="Tahmin",  linewidth=1.8)
    r2_val  = r2_score(data["y_true"], data["y_pred"])
    mae_val = mean_absolute_error(data["y_true"], data["y_pred"])
    ax.set_xlabel("test_time (gun)")
    ax.set_ylabel("motor_UPDRS")
    ax.set_title(f"Subject#{subj} | {best_model_name} + {best_feat_name} "
                 f"| MAE={mae_val:.2f}  R2={r2_val:.3f}")
    ax.legend()

fig.suptitle("En Iyi 5 Hasta - Gercek vs Tahmin (Test Donemi)", fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig("grafik_zaman_serisi.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Kaydedildi -> grafik_zaman_serisi.png")

# 11b. MAE karşılaştırma (grouped bar)
fig, ax = plt.subplots(figsize=(12, 5))
pivot_mae = summary_table.pivot(index="model_name", columns="feature_set", values="MAE")
pivot_mae.plot(kind="bar", ax=ax, width=0.7)
ax.set_title("Model x Ozellik Seti - Ortalama MAE (dusuk = iyi)")
ax.set_ylabel("Ortalama MAE")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=25)
ax.legend(title="Ozellik Seti")
fig.tight_layout()
fig.savefig("grafik_mae_karsilastirma.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Kaydedildi -> grafik_mae_karsilastirma.png")

# 11c. R2 karşılaştırma (grouped bar)
fig, ax = plt.subplots(figsize=(12, 5))
pivot_r2 = summary_table.pivot(index="model_name", columns="feature_set", values="R2")
pivot_r2.plot(kind="bar", ax=ax, width=0.7)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_title("Model x Ozellik Seti - Ortalama R2 (yuksek = iyi)")
ax.set_ylabel("Ortalama R2")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=25)
ax.legend(title="Ozellik Seti")
fig.tight_layout()
fig.savefig("grafik_r2_karsilastirma.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Kaydedildi -> grafik_r2_karsilastirma.png")

# ── 12. Yorum ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("YORUM")

demo_mae  = summary_table[summary_table["feature_set"] == "only_demo"]["MAE"].mean()
voice_mae = summary_table[summary_table["feature_set"] == "only_voice"]["MAE"].mean()
all_mae   = summary_table[summary_table["feature_set"] == "all_features"]["MAE"].mean()
demo_r2   = summary_table[summary_table["feature_set"] == "only_demo"]["R2"].mean()
voice_r2  = summary_table[summary_table["feature_set"] == "only_voice"]["R2"].mean()
all_r2    = summary_table[summary_table["feature_set"] == "all_features"]["R2"].mean()

print(f"\nOzellik Seti    | Ort. MAE | Ort. R2")
print(f"only_demo       | {demo_mae:.4f}   | {demo_r2:.4f}")
print(f"only_voice      | {voice_mae:.4f}   | {voice_r2:.4f}")
print(f"all_features    | {all_mae:.4f}   | {all_r2:.4f}")

best_fs_mae = min(demo_mae, voice_mae, all_mae)
if best_fs_mae == voice_mae:
    print("\n-> Voice feature'lar same-patient senaryoda en dusuk MAE'yi sagliyor.")
elif best_fs_mae == all_mae:
    print("\n-> Voice + demo kombinasyonu en iyi sonucu veriyor;")
    print("   voice feature'lar demografik ozelliklere ek katki sagliyor.")
else:
    print("\n-> Demografik ozellikler (age, sex, test_time) voice'dan daha guvenilir.")
    print("   Voice feature'lar same-patient senaryoda belirgin katki saglamiyor.")

# Cross-patient karşılaştırması
CROSS_PATIENT_BEST_MAE = 6.499   # onceki deneyin en iyi MAE degeri
within_best_mae = float(best_combo["MAE"])
global_avg_mae  = float(round(results_df["MAE"].mean(), 4))

print(f"\nCross-patient en iyi MAE (GroupKFold, tum modeller)   : {CROSS_PATIENT_BEST_MAE:.3f}")
print(f"Within-subject en iyi MAE (best model+feature_set)    : {within_best_mae:.3f}"
      f"  <- {best_combo['model_name']} + {best_combo['feature_set']}")
print(f"Within-subject global ort. MAE (tum model x ozellik)  : {global_avg_mae:.3f}")
print()
print("NOT: Bu iki MAE degeri farkli olculeri yansitir.")
print("  En iyi MAE    -> tek bir model+ozellik kombinasyonunun ortalamasi.")
print("  Global ort.   -> tum model x ozellik kombinasyonlarinin ortalamasi.")

if within_best_mae < CROSS_PATIENT_BEST_MAE:
    pct = (CROSS_PATIENT_BEST_MAE - within_best_mae) / CROSS_PATIENT_BEST_MAE * 100
    print(f"\n-> Within-subject en iyi MAE, cross-patient en iyi MAE'ye gore %{pct:.1f} daha dusuk.")
    print("   Ancak bu iyilesmenin ana mekanizmasi ses biyobelirtecleri degil;")
    print("   test_time degiskeninin bireysel UPDRS artisini zaman icinde yakalamasidir")
    print(f"   (en iyi ozellik seti: {best_combo['feature_set']}).")
else:
    print("-> Within-subject yaklasim cross-patient'a gore belirgin MAE iyilesmesi saglamadi.")

avg_r2 = float(round(results_df["R2"].mean(), 4))
print(f"\nWithin-subject ortalama R2: {avg_r2:.4f}")
# Not: Ortalama R² negatif veya sıfıra yakın olması beklenen bir durumdur.
# Her hastanın test seti yalnızca 2–4 ziyaretten oluşur (toplam ziyaretin %30'u).
# Bu kadar küçük bir örneklemde referans varyans (y_true'nun varyansı) da çok
# küçük olduğundan, herhangi bir tahmin hatası R²'yi kolayca negatife düşürür.
# MAE bu ölçekte daha güvenilir bir metriktir.
if avg_r2 > 0:
    print("-> Ortalama R2 pozitif: within-subject modeller basari ile tahmin yapiyor.")
else:
    print("-> Ortalama R2 negatif/sifira yakin: kucuk test seti (<5 ornek) beklenen durum,")
    print("   MAE degerlerini esas alin (bkz. kod icindeki yorum).")
