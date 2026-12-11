import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("parkinsons_updrs.data")

FEATURES = [
    'age', 'sex', 'test_time',
    'Jitter(%)', 'Jitter(Abs)', 'Jitter:RAP', 'Jitter:PPQ5', 'Jitter:DDP',
    'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
    'Shimmer:APQ11', 'Shimmer:DDA',
    'NHR', 'HNR', 'RPDE', 'DFA', 'PPE',
]

TARGETS        = ['motor_UPDRS', 'total_UPDRS']
TEST_PATIENTS  = [1, 2, 3]   # bekletme seti — modelin hiç görmediği hastalar

train_mask = ~df["subject#"].isin(TEST_PATIENTS)
test_mask  =  df["subject#"].isin(TEST_PATIENTS)

n_train_hasta = df.loc[train_mask, "subject#"].nunique()
print(f"Eğitim : {train_mask.sum():>5} kayıt | {n_train_hasta} hasta")
print(f"Test   : {test_mask.sum():>5} kayıt | {len(TEST_PATIENTS)} hasta (bekletilmiş: {TEST_PATIENTS})\n")

X_train = df.loc[train_mask, FEATURES]
X_test  = df.loc[test_mask,  FEATURES]

for target in TARGETS:
    # ── Model eğitimi ────────────────────────────────────────────────────────
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model",   RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    ])
    model.fit(X_train, df.loc[train_mask, target])

    y_pred   = model.predict(X_test)
    df_test  = df.loc[test_mask].copy()
    df_test["tahmin"] = y_pred

    # ── Sonuç tablosu ────────────────────────────────────────────────────────
    print("=" * 50)
    print(f"HEDEF: {target}")
    print("-" * 50)
    print(f"{'Hasta':<10} {'Gercek Ort':>12} {'Tahmin Ort':>12} {'MAE':>8}")
    print("-" * 45)

    for pid in TEST_PATIENTS:
        alt        = df_test[df_test["subject#"] == pid]
        gercek_ort = alt[target].mean()
        tahmin_ort = alt["tahmin"].mean()
        mae        = (alt[target] - alt["tahmin"]).abs().mean()
        print(f"Hasta {pid:<5} {gercek_ort:>12.2f} {tahmin_ort:>12.2f} {mae:>8.2f}")

    genel_mae = (df_test[target] - df_test["tahmin"]).abs().mean()
    print(f"\nGenel MAE (3 hasta): {genel_mae:.2f}\n")

    # ── Grafik: gerçek vs tahmin (zaman serisi, 3 hasta) ─────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for i, pid in enumerate(TEST_PATIENTS):
        alt     = df_test[df_test["subject#"] == pid].sort_values("test_time")
        pid_mae = (alt[target] - alt["tahmin"]).abs().mean()

        axes[i].plot(alt["test_time"], alt[target],
                     label="Gerçek", color="steelblue", linewidth=2)
        axes[i].plot(alt["test_time"], alt["tahmin"],
                     label="Tahmin", color="coral", linewidth=2, linestyle="--")
        axes[i].set_title(f"Hasta {pid}  |  MAE={pid_mae:.2f}")
        axes[i].set_xlabel("Test Zamanı (gün)")
        axes[i].set_ylabel(target)
        axes[i].legend()

    plt.suptitle(
        f"Modelin Hiç Görmediği 3 Hastada {target} Tahmin Performansı\n"
        f"(Eğitim: {n_train_hasta} hasta, Test: {TEST_PATIENTS})",
        fontsize=12,
    )
    plt.tight_layout()
    fname = f"grafik_hasta_demo_{target}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Kaydedildi: {fname}\n")