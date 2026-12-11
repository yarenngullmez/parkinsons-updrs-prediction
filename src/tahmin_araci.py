import sys
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ── Model eğitimi (tüm 42 hasta verisi) ──────────────────────────────────────
df = pd.read_csv("parkinsons_updrs.data")

FEATURES = [
    'age', 'sex', 'test_time',
    'Jitter(%)', 'Jitter(Abs)', 'Jitter:RAP', 'Jitter:PPQ5', 'Jitter:DDP',
    'Shimmer', 'Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
    'Shimmer:APQ11', 'Shimmer:DDA',
    'NHR', 'HNR', 'RPDE', 'DFA', 'PPE',
]

ACIKLAMALAR = {
    'age':           'Yaş (ör: 65)',
    'sex':           'Cinsiyet  [0=Kadın, 1=Erkek]',
    'test_time':     'Baseline\'dan bu yana geçen gün  [ilk ziyaret = 0]',
    'Jitter(%)':     'Jitter (%)       — ses titreşim yüzdesi',
    'Jitter(Abs)':   'Jitter (Abs)     — mutlak titreşim (sn)',
    'Jitter:RAP':    'Jitter RAP',
    'Jitter:PPQ5':   'Jitter PPQ5',
    'Jitter:DDP':    'Jitter DDP',
    'Shimmer':       'Shimmer          — ses genlik değişimi',
    'Shimmer(dB)':   'Shimmer (dB)',
    'Shimmer:APQ3':  'Shimmer APQ3',
    'Shimmer:APQ5':  'Shimmer APQ5',
    'Shimmer:APQ11': 'Shimmer APQ11',
    'Shimmer:DDA':   'Shimmer DDA',
    'NHR':           'NHR              — gürültü/harmonik oranı',
    'HNR':           'HNR              — harmonik/gürültü oranı',
    'RPDE':          'RPDE             — tekrarlı dönem sapması',
    'DFA':           'DFA              — detrended dalgalanma analizi',
    'PPE':           'PPE              — temel frekans entropi',
}

print("Model eğitiliyor...", end=" ", flush=True)
medians = df[FEATURES].median()

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
])
model.fit(df[FEATURES], df["motor_UPDRS"])
print("Hazır.\n")


def get_float(feat: str) -> float:
    median_val = medians[feat]
    aciklama = ACIKLAMALAR.get(feat, feat)
    while True:
        raw = input(f"  {aciklama}  [{median_val:.5g}]: ").strip()
        if raw == "":
            return float(median_val)
        try:
            return float(raw)
        except ValueError:
            print("    Geçersiz değer — lütfen sayısal bir değer girin.")


print("=" * 62)
print("  Parkinson UPDRS Tahmin Aracı")
print("  motor_UPDRS skoru tahmini  (klinik aralık: 0 – 108)")
print("=" * 62)
print("Ses ölçümlerini girin.")
print("Enter tuşuna basarak köşeli parantezdeki medyan değeri kullanabilirsiniz.")
print("Çıkmak için: Ctrl+C\n")

while True:
    try:
        print("-" * 62)
        values = {feat: get_float(feat) for feat in FEATURES}

        X_new = pd.DataFrame([values])
        pred = float(np.clip(model.predict(X_new)[0], 0, 108))

        if pred < 20:
            yorum = "Hafif semptom aralığı"
        elif pred < 35:
            yorum = "Orta semptom aralığı"
        else:
            yorum = "Ağır semptom aralığı"

        print(f"\n{'─' * 40}")
        print(f"  Tahmin edilen motor_UPDRS : {pred:.1f}")
        print(f"  Yorum                     : {yorum}")
        print(f"{'─' * 40}\n")

        devam = input("Yeni tahmin yapmak ister misiniz? (E/h): ").strip().lower()
        if devam in ("h", "hayır", "hayir", "n", "no"):
            break
        print()

    except KeyboardInterrupt:
        print("\nÇıkış yapılıyor.")
        sys.exit(0)