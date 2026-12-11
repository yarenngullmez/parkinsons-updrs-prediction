import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("parkinsons_updrs.data")

ses_ozellikler = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE"
]
HEDEF = "motor_UPDRS"

# --- Hasta profili: normalize ortalama ve std ---
hasta_means = df.groupby("subject#")[ses_ozellikler].mean()
hasta_stds  = df.groupby("subject#")[ses_ozellikler].std()

# Genel popülasyon ortalaması
pop_mean = hasta_means.mean()
pop_std  = hasta_means.std()

# Her hastanın genel ortalamaya Öklid uzaklığı (normalize edilmiş)
hasta_norm = (hasta_means - pop_mean) / (pop_std + 1e-9)
uzaklik = hasta_norm.apply(lambda row: np.linalg.norm(row), axis=1)

# Ortalama std (tüm özniteliklerin std'lerinin ortalaması)
ort_std = hasta_stds.mean(axis=1)

profil = pd.DataFrame({
    "Uzaklik": uzaklik,
    "OrtStd":  ort_std
}).sort_values("Uzaklik")

profil.to_csv("temsili_hasta_profil.csv")

# --- Temsili hastalar: en düşük uzaklık + en düşük std ---
score_temsili = profil["Uzaklik"].rank() + profil["OrtStd"].rank()
temsili_ids = score_temsili.nsmallest(5).index.tolist()

# --- Aykırı hastalar: en yüksek uzaklık + en yüksek std ---
score_aykiri = (-profil["Uzaklik"]).rank() + (-profil["OrtStd"]).rank()
aykiri_ids   = score_aykiri.nsmallest(5).index.tolist()

print("Temsili hastalar:", temsili_ids)
print("Aykırı hastalar: ", aykiri_ids)

def metrikleri_hesapla(y_true, y_pred):
    return {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2":   r2_score(y_true, y_pred)
    }

def egit_test(egitim_ids, test_ids, label):
    egitim = df[df["subject#"].isin(egitim_ids)]
    test   = df[df["subject#"].isin(test_ids)]
    X_train = egitim[ses_ozellikler]
    y_train = egitim[HEDEF]
    X_test  = test[ses_ozellikler]
    y_test  = test[HEDEF]
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    m = metrikleri_hesapla(y_test, y_pred)
    print(f"\n[{label}]  MAE={m['MAE']:.3f}  RMSE={m['RMSE']:.3f}  R2={m['R2']:.3f}")
    return m, y_test.values, y_pred

# Senaryo A: temsili ile eğit → aykırılarda test
m_A, yt_A, yp_A = egit_test(temsili_ids, aykiri_ids,
                              "Senaryo A: Temsili egitim - Aykiri test")

# Senaryo B: aykiri ile egit -> temsili de test
m_B, yt_B, yp_B = egit_test(aykiri_ids, temsili_ids,
                              "Senaryo B: Aykiri egitim - Temsili test")

# --- Karşılaştırma tablosu ---
ozet = pd.DataFrame([
    {"Senaryo": "A: Temsili-Aykiri", **m_A},
    {"Senaryo": "B: Aykiri-Temsili", **m_B}
])
ozet.to_csv("temsili_hasta_karsilastirma.csv", index=False)
print("\nKarşılaştırma:")
print(ozet.to_string(index=False))

# --- Grafik 1: Uzaklık profili ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
renkler = []
for hid in profil.index:
    if hid in temsili_ids:
        renkler.append("steelblue")
    elif hid in aykiri_ids:
        renkler.append("crimson")
    else:
        renkler.append("lightgray")

ax.bar(range(len(profil)), profil["Uzaklik"].values, color=renkler)
ax.set_xlabel("Sıralı Hasta (uzaklığa göre)")
ax.set_ylabel("Popülasyon Ortalama Uzaklığı")
ax.set_title("Hasta Uzaklık Profili\n(Mavi=Temsili, Kırmızı=Aykırı)")

ax2 = axes[1]
ax2.bar(range(len(profil)), profil["OrtStd"].values, color=renkler)
ax2.set_xlabel("Sıralı Hasta (uzaklığa göre)")
ax2.set_ylabel("Ortalama Std (iç tutarsızlık)")
ax2.set_title("Hasta İç Değişkenlik\n(Mavi=Temsili, Kırmızı=Aykırı)")

plt.tight_layout()
plt.savefig("grafik_08_hasta_profil.png", dpi=150)
plt.close()
print("\ngrafik_08_hasta_profil.png kaydedildi")

# --- Grafik 2: Senaryo karşılaştırma ---
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
metrikler = ["MAE", "RMSE", "R2"]
renkler_s  = ["steelblue", "coral"]

for i, met in enumerate(metrikler):
    vals = [m_A[met], m_B[met]]
    axes[i].bar(["A: Temsili-Aykiri", "B: Aykiri-Temsili"], vals, color=renkler_s)
    axes[i].set_title(met)
    axes[i].set_ylabel(met)
    for j, v in enumerate(vals):
        axes[i].text(j, v * 1.02, f"{v:.3f}", ha="center", fontsize=10)

plt.suptitle("Senaryo Karşılaştırması: Temsili vs Aykırı Hasta Eğitimi", fontsize=12)
plt.tight_layout()
plt.savefig("grafik_09_senaryo_karsilastirma.png", dpi=150)
plt.close()
print("grafik_09_senaryo_karsilastirma.png kaydedildi")

# --- Grafik 3: Gerçek vs tahmin ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, yt, yp, label, renk in [
    (axes[0], yt_A, yp_A, "A: Temsili→Aykırı", "steelblue"),
    (axes[1], yt_B, yp_B, "B: Aykırı→Temsili", "coral")
]:
    ax.scatter(yt, yp, alpha=0.3, s=15, color=renk)
    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=1)
    ax.set_xlabel("Gerçek motor_UPDRS")
    ax.set_ylabel("Tahmin motor_UPDRS")
    ax.set_title(label)

plt.suptitle("Gerçek vs Tahmin", fontsize=12)
plt.tight_layout()
plt.savefig("grafik_10_gercek_tahmin.png", dpi=150)
plt.close()
print("grafik_10_gercek_tahmin.png kaydedildi")

print("\nTamamlandi.")
