import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("parkinsons_updrs.data")

ses_ozellikler = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE"
]

# --- Genel istatistikler ---
genel = df[ses_ozellikler].agg(["mean", "std", "min", "max"]).T
genel.columns = ["Ortalama", "StdSapma", "Min", "Max"]
genel["CV"] = genel["StdSapma"] / genel["Ortalama"].abs()  # Varyasyon katsayısı
genel = genel.sort_values("CV", ascending=False)
genel.to_csv("ozellik_genel_istatistik.csv")

print("=" * 60)
print("GENEL ÖZNİTELİK İSTATİSTİKLERİ")
print("=" * 60)
print(genel.round(4).to_string())

# --- Hasta bazlı ortalama ve std ---
hasta_stats = df.groupby("subject#")[ses_ozellikler].agg(["mean", "std"])
hasta_stats.columns = ["_".join(c) for c in hasta_stats.columns]
hasta_stats.to_csv("ozellik_hasta_bazli_istatistik.csv")

print(f"\nHasta bazlı istatistikler: {hasta_stats.shape[0]} hasta × {hasta_stats.shape[1]} sütun")

# --- Yüksek varyans öznitelikleri ---
cv_series = genel["CV"]
yuksek_cv = cv_series[cv_series > cv_series.median()].index.tolist()
print(f"\nMedian CV üstü (yüksek hastalar-arası varyans) öznitelikler ({len(yuksek_cv)}):")
for oz in yuksek_cv:
    print(f"  {oz:25s}  CV={cv_series[oz]:.4f}")

# --- Grafik 1: CV bar plot ---
plt.figure(figsize=(12, 6))
colors = ["crimson" if oz in yuksek_cv else "steelblue" for oz in genel.index]
plt.bar(range(len(genel)), genel["CV"].values, color=colors)
plt.xticks(range(len(genel)), genel.index, rotation=45, ha="right", fontsize=9)
plt.axhline(y=genel["CV"].median(), color="gray", linestyle="--", label="Medyan CV")
plt.ylabel("Varyasyon Katsayısı (CV = std/ortalama)")
plt.title("Öznitelik Bazlı Varyasyon Katsayısı\n(Kırmızı: Yüksek Hasta-arası Varyans)")
plt.legend()
plt.tight_layout()
plt.savefig("grafik_05_cv_ozet.png", dpi=150)
plt.close()
print("\ngrafik_05_cv_ozet.png kaydedildi")

# --- Grafik 2: Hasta bazlı ortalama dağılımı (violin + strip) ---
n_cols = 4
n_rows = (len(ses_ozellikler) + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 3.5))
axes = axes.flatten()

hasta_means = df.groupby("subject#")[ses_ozellikler].mean()

for idx, oz in enumerate(ses_ozellikler):
    ax = axes[idx]
    data = hasta_means[oz].values
    ax.boxplot(data, vert=True, patch_artist=True,
               boxprops=dict(facecolor="lightsteelblue"),
               medianprops=dict(color="red", linewidth=2))
    ax.set_title(oz, fontsize=9)
    ax.set_ylabel("Hasta Ortalaması", fontsize=7)

for i in range(len(ses_ozellikler), len(axes)):
    axes[i].set_visible(False)

plt.suptitle("Hasta Bazlı Öznitelik Ortalamaları (Boxplot)", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("grafik_06_hasta_bazli_dagilim.png", dpi=150)
plt.close()
print("grafik_06_hasta_bazli_dagilim.png kaydedildi")

# --- Grafik 3: Normalize edilmiş hasta profili (heatmap) ---
hasta_norm = (hasta_means - hasta_means.mean()) / hasta_means.std()

plt.figure(figsize=(16, 10))
sns.heatmap(hasta_norm, cmap="RdYlGn_r", center=0,
            xticklabels=True, yticklabels=True,
            linewidths=0.2, annot=False)
plt.title("Hasta × Öznitelik Normalize Profil (Z-Score)\nKırmızı = Yüksek, Yeşil = Düşük", fontsize=12)
plt.xlabel("Öznitelik")
plt.ylabel("Hasta No")
plt.tight_layout()
plt.savefig("grafik_07_hasta_profil_heatmap.png", dpi=150)
plt.close()
print("grafik_07_hasta_profil_heatmap.png kaydedildi")

print("\nTamamlandi.")
