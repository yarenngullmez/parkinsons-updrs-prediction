import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor

df = pd.read_csv("parkinsons_updrs.data")

ses_ozellikler = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE"
]

X = df[ses_ozellikler].copy()

# --- Korelasyon matrisi ---
corr = X.corr()
corr.to_csv("multicollinearity_korelasyon.csv")

plt.figure(figsize=(14, 11))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, linewidths=0.4, annot_kws={"size": 7}
)
plt.title("Ses Öznitelikleri Korelasyon Matrisi", fontsize=14)
plt.tight_layout()
plt.savefig("grafik_03_korelasyon_heatmap.png", dpi=150)
plt.close()
print("grafik_03_korelasyon_heatmap.png kaydedildi")

# --- VIF hesabı ---
vif_data = pd.DataFrame()
vif_data["Ozellik"] = ses_ozellikler
vif_data["VIF"] = [
    variance_inflation_factor(X.values, i) for i in range(X.shape[1])
]
vif_data = vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)
vif_data.to_csv("multicollinearity_vif.csv", index=False)

print("\nVIF Değerleri:")
print(vif_data.to_string(index=False))

yuksek_vif = vif_data[vif_data["VIF"] > 10]
print(f"\nVIF > 10 olan öznitelik sayısı: {len(yuksek_vif)}")
print(yuksek_vif.to_string(index=False))

plt.figure(figsize=(10, 6))
renkler = ["crimson" if v > 10 else "steelblue" for v in vif_data["VIF"]]
plt.barh(vif_data["Ozellik"], vif_data["VIF"], color=renkler)
plt.axvline(x=10, color="red", linestyle="--", label="VIF = 10 eşiği")
plt.xlabel("VIF Değeri")
plt.title("Öznitelik VIF Değerleri (Kırmızı: VIF > 10)")
plt.legend()
plt.tight_layout()
plt.savefig("grafik_04_vif.png", dpi=150)
plt.close()
print("grafik_04_vif.png kaydedildi")

# --- Yüksek korelasyonlu çiftler ---
corr_abs = corr.abs()
pairs = []
for i in range(len(ses_ozellikler)):
    for j in range(i + 1, len(ses_ozellikler)):
        r = corr_abs.iloc[i, j]
        if r >= 0.90:
            pairs.append({
                "Ozellik1": ses_ozellikler[i],
                "Ozellik2": ses_ozellikler[j],
                "Korelasyon": round(corr.iloc[i, j], 4)
            })

pairs_df = pd.DataFrame(pairs).sort_values("Korelasyon", key=abs, ascending=False)
pairs_df.to_csv("multicollinearity_yuksek_korelasyon.csv", index=False)

print(f"\nKorelasyon >= 0.90 olan çift sayısı: {len(pairs_df)}")
print(pairs_df.to_string(index=False))

# --- Grup tespiti (basit kümeleme: bağlı bileşenler) ---
import itertools
threshold = 0.90
nodes = set(ses_ozellikler)
edges = [(r["Ozellik1"], r["Ozellik2"]) for _, r in pairs_df.iterrows()]

parent = {n: n for n in nodes}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    parent[find(a)] = find(b)

for a, b in edges:
    union(a, b)

groups = {}
for n in nodes:
    root = find(n)
    groups.setdefault(root, []).append(n)

print("\nBirlikte oluşan öznitelik grupları (korelasyon >= 0.90):")
for i, (root, members) in enumerate(groups.items(), 1):
    if len(members) > 1:
        print(f"  Grup {i}: {members}")

print("\nTamamlandi. CSV ve PNG dosyalari kaydedildi.")
