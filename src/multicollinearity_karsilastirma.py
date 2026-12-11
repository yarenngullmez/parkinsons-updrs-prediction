"""
İki veri seti üzerinde multicollinearity karşılaştırması:
  - parkinsons_updrs.data  (regresyon, 42 PD hastası)
  - parkinsons.data        (sınıflandırma, 23 PD + 8 sağlıklı)

Ortak öznitelikler eşleştirilerek VIF ve korelasyon sonuçları karşılaştırılır.
Tutarlı bulgular metodolojik güvenilirliği artırır.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ── 1. Veri yükle ─────────────────────────────────────────────────────────────
updrs = pd.read_csv("parkinsons_updrs.data")
binar = pd.read_csv("parkinsons.data")

# ── 2. Ortak öznitelik eşlemesi ───────────────────────────────────────────────
# UPDRS adı  →  Binary adı
ESLEME = {
    "Jitter(%)":    "MDVP:Jitter(%)",
    "Jitter(Abs)":  "MDVP:Jitter(Abs)",
    "Jitter:RAP":   "MDVP:RAP",
    "Jitter:PPQ5":  "MDVP:PPQ",
    "Jitter:DDP":   "Jitter:DDP",
    "Shimmer":      "MDVP:Shimmer",
    "Shimmer(dB)":  "MDVP:Shimmer(dB)",
    "Shimmer:APQ3": "Shimmer:APQ3",
    "Shimmer:APQ5": "Shimmer:APQ5",
    "Shimmer:APQ11":"MDVP:APQ",
    "Shimmer:DDA":  "Shimmer:DDA",
    "NHR":          "NHR",
    "HNR":          "HNR",
    "RPDE":         "RPDE",
    "DFA":          "DFA",
    "PPE":          "PPE",
}

UPDRS_COLS  = list(ESLEME.keys())
BINARY_COLS = list(ESLEME.values())
KISALT      = {v: k for k, v in ESLEME.items()}   # binary → kısa ad

# ── 3. VIF hesabı ─────────────────────────────────────────────────────────────
def vif_hesapla(df, cols, label):
    X = df[cols].dropna()
    vif_vals = [variance_inflation_factor(X.values, i) for i in range(len(cols))]
    return pd.DataFrame({"Ozellik": cols, f"VIF_{label}": vif_vals})

vif_updrs  = vif_hesapla(updrs, UPDRS_COLS,  "UPDRS")
vif_binary = vif_hesapla(binar, BINARY_COLS, "Binary")

# Eşleştir
vif_binary["Ozellik"] = vif_binary["Ozellik"].map(KISALT)
vif_kars = vif_updrs.merge(vif_binary, on="Ozellik").sort_values("VIF_UPDRS", ascending=False)
vif_kars["Tutarli"] = ((vif_kars["VIF_UPDRS"] > 10) == (vif_kars["VIF_Binary"] > 10))

vif_kars.to_csv("multicollinearity_vif_karsilastirma.csv", index=False)

print("VIF KARŞILAŞTIRMASI (UPDRS vs Binary, eşik=10)")
print(f"{'Öznitelik':<16} {'VIF_UPDRS':>12} {'VIF_Binary':>12} {'Tutarlı':>10}")
print("-" * 55)
for _, r in vif_kars.iterrows():
    flag = "OK" if r["Tutarli"] else "!! FARKI VAR"
    print(f"{r['Ozellik']:<16} {r['VIF_UPDRS']:>12.1f} {r['VIF_Binary']:>12.1f} {flag:>10}")

tutarli_n = vif_kars["Tutarli"].sum()
print(f"\nVIF eşiği tutarlılığı: {tutarli_n}/{len(vif_kars)} öznitelik tutarlı")

# ── 4. Korelasyon matrisleri ──────────────────────────────────────────────────
corr_updrs  = updrs[UPDRS_COLS].corr()
corr_binary = binar[BINARY_COLS].corr()
corr_binary.index   = [KISALT[c] for c in corr_binary.index]
corr_binary.columns = [KISALT[c] for c in corr_binary.columns]

# Korelasyon fark matrisi
corr_diff = (corr_updrs - corr_binary).abs()

# Yüksek korelasyonlu çiftler (≥0.90) — her iki sette de var mı?
def yuksek_ciftler(corr, label, esik=0.90):
    ciftler = []
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            r = corr.iloc[i, j]
            if abs(r) >= esik:
                ciftler.append((corr.columns[i], corr.columns[j], round(r, 4)))
    return pd.DataFrame(ciftler, columns=["Oz1", "Oz2", f"r_{label}"])

cift_updrs  = yuksek_ciftler(corr_updrs,  "UPDRS")
cift_binary = yuksek_ciftler(corr_binary, "Binary")

ortak = cift_updrs.merge(cift_binary, on=["Oz1", "Oz2"], how="outer", indicator=True)
ortak.to_csv("multicollinearity_cift_karsilastirma.csv", index=False)

print(f"\nYuksek korelasyonlu ciftler (|r|>=0.90):")
print(f"  UPDRS  veri setinde : {len(cift_updrs)}")
print(f"  Binary veri setinde : {len(cift_binary)}")
ikisinde = (ortak["_merge"] == "both").sum()
print(f"  Her iki sette de    : {ikisinde} (tutarli tespit)")

# ── 5. Grafik 1: VIF karşılaştırma yan yana ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

for ax, col, title, renk in [
    (axes[0], "VIF_UPDRS",  "UPDRS (Regresyon)",       "#3498db"),
    (axes[1], "VIF_Binary", "Binary (PD vs Sağlıklı)",  "#e74c3c"),
]:
    renkler = [renk if v > 10 else "lightgray" for v in vif_kars[col]]
    ax.barh(vif_kars["Ozellik"], vif_kars[col], color=renkler)
    ax.axvline(10, color="red", linestyle="--", linewidth=1.2, label="VIF=10")
    ax.set_xlabel("VIF Değeri", fontsize=10)
    ax.set_title(f"VIF — {title}", fontsize=11)
    ax.legend()
    for i, v in enumerate(vif_kars[col]):
        ax.text(v + 0.5, i, f"{v:.0f}", va="center", fontsize=7.5)

plt.suptitle("VIF Karşılaştırması: Her İki Veri Setinde Çoklu Bağlantı", fontsize=13)
plt.tight_layout()
plt.savefig("grafik_14_vif_karsilastirma.png", dpi=150)
plt.close()
print("\ngrafik_14_vif_karsilastirma.png kaydedildi")

# ── 6. Grafik 2: Korelasyon fark ısı haritası ─────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(21, 7))

for ax, mat, title in [
    (axes[0], corr_updrs,  "UPDRS Korelasyon"),
    (axes[1], corr_binary, "Binary Korelasyon"),
    (axes[2], corr_diff,   "Mutlak Fark (UPDRS − Binary)"),
]:
    cmap  = "RdYlGn_r" if "Fark" not in title else "Oranges"
    vmin_ = -1 if "Fark" not in title else 0
    vmax_ =  1 if "Fark" not in title else 0.5
    sns.heatmap(mat, ax=ax, cmap=cmap, vmin=vmin_, vmax=vmax_,
                annot=True, fmt=".2f", annot_kws={"size": 5.5},
                linewidths=0.3, square=True)
    ax.set_title(title, fontsize=11)
    ax.tick_params(labelsize=7)

plt.suptitle("Korelasyon Matrisi Karşılaştırması — UPDRS vs Binary Veri Seti", fontsize=13)
plt.tight_layout()
plt.savefig("grafik_15_korelasyon_karsilastirma.png", dpi=150)
plt.close()
print("grafik_15_korelasyon_karsilastirma.png kaydedildi")

# ── 7. Grafik 3: Korelasyon farklarının dağılımı ──────────────────────────────
mask = np.triu(np.ones_like(corr_diff, dtype=bool))
diff_vals = corr_diff.values[~mask]

plt.figure(figsize=(9, 5))
plt.hist(diff_vals, bins=30, color="#3498db", edgecolor="white", alpha=0.85)
plt.axvline(diff_vals.mean(), color="red", linestyle="--",
            label=f"Ortalama fark = {diff_vals.mean():.3f}")
plt.xlabel("Korelasyon Mutlak Farkı", fontsize=11)
plt.ylabel("Çift Sayısı", fontsize=11)
plt.title("İki Veri Setindeki Korelasyon Değerleri Ne Kadar Benzer?\n"
          "(Fark küçükse: multicollinearity bulguları tutarlı)", fontsize=11)
plt.legend()
plt.tight_layout()
plt.savefig("grafik_16_korelasyon_fark_dagilim.png", dpi=150)
plt.close()
print("grafik_16_korelasyon_fark_dagilim.png kaydedildi")

print(f"\nOrtalama korelasyon farkı: {diff_vals.mean():.4f}")
print(f"Maksimum korelasyon farkı: {diff_vals.max():.4f}")
print("\nTamamlandı.")
