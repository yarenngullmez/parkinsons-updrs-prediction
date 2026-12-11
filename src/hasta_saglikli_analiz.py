import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

df = pd.read_csv("parkinsons.data")

OZELLIKLER = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "spread1", "spread2", "D2", "PPE"
]

hasta    = df[df["status"] == 1][OZELLIKLER]
saglikli = df[df["status"] == 0][OZELLIKLER]

print(f"Parkinson hastası  : {len(hasta)} kayıt")
print(f"Sağlıklı kontrol   : {len(saglikli)} kayıt")

# --- İstatistik tablosu ---
rows = []
for oz in OZELLIKLER:
    h  = hasta[oz].dropna()
    s  = saglikli[oz].dropna()
    stat, p = stats.mannwhitneyu(h, s, alternative="two-sided")
    # rank-biserial etki büyüklüğü
    n1, n2 = len(h), len(s)
    r_rb = 1 - (2 * stat) / (n1 * n2)
    rows.append({
        "Ozellik":      oz,
        "Hasta_Ort":    round(h.mean(),  4),
        "Hasta_Std":    round(h.std(),   4),
        "Saglikli_Ort": round(s.mean(),  4),
        "Saglikli_Std": round(s.std(),   4),
        "MWU_p":        round(p,         6),
        "Etki_r":       round(r_rb,      4),
        "Anlamli":      "EVET" if p < 0.05 else "hayir"
    })

tablo = pd.DataFrame(rows).sort_values("Etki_r", key=abs, ascending=False).reset_index(drop=True)
tablo.to_csv("hasta_saglikli_istatistik.csv", index=False)

print("\n" + "=" * 100)
print("HASTA vs SAĞLIKLI — Öznitelik İstatistikleri (MWU testi, etki büyüklüğüne göre sıralı)")
print("=" * 100)
print(f"{'Öznitelik':<22} {'Hasta Ort±Std':>20} {'Sağlıklı Ort±Std':>22} {'p-değeri':>12} {'r':>8} {'Anlamlı':>9}")
print("-" * 100)
for _, r in tablo.iterrows():
    hasta_str    = f"{r['Hasta_Ort']:.4f} ± {r['Hasta_Std']:.4f}"
    saglikli_str = f"{r['Saglikli_Ort']:.4f} ± {r['Saglikli_Std']:.4f}"
    print(f"{r['Ozellik']:<22} {hasta_str:>20} {saglikli_str:>22} {r['MWU_p']:>12.6f} {r['Etki_r']:>8.4f} {r['Anlamli']:>9}")

anlamli_n = (tablo["MWU_p"] < 0.05).sum()
print(f"\nAnlamlı öznitelik sayısı (p < 0.05): {anlamli_n} / {len(OZELLIKLER)}")

# --- Grafik 1: Etki büyüklüğü sıralaması ---
plt.figure(figsize=(12, 7))
renkler = ["#c0392b" if abs(r) >= 0.5 else "#e67e22" if abs(r) >= 0.3 else "#3498db"
           for r in tablo["Etki_r"]]
bars = plt.barh(range(len(tablo)), tablo["Etki_r"].abs(), color=renkler)
plt.yticks(range(len(tablo)), tablo["Ozellik"], fontsize=9)
plt.xlabel("Etki Büyüklüğü  |r|  (rank-biserial)", fontsize=11)
plt.title("Özniteliklerin Hasta / Sağlıklı Ayrım Gücü\n"
          "Kırmızı |r|≥0.5 (güçlü)  Turuncu |r|≥0.3 (orta)  Mavi (zayıf)", fontsize=12)
plt.axvline(0.5, color="#c0392b", linestyle="--", linewidth=0.8, alpha=0.6)
plt.axvline(0.3, color="#e67e22", linestyle="--", linewidth=0.8, alpha=0.6)
for bar, val in zip(bars, tablo["Etki_r"].abs()):
    plt.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
             f"{val:.3f}", va="center", fontsize=7)
plt.tight_layout()
plt.savefig("grafik_11_etki_buyuklugu.png", dpi=150)
plt.close()
print("\ngrafik_11_etki_buyuklugu.png kaydedildi")

# --- Grafik 2: Violin plot — en ayrıştırıcı 9 öznitelik ---
top9 = tablo.head(9)["Ozellik"].tolist()
df_long = df[["status"] + top9].melt(id_vars="status", var_name="Ozellik", value_name="Deger")
df_long["Grup"] = df_long["status"].map({1: "Hasta (PD)", 0: "Sağlıklı"})

fig, axes = plt.subplots(3, 3, figsize=(15, 11))
axes = axes.flatten()

palette = {"Hasta (PD)": "#c0392b", "Sağlıklı": "#2ecc71"}

for i, oz in enumerate(top9):
    sub = df_long[df_long["Ozellik"] == oz]
    sns.violinplot(data=sub, x="Grup", y="Deger", palette=palette,
                   inner="box", ax=axes[i], linewidth=1.2)
    p_val = tablo[tablo["Ozellik"] == oz]["MWU_p"].values[0]
    r_val = tablo[tablo["Ozellik"] == oz]["Etki_r"].values[0]
    axes[i].set_title(f"{oz}\np={p_val:.1e}  |r|={abs(r_val):.3f}", fontsize=9)
    axes[i].set_xlabel("")
    axes[i].set_ylabel("")

plt.suptitle("En Ayrıştırıcı 9 Öznitelik — Hasta vs Sağlıklı Dağılımı", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("grafik_12_violin_top9.png", dpi=150, bbox_inches="tight")
plt.close()
print("grafik_12_violin_top9.png kaydedildi")

# --- Grafik 3: Normalize ortalama karşılaştırma (radar benzeri bar) ---
scaler_mean = df[OZELLIKLER].mean()
scaler_std  = df[OZELLIKLER].std() + 1e-9

hasta_norm    = ((hasta[OZELLIKLER].mean()    - scaler_mean) / scaler_std)
saglikli_norm = ((saglikli[OZELLIKLER].mean() - scaler_mean) / scaler_std)

x = np.arange(len(OZELLIKLER))
width = 0.38

fig, ax = plt.subplots(figsize=(16, 6))
ax.bar(x - width / 2, hasta_norm,    width, label="Hasta (PD)",  color="#c0392b", alpha=0.82)
ax.bar(x + width / 2, saglikli_norm, width, label="Sağlıklı",    color="#2ecc71", alpha=0.82)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(OZELLIKLER, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Z-Score (popülasyon ortalamasına uzaklık)", fontsize=10)
ax.set_title("Normalize Öznitelik Ortalamaları — Hasta vs Sağlıklı", fontsize=12)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("grafik_13_normalize_ortalama.png", dpi=150)
plt.close()
print("grafik_13_normalize_ortalama.png kaydedildi")

print("\nTamamlandı. Çıktılar: hasta_saglikli_istatistik.csv + grafik_11/12/13.png")
