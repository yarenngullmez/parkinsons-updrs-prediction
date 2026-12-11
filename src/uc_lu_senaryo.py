"""
3-lü Senaryo Karşılaştırması — Tek Hasta ile Eğitim
=====================================================
Eğitim için hangi hastanın seçildiği genelleme başarısını nasıl etkiler?

Senaryo 1 — Hasta 1 (keyfi seçim, mevcut yaklaşım)
Senaryo 2 — En Temsili Hasta (popülasyon ortalamasına en yakın, düşük iç std)
Senaryo 3 — En Aykırı Hasta  (popülasyon ortalamasından en uzak, yüksek iç std)

Her senaryo aynı test setinde (3 eğitim hastası dışındaki tüm hastalar) test edilir.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("parkinsons_updrs.data")

SES = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE"
]
HEDEF = "motor_UPDRS"

# ── 1. Hasta profilleri ────────────────────────────────────────────────────────
hasta_means = df.groupby("subject#")[SES].mean()
hasta_stds  = df.groupby("subject#")[SES].std()

pop_mean = hasta_means.mean()
pop_std  = hasta_means.std()

# Normalize Öklid uzaklığı
hasta_norm = (hasta_means - pop_mean) / (pop_std + 1e-9)
uzaklik    = hasta_norm.apply(lambda row: np.linalg.norm(row), axis=1)
ort_std    = hasta_stds.mean(axis=1)

profil = pd.DataFrame({"Uzaklik": uzaklik, "OrtStd": ort_std})

# Temsililik skoru: uzaklık + std sıralamalarının toplamı
score_temsili = profil["Uzaklik"].rank() + profil["OrtStd"].rank()
score_aykiri  = (-profil["Uzaklik"]).rank() + (-profil["OrtStd"]).rank()

en_temsili_id = int(score_temsili.idxmin())
en_aykiri_id  = int(score_aykiri.idxmin())
hasta1_id     = 1

print("=" * 60)
print("HASTA SEÇİM ANALİZİ")
print("=" * 60)
print(f"  Senaryo 1 — Hasta {hasta1_id:<3}  (keyfi seçim)")
print(f"  Senaryo 2 — Hasta {en_temsili_id:<3}  (EN TEMSİLİ: uzaklık={profil.loc[en_temsili_id,'Uzaklik']:.3f}, std={profil.loc[en_temsili_id,'OrtStd']:.4f})")
print(f"  Senaryo 3 — Hasta {en_aykiri_id:<3}  (EN AYKIRI:  uzaklık={profil.loc[en_aykiri_id,'Uzaklik']:.3f}, std={profil.loc[en_aykiri_id,'OrtStd']:.4f})")

# Tüm hastaların sıra bilgisi
sira_updrs = score_temsili.rank().astype(int)
print(f"\n  Hasta 1'in temsililik sırası: {sira_updrs[hasta1_id]}/{len(sira_updrs)} "
      f"(1=en temsili, {len(sira_updrs)}=en aykırı)")

# ── 2. Test seti: 3 eğitim hastası dışındakiler ──────────────────────────────
egitim_ids = {hasta1_id, en_temsili_id, en_aykiri_id}
test_df    = df[~df["subject#"].isin(egitim_ids)]
y_test     = test_df[HEDEF].values

print(f"\n  Test seti: {test_df['subject#'].nunique()} hasta, {len(test_df)} kayıt")

# ── 3. Model eğit ve test et ──────────────────────────────────────────────────
senaryolar = [
    (hasta1_id,     "S1: Hasta 1 (keyfi)"),
    (en_temsili_id, f"S2: Hasta {en_temsili_id} (en temsili)"),
    (en_aykiri_id,  f"S3: Hasta {en_aykiri_id} (en aykırı)"),
]

sonuclar = []
hasta_bazli = []

print("\n" + "=" * 60)
print("EĞİTİM SONUÇLARI")
print("=" * 60)

for hid, etiket in senaryolar:
    egitim = df[df["subject#"] == hid]
    model  = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(egitim[SES], egitim[HEDEF])

    y_pred = model.predict(test_df[SES])
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)

    print(f"\n  {etiket}")
    print(f"    Eğitim kayıtları : {len(egitim)}")
    print(f"    MAE  = {mae:.3f}")
    print(f"    RMSE = {rmse:.3f}")
    print(f"    R²   = {r2:.3f}")

    sonuclar.append({"Senaryo": etiket, "EgitimN": len(egitim),
                     "MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 3)})

    # Hasta bazlı MAE
    for pid in sorted(test_df["subject#"].unique()):
        p      = test_df[test_df["subject#"] == pid]
        yp     = model.predict(p[SES])
        mae_p  = mean_absolute_error(p[HEDEF].values, yp)
        hasta_bazli.append({"Senaryo": etiket, "subject#": pid, "MAE": round(mae_p, 3)})

ozet_df     = pd.DataFrame(sonuclar)
hb_df       = pd.DataFrame(hasta_bazli)

ozet_df.to_csv("uc_lu_senaryo_ozet.csv",      index=False)
hb_df.to_csv("uc_lu_senaryo_hasta_bazli.csv", index=False)

print("\n" + "=" * 60)
print("KARŞILAŞTIRMA ÖZETİ")
print("=" * 60)
print(ozet_df.to_string(index=False))

# Gelişim yüzdesi
mae_s1 = ozet_df[ozet_df["Senaryo"].str.startswith("S1")]["MAE"].values[0]
mae_s2 = ozet_df[ozet_df["Senaryo"].str.startswith("S2")]["MAE"].values[0]
mae_s3 = ozet_df[ozet_df["Senaryo"].str.startswith("S3")]["MAE"].values[0]

print(f"\n  Temsili hasta, keyfi (Hasta 1) yerine kullanılırsa: "
      f"{'%+.1f' % ((mae_s2 - mae_s1) / mae_s1 * 100)} MAE değişimi")
print(f"  Aykırı hasta,  keyfi (Hasta 1) yerine kullanılırsa: "
      f"{'%+.1f' % ((mae_s3 - mae_s1) / mae_s1 * 100)} MAE değişimi")

# ── 4. Grafik 1: 3 metrik yan yana ────────────────────────────────────────────
etiketler = [r["Senaryo"] for _, r in ozet_df.iterrows()]
renkler   = ["#95a5a6", "#2ecc71", "#e74c3c"]
metrikler = ["MAE", "RMSE", "R2"]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, met in zip(axes, metrikler):
    vals = ozet_df[met].values
    bars = ax.bar(etiketler, vals, color=renkler, width=0.5)
    ax.set_title(met, fontsize=12)
    ax.set_ylabel(met)
    ax.tick_params(axis="x", labelsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.015,
                f"{v:.3f}", ha="center", fontsize=9)
    if met in ("MAE", "RMSE"):
        ax.set_ylim(0, max(vals) * 1.18)
    else:
        mn = min(0, min(vals) * 1.1)
        ax.set_ylim(mn, max(vals) * 1.15)

plt.suptitle("3 Senaryo Karşılaştırması\nKim ile eğitirsen o kadar iyi genellersin?",
             fontsize=12)
plt.tight_layout()
plt.savefig("grafik_17_uc_senaryo_metrik.png", dpi=150)
plt.close()
print("\ngrafik_17_uc_senaryo_metrik.png kaydedildi")

# ── 5. Grafik 2: Hasta bazlı MAE kutu grafikleri ─────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
s_etiketler = ozet_df["Senaryo"].tolist()
veri = [hb_df[hb_df["Senaryo"] == s]["MAE"].values for s in s_etiketler]

bp = ax.boxplot(veri, patch_artist=True, widths=0.5,
                medianprops=dict(color="black", linewidth=2))
for patch, renk in zip(bp["boxes"], renkler):
    patch.set_facecolor(renk)
    patch.set_alpha(0.75)

ax.set_xticklabels(s_etiketler, fontsize=9)
ax.set_ylabel("Hasta Bazlı MAE")
ax.set_title("Test Hastalarında MAE Dağılımı\n(Kutu dar ve aşağıda = tutarlı ve iyi genelleme)")
plt.tight_layout()
plt.savefig("grafik_18_uc_senaryo_boxplot.png", dpi=150)
plt.close()
print("grafik_18_uc_senaryo_boxplot.png kaydedildi")

# ── 6. Grafik 3: Hasta profili — 3 senaryo noktası işaretli ──────────────────
profil_sira = profil.sort_values("Uzaklik").reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
highlight = {hasta1_id: ("#95a5a6", "Hasta 1 (keyfi)"),
             en_temsili_id: ("#2ecc71", f"Hasta {en_temsili_id} (temsili)"),
             en_aykiri_id:  ("#e74c3c", f"Hasta {en_aykiri_id} (aykırı)")}

for ax, col, ylabel, title in [
    (axes[0], "Uzaklik", "Pop. Ort. Uzaklığı", "Hasta Uzaklık Profili"),
    (axes[1], "OrtStd",  "Ortalama İç Std",    "Hasta İç Değişkenliği"),
]:
    bar_renkler = []
    for hid in profil_sira["subject#"]:
        if hid in highlight:
            bar_renkler.append(highlight[hid][0])
        else:
            bar_renkler.append("lightgray")

    ax.bar(range(len(profil_sira)), profil_sira[col].values, color=bar_renkler)
    ax.set_xlabel("Sıralı Hasta")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    for hid, (renk, etiket) in highlight.items():
        idx = profil_sira[profil_sira["subject#"] == hid].index
        if len(idx):
            ax.bar(idx[0], profil_sira.loc[idx[0], col], color=renk, label=etiket)
    ax.legend(fontsize=8)

plt.suptitle("42 Hasta Profili — Senaryo Hastaları İşaretli", fontsize=12)
plt.tight_layout()
plt.savefig("grafik_19_hasta_profil_isaretli.png", dpi=150)
plt.close()
print("grafik_19_hasta_profil_isaretli.png kaydedildi")

print("\nTamamlandı.")
