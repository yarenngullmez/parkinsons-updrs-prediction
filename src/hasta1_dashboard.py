"""
Hasta 1 model sonuçlarını kapsamlı dashboard olarak görselleştir
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

results_df  = pd.read_csv("hasta1_model_sonuclari.csv")
patients_df = pd.read_csv("hasta1_hasta_bazli_test.csv")

HEDEFLER = ["motor_UPDRS", "total_UPDRS"]
MODELLER  = results_df["model"].unique()
RENKLER   = {"Ridge": "#3498db", "ElasticNet": "#9b59b6",
             "RandomForest": "#2ecc71", "HistGradientBoosting": "#e67e22"}

# ─── Dashboard 1: 4 Metrik × 2 Hedef ─────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Hasta 1 ile Eğitim → 41 Hastada Test  |  Model Metrikleri",
             fontsize=15, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.45)

METRIKLER = [
    ("train_mae",  "Train MAE",  "düşük = iyi", False),
    ("test_mae",   "Test MAE",   "düşük = iyi", False),
    ("test_rmse",  "Test RMSE",  "düşük = iyi", False),
    ("test_r2",    "Test R²",    "yüksek = iyi", True),
]

for row, hedef in enumerate(HEDEFLER):
    sub = results_df[results_df["hedef"] == hedef]
    for col, (metrik, label, hint, higher_better) in enumerate(METRIKLER):
        ax = fig.add_subplot(gs[row, col])
        vals   = sub[metrik].values
        modlar = sub["model"].values
        renkler = [RENKLER[m] for m in modlar]

        best_idx = vals.argmax() if higher_better else vals.argmin()
        edge_colors = ["gold" if i == best_idx else "none" for i in range(len(vals))]
        edge_widths = [2.5   if i == best_idx else 0     for i in range(len(vals))]

        bars = ax.bar(modlar, vals, color=renkler,
                      edgecolor=edge_colors, linewidth=edge_widths)

        for bar, v in zip(bars, vals):
            ypos = bar.get_height() + abs(max(vals) - min(vals)) * 0.03
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        ax.set_title(f"{hedef.replace('_',' ')}\n{label}", fontsize=9, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylabel(label, fontsize=7)

        note = f"★ En iyi: {modlar[best_idx]}"
        ax.annotate(note, xy=(0.5, -0.38), xycoords="axes fraction",
                    ha="center", fontsize=6.5, color="goldenrod")

plt.savefig("hasta1_dashboard_metrikler.png", dpi=160, bbox_inches="tight")
plt.close()
print("Kaydedildi: hasta1_dashboard_metrikler.png")


# ─── Dashboard 2: Hasta bazlı MAE + Gerçek/Tahmin Ort karşılaştırması ─────────
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle("Hasta 1 Modeli — Test Hastalarında Performans Dağılımı",
             fontsize=14, fontweight="bold")

for row, hedef in enumerate(HEDEFLER):
    sub = patients_df[patients_df["hedef"] == hedef].copy()

    ax = axes[row][0]
    sub_s = sub.sort_values("MAE")
    q75 = sub_s["MAE"].quantile(0.75)
    med = sub_s["MAE"].median()
    bar_colors = ["#e74c3c" if v > q75 else "#f39c12" if v > med else "#2ecc71"
                  for v in sub_s["MAE"]]
    ax.bar(range(len(sub_s)), sub_s["MAE"], color=bar_colors, width=0.8)
    ax.set_xticks(range(len(sub_s)))
    ax.set_xticklabels([f"H{int(x)}" for x in sub_s["subject#"]], rotation=90, fontsize=6.5)
    ax.axhline(sub_s["MAE"].mean(), color="navy", linestyle="--", linewidth=1.5,
               label=f"Ort={sub_s['MAE'].mean():.2f}")
    ax.axhline(sub_s["MAE"].median(), color="darkorange", linestyle=":", linewidth=1.5,
               label=f"Med={sub_s['MAE'].median():.2f}")
    ax.set_title(f"{hedef} — Hasta MAE (küçükten büyüğe)", fontsize=11, fontweight="bold")
    ax.set_ylabel("MAE")
    ax.legend(fontsize=9)
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor="#2ecc71", label="Alt %50"),
                    Patch(facecolor="#f39c12", label="%50-75"),
                    Patch(facecolor="#e74c3c", label="Üst %25")]
    ax.legend(handles=legend_elems + ax.get_legend_handles_labels()[0][:2], fontsize=7.5)

    ax2 = axes[row][1]
    ax2.scatter(sub["gercek_ort"], sub["tahmin_ort"],
                c=sub["MAE"], cmap="RdYlGn_r", s=70, alpha=0.85, edgecolors="k", linewidth=0.4)
    mn = min(sub["gercek_ort"].min(), sub["tahmin_ort"].min()) - 2
    mx = max(sub["gercek_ort"].max(), sub["tahmin_ort"].max()) + 2
    ax2.plot([mn, mx], [mn, mx], "k--", linewidth=1.2, label="Mükemmel tahmin")
    sm = plt.cm.ScalarMappable(cmap="RdYlGn_r",
                                norm=plt.Normalize(sub["MAE"].min(), sub["MAE"].max()))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.04, pad=0.02)
    cbar.set_label("MAE", fontsize=9)
    for _, r in sub.iterrows():
        ax2.annotate(f"H{int(r['subject#'])}", (r["gercek_ort"], r["tahmin_ort"]),
                     fontsize=5.5, ha="center", va="bottom", alpha=0.7)
    ax2.set_xlabel("Gerçek Ortalama", fontsize=10)
    ax2.set_ylabel("Tahmin Ortalama", fontsize=10)
    ax2.set_title(f"{hedef} — Gerçek vs Tahmin Ortalama (nokta = hasta)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig("hasta1_dashboard_hastalar.png", dpi=160, bbox_inches="tight")
plt.close()
print("Kaydedildi: hasta1_dashboard_hastalar.png")


# ─── Dashboard 3: Normalize Karşılaştırma ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Metrikleri — Normalize Karşılaştırma (düşük = kötü performans)",
             fontsize=13, fontweight="bold")

for ax, hedef in zip(axes, HEDEFLER):
    sub = results_df[results_df["hedef"] == hedef].copy()

    sub["mae_score"]  = 1 - (sub["test_mae"]  - sub["test_mae"].min())  / (sub["test_mae"].max()  - sub["test_mae"].min()  + 1e-9)
    sub["rmse_score"] = 1 - (sub["test_rmse"] - sub["test_rmse"].min()) / (sub["test_rmse"].max() - sub["test_rmse"].min() + 1e-9)
    sub["r2_score"]   = (sub["test_r2"] - sub["test_r2"].min()) / (sub["test_r2"].max() - sub["test_r2"].min() + 1e-9)

    x = np.arange(len(sub))
    w = 0.25
    ax.bar(x - w, sub["mae_score"],  w, label="MAE Score",  color="#3498db", alpha=0.85)
    ax.bar(x,     sub["rmse_score"], w, label="RMSE Score", color="#9b59b6", alpha=0.85)
    ax.bar(x + w, sub["r2_score"],   w, label="R² Score",   color="#2ecc71", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(sub["model"], rotation=20, fontsize=9)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Normalize Skor (yüksek = iyi)", fontsize=9)
    ax.set_title(f"{hedef}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)

    for _, r in sub.iterrows():
        xi = list(sub["model"]).index(r["model"])
        ax.text(xi - w, r["mae_score"]  + 0.03, f"{r['test_mae']:.2f}",  ha="center", fontsize=6.5, color="#2c3e50")
        ax.text(xi,     r["rmse_score"] + 0.03, f"{r['test_rmse']:.2f}", ha="center", fontsize=6.5, color="#2c3e50")
        ax.text(xi + w, r["r2_score"]   + 0.03, f"{r['test_r2']:.3f}",   ha="center", fontsize=6.5, color="#2c3e50")

plt.tight_layout()
plt.savefig("hasta1_dashboard_normalize.png", dpi=160, bbox_inches="tight")
plt.close()
print("Kaydedildi: hasta1_dashboard_normalize.png")

print("\nTum dashboardlar tamamlandi.")
