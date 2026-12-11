import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("parkinsons_updrs.data")

print("=" * 50)
print("VERİ BOYUTU:", df.shape)
print("=" * 50)

print("\nSütunlar:")
print(df.columns.tolist())

print("\nİlk 3 satır:")
print(df.head(3))

print("\nEksik veri:")
print(df.isnull().sum().sum(), "eksik değer")

print("\nHasta başına kayıt sayısı:")
print(df["subject#"].value_counts().sort_index())

print("\nHedef değişken istatistikleri:")
print(df[["motor_UPDRS", "total_UPDRS"]].describe())

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.histplot(df["motor_UPDRS"], bins=30, color="steelblue")
plt.title("motor_UPDRS Dağılımı")
plt.xlabel("motor_UPDRS")

plt.subplot(1, 2, 2)
sns.histplot(df["total_UPDRS"], bins=30, color="coral")
plt.title("total_UPDRS Dağılımı")
plt.xlabel("total_UPDRS")

plt.tight_layout()
plt.savefig("grafik_01_dagilim.png", dpi=150)
plt.show()
print("\ngrafik_01_dagilim.png kaydedildi")

plt.figure(figsize=(14, 5))
for pid in [1, 2, 3, 4, 5]:
    p = df[df["subject#"] == pid].sort_values("test_time")
    plt.plot(p["test_time"], p["motor_UPDRS"], label=f"Hasta {pid}", alpha=0.8)

plt.title("Örnek Hastalarda motor_UPDRS Zaman Serisi")
plt.xlabel("Test Zamanı (gün)")
plt.ylabel("motor_UPDRS")
plt.legend()
plt.tight_layout()
plt.savefig("grafik_02_zaman_serisi.png", dpi=150)
plt.show()
print("grafik_02_zaman_serisi.png kaydedildi")
