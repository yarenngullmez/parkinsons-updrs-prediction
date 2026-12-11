"""Within-patient naive baselines for motor_UPDRS (same 70/30 chronological split)."""
import numpy as np
import pandas as pd

df = pd.read_csv("parkinsons_updrs.data")
visits = df.groupby(["subject#", "test_time"])["motor_UPDRS"].mean().reset_index()

mean_mae, last_mae = [], []
for _, patient in visits.groupby("subject#"):
    y = patient.sort_values("test_time")["motor_UPDRS"].values
    split = int(len(y) * 0.70)
    train, test = y[:split], y[split:]
    mean_mae.append(np.abs(test - train.mean()).mean())
    last_mae.append(np.abs(test - train[-1]).mean())

print(f"Train mean baseline : MAE = {np.mean(mean_mae):.2f}")
print(f"Last value baseline : MAE = {np.mean(last_mae):.2f}")
