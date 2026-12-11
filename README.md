# Parkinson's Disease UPDRS Prediction

Predicting Parkinson's disease severity (UPDRS) from voice measurements with machine learning.
Graduation thesis project, Computer Engineering, Düzce University (2026).

## Data

From the UCI Machine Learning Repository (CC BY 4.0):

- [Parkinsons Telemonitoring](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring): 42 patients, 5875 recordings (A. Tsanas and M. Little)
- [Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons): 31 people, 195 recordings, patients and healthy controls (M. Little)

## Results (MAE, lower is better)

**New patients** (GroupKFold, patient-based):

| Model | Features | MAE |
|---|---|---|
| SVR | age, sex, test time | 6.50 |
| ElasticNet | all | 6.93 |
| Dummy baseline | none | 6.96 |

**Same patient over time** (motor_UPDRS, 70/30 chronological split, average of 42 patients):

| Model | Features | MAE |
|---|---|---|
| Last known value (naive) | none | 2.00 |
| Random Forest | age, sex, test time | 2.05 |
| Random Forest | all | 2.13 |
| Random Forest | voice only | 2.82 |
| Training mean (naive) | none | 2.97 |

## What I learned

- Generalising to unseen patients is hard: the models barely beat the dummy baseline.
- Voice features did not improve the best results in these experiments.
- Within a patient, simply repeating the last known score is as good as the best model, so strong baselines matter.

![Feature effect sizes, patients vs healthy controls](figures/grafik_11_etki_buyuklugu.png)
![Correlation between voice features](figures/grafik_03_korelasyon_heatmap.png)

## Run

```bash
pip install -r requirements.txt
cd src
python within_subject_model.py   # within-patient models
python baseline.py               # naive baselines
python model_karsilastirma.py    # patient-based cross-validation
```

Run `hasta1_model.py` before `hasta1_dashboard.py`. Code comments and outputs are in Turkish.

## Structure

- `src/`: scripts and data
- `results/`: saved experiment outputs
- `figures/`: selected plots

> Academic project, not a medical diagnostic tool.
