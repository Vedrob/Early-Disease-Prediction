"""Generate 4,500 synthetic, clinically-plausible records and merge with the
teacher's 500-row dataset.csv -> data/dataset_extended.csv (5,000 rows).

Same columns as dataset.csv:
    patient_id, age, bmi, blood_pressure, glucose, cholesterol, smoking, label
cleaning step must detect. Synthetic data only - NOT real patients.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
orig = pd.read_csv("data/dataset_original.csv")

N = 4500
age = rng.integers(25, 81, N)
smoking = rng.binomial(1, 0.28, N)
bmi = np.clip(rng.normal(25 + 0.04 * (age - 50), 4.5, N), 16, 48).round(1)
bp = np.clip(rng.normal(112 + 0.35 * (age - 50) + 0.6 * (bmi - 25), 12, N), 70, 190).round().astype(int)
glucose = np.clip(rng.normal(98 + 0.25 * (age - 50) + 1.2 * (bmi - 25), 20, N), 65, 320).round().astype(int)
chol = np.clip(rng.normal(190 + 0.5 * (age - 50) + 1.5 * (bmi - 25) + 8 * smoking, 32, N), 120, 340).round().astype(int)

z = (0.045 * (age - 50) + 0.07 * (bmi - 25) + 0.025 * (bp - 120)
     + 0.03 * (glucose - 100) + 0.012 * (chol - 200) + 0.55 * smoking)

# find intercept so classes are ~50/50 ("balanced synthetic records")
lo, hi = -10.0, 10.0
for _ in range(60):
    mid = (lo + hi) / 2
    if (1 / (1 + np.exp(-(z + mid)))).mean() < 0.5:
        lo = mid
    else:
        hi = mid
p = 1 / (1 + np.exp(-(z + mid)))
label = rng.binomial(1, p)

syn = pd.DataFrame(dict(age=age, bmi=bmi, blood_pressure=bp, glucose=glucose,
                        cholesterol=chol, smoking=smoking, label=label))

# inject ~3% anomalies (implausible readings)
idx = rng.choice(N, int(0.03 * N), replace=False)
for i, j in enumerate(idx):
    k = i % 4
    if k == 0:
        syn.loc[j, "glucose"] = 0
    elif k == 1:
        syn.loc[j, "bmi"] = float(rng.choice([0.0, 72.5, 95.0]))
    elif k == 2:
        syn.loc[j, "blood_pressure"] = int(rng.choice([0, 260, 300]))
    else:
        syn.loc[j, "cholesterol"] = int(rng.choice([0, 620, 800]))

syn.insert(0, "patient_id", [f"P{i:04d}" for i in range(501, 501 + N)])
full = pd.concat([orig, syn[orig.columns]], ignore_index=True)
full.to_csv("data/dataset_extended.csv", index=False)
syn.loc[idx].assign(row_in_file=idx + 500).to_csv("data/anomalies_injected_log.csv", index=False)

print(full.shape)
print("label balance:\n", full.label.value_counts(normalize=True).round(3))
print("anomalies injected:", len(idx))
