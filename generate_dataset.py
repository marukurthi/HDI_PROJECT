"""
Generates a synthetic-but-realistic dataset of socio-economic indicators and the
resulting HDI score, using the actual UNDP HDI methodology (geometric mean of
Health, Education, and Income indices) plus a small amount of noise to mimic
real-world measurement variation. This stands in for the raw UNDP Human
Development Report indicator tables.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 800

# Realistic ranges based on UNDP Human Development Report indicator bounds
life_expectancy = np.random.uniform(50, 85, N)
mean_years_schooling = np.random.uniform(1, 14, N)
expected_years_schooling = np.random.uniform(5, 20, N)
gni_per_capita = np.random.lognormal(mean=8.5, sigma=1.1, size=N)
gni_per_capita = np.clip(gni_per_capita, 300, 120000)

# --- UNDP HDI sub-indices ---
LE_MIN, LE_MAX = 20, 85
health_index = (life_expectancy - LE_MIN) / (LE_MAX - LE_MIN)

MYS_MAX, EYS_MAX = 15, 18
mys_index = np.clip(mean_years_schooling / MYS_MAX, 0, 1)
eys_index = np.clip(expected_years_schooling / EYS_MAX, 0, 1)
education_index = (mys_index + eys_index) / 2

GNI_MIN, GNI_MAX = 100, 75000
income_index = (np.log(gni_per_capita) - np.log(GNI_MIN)) / (np.log(GNI_MAX) - np.log(GNI_MIN))
income_index = np.clip(income_index, 0, 1)

hdi = (health_index * education_index * income_index) ** (1 / 3)
hdi = hdi + np.random.normal(0, 0.01, N)   # small measurement noise
hdi = np.clip(hdi, 0, 1)

def categorize(score):
    if score < 0.550:
        return "Low"
    elif score < 0.700:
        return "Medium"
    elif score < 0.800:
        return "High"
    else:
        return "Very High"

df = pd.DataFrame({
    "life_expectancy": life_expectancy.round(1),
    "mean_years_schooling": mean_years_schooling.round(1),
    "expected_years_schooling": expected_years_schooling.round(1),
    "gni_per_capita": gni_per_capita.round(0),
    "hdi_score": hdi.round(3),
})
df["hdi_category"] = df["hdi_score"].apply(categorize)

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df.to_csv(os.path.join(BASE_DIR, "data", "hdi_dataset.csv"), index=False)
print(df.head())
print(df.shape)
print(df["hdi_category"].value_counts())
