# ============================================================
# Author: Andrew Omame
# Maximum Likelihood Estimation
# Example: Poisson Model for Radioactive Decay Counts
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

# ------------------------------------------------------------
# Observed data
# ------------------------------------------------------------
# Number of clicks per 10-second interval
clicks_per_10sec = np.arange(18)  # 0, 1, 2, ..., 17

# Observed frequencies (counts)
observed_counts = np.array([
    1, 6, 11, 28, 56, 105, 126, 146, 164,
    161, 123, 101, 74, 53, 23, 15, 9, 5
])

# Total number of observations
N = np.sum(observed_counts)

# ------------------------------------------------------------
# MLE for Poisson
# ------------------------------------------------------------
# Weighted sample mean
lambda_hat = np.average(clicks_per_10sec, weights=observed_counts)

print(f"Estimated Poisson rate (lambdâ): {lambda_hat:.4f}")

# ------------------------------------------------------------
# Fitted Poisson distribution
# ------------------------------------------------------------
poisson_fitted = poisson.pmf(clicks_per_10sec, mu=lambda_hat) * N

# ------------------------------------------------------------
# Plot observed data and fitted Poisson distribution
# ------------------------------------------------------------
plt.figure(figsize=(10, 6))

# Observed data
plt.plot(
    clicks_per_10sec,
    observed_counts,
    marker='o',
    linestyle='--',
    label='Observed Data'
)

# Fitted Poisson
plt.plot(
    clicks_per_10sec,
    poisson_fitted,
    marker='x',
    linestyle='-',
    label='Poisson Fit (MLE)'
)

plt.xlabel('Number of Clicks per 10-Second Interval', fontsize=12)
plt.ylabel('Observed Count', fontsize=12)
plt.title('Observed Alpha Particle Emissions per 10-Second Interval', fontsize=14)

plt.xticks(np.arange(0, clicks_per_10sec.max() + 1, 1))
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
