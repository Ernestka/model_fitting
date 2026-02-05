# ============================================================
# Author: Andrew Omame
# Maximum Likelihood Estimation
# Example: Normal Model for Radioactive Decay Counts (Grouped data)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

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
# MLE for Normal Distribution
# ------------------------------------------------------------
# Weighted mean
mu_hat = np.average(clicks_per_10sec, weights=observed_counts)

# Weighted variance
sigma2_hat = np.average(
    (clicks_per_10sec - mu_hat)**2,
    weights=observed_counts
)

sigma_hat = np.sqrt(sigma2_hat)

print(f"Estimated mean (μ̂): {mu_hat:.4f} cm")
print(f"Estimated variance (σ̂²): {sigma2_hat:.4f} cm²")
print(f"Estimated standard deviation (σ̂): {sigma_hat:.4f} cm")

# ------------------------------------------------------------
# Fitted Normal distribution
# ------------------------------------------------------------
# Evaluate the normal pdf at integer points
normal_fitted = norm.pdf(
    clicks_per_10sec,
    loc=mu_hat,
    scale=sigma_hat
) * N

# ------------------------------------------------------------
# Plot observed data and fitted Normal distribution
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

# Fitted Normal
plt.plot(
    clicks_per_10sec,
    normal_fitted,
    marker='x',
    linestyle='-',
    label='Normal Fit (MLE)'
)

plt.xlabel('Number of Clicks per 10-Second Interval', fontsize=12)
plt.ylabel('Observed Count', fontsize=12)
plt.title('Observed Alpha Particle Emissions per 10-Second Interval\nNormal Approximation', fontsize=14)

plt.xticks(np.arange(0, clicks_per_10sec.max() + 1, 1))
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
