# Author: Andrew Omame
# Date: 29 January 2026

# Least Squares for an Exponential function y = C e^{A x}

import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Define the data
# -----------------------------
x = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=float)
y = np.array([1.5,2.0,2.6,3.30,4.2], dtype=float)

# -----------------------------
# Step 2: Linearize the model
# Take natural logarithm:
# ln(y) = ln(C) + A x
# -----------------------------
Y = np.log(y)

# -----------------------------
# Step 3: Construct the design matrix
# For ln(y) = A x + ln(C)
# -----------------------------
X = np.column_stack((x, np.ones(len(x))))

# -----------------------------
# Step 4a: Least Squares Solution
# beta = (X^T X)^(-1) X^T Y
# -----------------------------
beta = np.linalg.inv(X.T @ X) @ X.T @ Y

A, lnC = beta
C = np.exp(lnC)

print("Estimated parameters:")
print(f"A = {A:.4f}")
print(f"C = {C:.4f}")

# -----------------------------
# Step 4b: Fitted values
# -----------------------------
y_hat = C * np.exp(A * x)

# -----------------------------
# Step 5: Error metrics
# -----------------------------
residuals = y - y_hat

SSE = np.sum(residuals**2)
MSE = np.mean(residuals**2)

SS_tot = np.sum((y - np.mean(y))**2)
R_squared = 1 - SSE / SS_tot

print(f"SSE = {SSE:.4f}")
print(f"MSE = {MSE:.4f}")
print(f"R^2 = {R_squared:.4f}")

# -----------------------------
# Step 6: Generate fitted curve
# -----------------------------
x_fit = np.linspace(x.min(), x.max(), 200)
y_fit = C * np.exp(A * x_fit)

# -----------------------------
# Step 7: Plot the results
# -----------------------------
plt.plot(x, y, 'ro', label='Observed Data')
plt.plot(x_fit, y_fit, 'b-', label='Least Squares Exponential Fit')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('Exponential Fit using Least Squares')
plt.show()

# -----------------------------
# Step 8: Residual plot
# -----------------------------
plt.figure()
plt.axhline(0)
plt.vlines(x, 0, residuals)
plt.plot(x, residuals, 'ko', label='Residuals')
plt.xlabel('x')
plt.ylabel('Residual')
plt.title('Residual Plot')
plt.legend()
plt.show()
