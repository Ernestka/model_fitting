# Author: Andrew Omame
# Date: 29 January 2026

# Least Squares for a Quadratic function
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Define the data
# -----------------------------
x = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
y = np.array([0, 1, 4, 9, 16, 5, 6, 9, 16], dtype=float)
#x = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=float)
#y = np.array([1.5, 1.8, 2.0, 1.9, 1.2], dtype=float)

# -----------------------------
# Step 2: Construct the design matrix
# For y = a x^2 + b x + c
# -----------------------------
X = np.column_stack((x**2, x, np.ones(len(x))))

# -----------------------------
# Step 3a: Least Squares Solution
# beta = (X^T X)^(-1) X^T y
# -----------------------------
beta = np.linalg.inv(X.T @ X) @ X.T @ y

a, b, c = beta

print("Estimated coefficients:")
print(f"a = {a:.4f}")
print(f"b = {b:.4f}")
print(f"c = {c:.4f}")
y_hat = a * x**2 + b * x + c

# Step 3b: Error metrics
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
# Step 4: Generate fitted values
# -----------------------------
x_fit = np.linspace(x.min(), x.max(), 200)
y_fit = a * x_fit**2 + b * x_fit + c

# -----------------------------
# Step 5: Plot the results
# -----------------------------
plt.plot(x, y, 'ro', label='Observed Data')
plt.plot(x_fit, y_fit, 'b-', label='Least Squares Quadratic Fit')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('Quadratic Polynomial Fit using Least Squares')
plt.show()

# Step 6: Residual plot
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

