# Author: Andrew Omame
# Date: 29 January 2026

# Least Squares for an SIR Model
# Import necessary libraries
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from datetime import date, timedelta
import pandas as pd

# Load data from CSV
#Data = pd.read_csv("C:/Users/omame/OneDrive/Documents/Data.csv")
#y = np.array(Data["SICK"])
#t = np.array(Data["DAY"])

# Load data from Excel
#Data = pd.read_excel("C:/Users/omame/OneDrive/Documents/Data.xlsx")
#y = np.array(Data["SICK"])
#t = np.array(Data["DAY"])

# Type in the data
y = np.array([100, 500, 3500, 15000, 25000, 26000, 16000, 9000, 4500])
t = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])

# Define the SIR model
def SIR_model(t, y, beta, gamma):
    S, I, R = y
    dSdt = -beta * S * I
    dIdt = beta * S * I - gamma * I
    dRdt = gamma * I
    return [dSdt, dIdt, dRdt]

# Define the objective function
def objective_function(params, t, y):
    beta, gamma = params
    y0 = [S0, I0, R0]
    solution = solve_ivp(lambda t, y: SIR_model(t, y, beta, gamma),
                         [t[0], t[-1]], y0, t_eval=t)
    I_fit = solution.y[1]
    mse = np.mean((y - I_fit) ** 2)
    return mse

# Initial conditions
S0 = 100000
I0 = 100
R0 = 0

# Parameter bounds
bounds = [(0, 1), (0, 1)]

# Minimize the objective function
result = minimize(objective_function, [0.00005, 0.1], args=(t, y), bounds=bounds)
beta, gamma = result.x

# Print estimated parameters
print("Estimated beta:", beta)
print("Estimated gamma:", gamma)


# Generate a finer time grid
t_smooth = np.linspace(t[0], t[-1], 300)
y0_fit = [S0, I0, R0]

# Solve the model
solution = solve_ivp(lambda t, y: SIR_model(t, y, beta, gamma),
                     [t[0], t[-1]], y0_fit, t_eval=t_smooth)
I_smooth = solution.y[1]

# Calculate R^2 and MSE
solution_data_fit = solve_ivp(lambda t, y: SIR_model(t, y, beta, gamma),
                              [t[0], t[-1]], y0_fit, t_eval=t)
I_fit = solution_data_fit.y[1]
ss_res = np.sum((y - I_fit) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r_squared = 1 - (ss_res / ss_tot)
mse = np.mean((y - I_fit) ** 2)

print(f"R^2: {r_squared:.2f}")
print(f"MSE: {mse:.2f}")

# Prepare date labels for actual data points
start_date = date(2026, 1, 1)
date_labels = [(start_date + timedelta(days=int(i)-1)).strftime('%b-%d') for i in t]

# Plot results
plt.figure(figsize=(10, 5))
plt.plot(date_labels, y, 'o', label='Observed data')
plt.plot(np.linspace(0, len(t)-1, len(t_smooth)), I_smooth, label='Model fit')
plt.xticks(range(len(date_labels)), date_labels, rotation=30)
plt.xlabel('Time (days)')
plt.ylabel('Number of infected people')
plt.title('SIR Model Fit to Infection Data')
plt.legend()
plt.tight_layout()
plt.show()


# Plot residuals
residuals = y - I_fit
plt.figure(figsize=(10, 5))

plt.vlines(date_labels, 0, residuals, colors='lightgray')
plt.plot(date_labels, residuals, 'o', color='red', label='Residuals')
plt.axhline(0, color='black', linestyle='--', label='Zero line')
plt.xticks(range(len(date_labels)), date_labels, rotation=30)
plt.xlabel('Time (days)')
plt.ylabel('Residuals')
plt.title('Residuals of SIR Model Fit')
plt.legend()
plt.tight_layout()
plt.show()

