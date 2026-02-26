import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.inspection import PartialDependenceDisplay
from sklearn import metrics

# Load diamonds sample into dataframe
diamonds = pd.read_csv("diamonds.csv").sample(n=50, random_state=42)

# Get user-input features
feature1 = input()
feature2 = input()

# Define input and output features
X = diamonds[[feature1, feature2]]
y = diamonds["price"]

# Initialize and fit a multiple linear regression model
mlr = LinearRegression()
mlr.fit(X, y)

# Use the model to predict the classification of instances in X
mlrPredY = mlr.predict(X)

# Compute prediction errors
mlrPredError = y - mlrPredY

# Plot prediction errors vs predicted values. Label the x-axis as 'Predicted' and the y-axis as 'Prediction error'
fig = plt.figure()
plt.scatter(mlrPredY, mlrPredError)
plt.xlabel("Predicted")
plt.ylabel("Prediction error")
plt.axhline(0, linestyle="dashed", color="black")
plt.savefig("predictionError.png")
plt.close()

# Add dashed line at y=0
# Your code here

plt.savefig("predictionError.png")

# Generate a partial dependence display for both input features
# Your code here
pdp = PartialDependenceDisplay.from_estimator(
    mlr, X, features=[feature1, feature2]
)
pdp.figure_.savefig("partialDependence.png")
plt.close(pdp.figure_)


# Calculate mean absolute error for the model
mae = metrics.mean_absolute_error(y, mlrPredY)
print("MAE:", round(mae, 3))