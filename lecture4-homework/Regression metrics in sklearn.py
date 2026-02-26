#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import ElasticNet
from sklearn.neighbors import KNeighborsRegressor


# In[2]:


# Load the diabetes dataset
diabetes = pd.read_csv("diabetesNHANES.csv")
diabetes.head()


# In[3]:


# take a random sample of 50 instances
df = diabetes.sample(n=50, random_state=1234)
df.head()


# In[4]:


# Plot Insulin vs Glucose, Cholesterol, Systolic BP, and Diastolic BP
fig, axis = plt.subplots(2, 2)
fig.tight_layout(pad=2.5)
axis[0, 0].scatter(df[["glucose"]], df[["insulin"]])
axis[0, 0].set_title("Insulin vs Glucose")

axis[0, 1].scatter(df[["cholesterol"]], df[["insulin"]])
axis[0, 1].set_title("Insulin vs Cholesterol")

axis[1, 0].scatter(df[["systolic"]], df[["insulin"]])
axis[1, 0].set_title("Insulin vs Systolic")

axis[1, 1].scatter(df[["diastolic"]], df[["insulin"]])
axis[1, 1].set_title("insulin vs Diastolic")

plt.show()


# In[5]:


# Define input and output features
X = df[["glucose", "cholesterol", "systolic", "diastolic"]].values.reshape(-1, 4)
y = df[["insulin"]].values.reshape(-1, 1)


# In[6]:


# Initialize and fit a multiple linear regression model
mlrModel = LinearRegression()
mlrModel.fit(X, y)


# In[7]:


# Predicted values for the multiple regression model
mlrPred = mlrModel.predict(X)

# Calculate regression metrics for the multiple regression model
print("MAE:", metrics.mean_absolute_error(y, mlrPred))
print("MSE:", metrics.mean_squared_error(y, mlrPred))
print("RMSE:", metrics.root_mean_squared_error(y, mlrPred))
print("R-squared:", metrics.r2_score(y, mlrPred))


# In[8]:


# Scale the input features
scaler = StandardScaler()
Xscaled = scaler.fit_transform(X)

# Initialize and fit a k-nearest neighbors regression model with k=7 neighbors
knnModel = KNeighborsRegressor(n_neighbors=7)
knnModel.fit(Xscaled, y)


# In[9]:


# Predicted values for the k-nearest neighbors regression model
knnPred = knnModel.predict(Xscaled)

# Calculate regression metrics for the k-nearest neighbors regression model
print("MAE:", metrics.mean_absolute_error(y, knnPred))
print("MSE:", metrics.mean_squared_error(y, knnPred))
print("RMSE:", metrics.root_mean_squared_error(y, knnPred))
print("R-squared:", metrics.r2_score(y, knnPred))

