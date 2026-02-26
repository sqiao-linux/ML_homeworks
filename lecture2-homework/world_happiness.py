#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Import packages and functions
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load the world happiness dataset
happiness = pd.read_csv("world_happiness_2017.csv")

# Define input and output features
X = happiness[["health_life_expectancy"]]
y = happiness[["happiness_score"]]

# Initialize a simple linear regression model
happinessModel = LinearRegression()

# Fit a simple linear regression model
happinessModel.fit(X, y)

# Estimated intercept weight
print(happinessModel.intercept_)

# Estimated weight for health_life_expectancy feature
print(happinessModel.coef_)

