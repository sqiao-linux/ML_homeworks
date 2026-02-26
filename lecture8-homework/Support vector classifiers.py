#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# In[2]:


fires = pd.read_csv("forest_fires.csv")


# In[3]:


# Scatter plot of temperature vs. humidity
p = sns.scatterplot(data=fires, x="Temp", y="Humidity", hue="Fire", style="Fire")
p.set_xlabel("Temperature (C)", fontsize=14)
p.set_ylabel("Humidity", fontsize=14)


# In[4]:


# Input features: temperature and humidity
X = fires[["FFMC", "DC"]]

# Output feature: Fire
# Fire is stored as 0 and 1, which will automatically be converted by LinearSVC()
y = fires[["Fire"]]

# Create training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=123
)

# Scale the input features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize a support vector classifier with C=0.1
SVC = LinearSVC(C=1.0, max_iter=10000)
SVC.fit(X_train, np.ravel(y_train))


# In[5]:


# Evaluate model on testing data
SVC.score(X_test, np.ravel(y_test))


# In[6]:


# Print the model weights
# w0
print("w0:", SVC.intercept_)
# w1 and w2
print("w1 and w2:", SVC.coef_)


# In[7]:


# "Confidence scores" are proportional to distance from the hyperplane
SVC.decision_function(X_train)

