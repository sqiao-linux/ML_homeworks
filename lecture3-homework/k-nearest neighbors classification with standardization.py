#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# In[2]:


## Load the penguins dataset and drop instances with missing values
penguins = pd.read_csv("penguins.csv").dropna()

# Display first five rows
penguins.head()


# In[3]:


# Define input and output features
X = penguins[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
y = penguins[["species"]]


# In[4]:


# Initialize a model with k=5 neighbors
knn = KNeighborsClassifier(n_neighbors=5)

# Fit the model
knn.fit(X, np.ravel(y))

# Calculate the predictions for each instance in X
knn.predict(X)

# Calculate the proportion of instances correctly classified
knn.score(X, np.ravel(y))


# In[5]:


# Standardize features in X and re-fit the model

# Scale the input features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert scaled inputs back to a dataframe
X_scaled = pd.DataFrame(X_scaled, index=X.index, columns=X.columns)

# Re-fit the model using X_scaled
knn.fit(X_scaled, np.ravel(y))

# Calculate the predictions for each instance in X
print(knn.predict(X_scaled))

# Calculate the proportion of instances correctly classified
print(knn.score(X_scaled, np.ravel(y)))

