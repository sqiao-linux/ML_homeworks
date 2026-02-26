#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_validate

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# In[2]:


wine = pd.read_csv("wine_sample.csv")
wine.head()


# In[3]:


X = wine[["density", "alcohol"]]
y = wine[["type"]]

# Scale the input features
scaler = StandardScaler()
X = scaler.fit_transform(X)


# In[4]:


# Initialize k-nearest neighbors
knnModel = KNeighborsClassifier(n_neighbors=7)

# Fit k-nearest neighbors with 5-fold cross-validation
cv_results = cross_validate(knnModel, X, np.ravel(y), cv=10)


# In[5]:


# View testing accuracy for each fold
print("Test score:", cv_results["test_score"])


# In[6]:


# Plot accuracy for each fold
scores = cv_results["test_score"]

p = sns.swarmplot(x=scores)
p.set_xlabel("Cross-validation accuracy", fontsize=14)
p.set_ylabel("Count", fontsize=14)

