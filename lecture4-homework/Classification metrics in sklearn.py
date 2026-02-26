#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier


# In[2]:


# Load the diabetes dataset
diabetes_full = pd.read_csv("diabetesNHANES.csv")

# Select a random sample of 100 instances
seed = 9876
diabetes = diabetes_full.sample(n=100, random_state=seed)
diabetes.head()


# In[3]:


# Define input and output features
X = diabetes[["glucose", "cholesterol"]]
y = diabetes[["outcome"]]

# Scale the input features
scaler = StandardScaler()
X = scaler.fit_transform(X)


# In[4]:


# Intialize and fit a k-nearest neighbors model with k=5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X, np.ravel(y))

# Calculate the predictions for each instance in X
knnypred = knn.predict(X)


# In[5]:


# Initialize and fit a logistic regression model
lrm = LogisticRegression()
lrm.fit(X, np.ravel(y))

# Calculate the predictions for each instance in X
lrmypred = lrm.predict(X)


# In[6]:


# calculate the confusion matrix for each model
print("KNN model \n", metrics.confusion_matrix(np.ravel(y), knnypred))
print("LR model \n", metrics.confusion_matrix(np.ravel(y), lrmypred))


# In[7]:


# calculate the accuracy for each model
print("KNN model accuracy:", metrics.accuracy_score(np.ravel(y), knnypred))
print("LR model accuracy:", metrics.accuracy_score(np.ravel(y), lrmypred))


# In[8]:


# calculate the precision for each model
print("KNN model precision:", metrics.precision_score(np.ravel(y), knnypred))
print("LR model precision:", metrics.precision_score(np.ravel(y), lrmypred))


# In[9]:


# calculate the recall for each model
print("KNN model recall:", metrics.recall_score(np.ravel(y), knnypred))
print("LR model recall:", metrics.recall_score(np.ravel(y), lrmypred))


# In[10]:


# calculate the accuracy for each model
print("KNN model kappa:", metrics.cohen_kappa_score(np.ravel(y), knnypred))
print("LR model kappa:", metrics.cohen_kappa_score(np.ravel(y), lrmypred))

