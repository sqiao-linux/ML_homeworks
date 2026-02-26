#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelBinarizer


# In[2]:


airlines = pd.read_csv("airline_satisfaction.csv").dropna()


# In[3]:


labelBinary = LabelBinarizer()

# Gender == 1 if Male
airlines["Gender"] = labelBinary.fit_transform(airlines["Gender"])
# Customer == 1 if Loyal
airlines["Customer"] = labelBinary.fit_transform(airlines["Customer"])
# TravelType == 1 if Personal
airlines["TravelType"] = labelBinary.fit_transform(airlines["TravelType"])
# Class == 1 if Business
airlines["Class"] = labelBinary.fit_transform(airlines["Class"])


# In[4]:


# Select input and output features
X = airlines.drop(columns=["id", "Satisfaction"])
y = airlines[["Satisfaction"]]


# In[5]:


# Initialize and fit random forest classifier
rfModel = RandomForestClassifier()
rfModel.fit(X, np.ravel(y))


# In[6]:


# Calculate prediction accuracy
print(rfModel.score(X, y))


# In[7]:


# Variable importance table
pd.DataFrame(
    data={
        "feature": rfModel.feature_names_in_,
        "importance": rfModel.feature_importances_,
    }
).sort_values("importance", ascending=False)

