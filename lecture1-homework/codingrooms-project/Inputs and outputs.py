#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression


# In[2]:


# Load the dataset and drop instances with missing values
rides = pd.read_csv("cab_rides.csv").dropna()
rides.head()


# In[3]:


# X = dataframe of input features
X = rides[["surge_multiplier"]]
X.head()


# In[4]:


# y = dataframe of the output feature
y = rides[["price"]]
y.head()


# In[5]:


# Array of the output feature
np.ravel(y)

