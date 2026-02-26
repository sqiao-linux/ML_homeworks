#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# In[2]:


# Load the dataset
wellbeing = pd.read_csv("city_wellbeing.csv")
wellbeing.head()


# In[3]:


# Define input and output features
X = wellbeing[["NAI"]].values
y = wellbeing[["WBI_Physical"]].values


# In[4]:


# Initialize and fit simple linear regression model
LRModel = LinearRegression()
LRModel.fit(X, y)


# In[5]:


# Estimated model weights
print(LRModel.intercept_)
print(LRModel.coef_)


# In[6]:


# Prdict Physical Well-Being Index for Washington D.C. area with NAI = -0.76
LRModel.predict([[-0.76]])


# In[7]:


# Print row of data for Washington D.C. area
wellbeing.loc[[42]]


# In[ ]:




