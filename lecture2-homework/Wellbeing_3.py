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


# In[3]:


# Define input and output features
X = wellbeing[["NAI"]].values
y = wellbeing[["WBI_Physical"]].values


# In[4]:


# Initialize and fit simple linear regression model
LRModel = LinearRegression()
LRModel.fit(X, y)


# In[5]:


# Plot the data and fitted model
p = sns.regplot(data=wellbeing, x="NAI", y="WBI_Physical", ci=None)
p.set_xlabel("Natural Amenities Index", fontsize=14)
p.set_ylabel("Physical Well-Being Index", fontsize=14)
plt.show()


# In[6]:


# Predicted values
yPredicted = LRModel.predict(X)
# Residuals or prediction errors
resid = y - yPredicted


# In[7]:


# Histogram of residuals
h = sns.histplot(x=np.ravel(resid))
h.set_xlabel("Residual", fontsize=14)
plt.show()


# In[8]:


# largest positive and negative residuals
print(min(resid), max(resid))


# In[9]:


# Plot the residuals vs predicted values
p = sns.scatterplot(x=np.ravel(yPredicted), y=np.ravel(resid))
p.set_xlabel("Prediction", fontsize=14)
p.set_ylabel("Residual", fontsize=14)
plt.show()


# In[ ]:




