#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


rides = pd.read_csv("cab_rides.csv")


# In[3]:


rides.head()


# In[4]:


# df.iloc[] locations individual values in a
# datafarme using row (instance) and column (feature) numbers
rides.iloc[0:10, 8:10]


# In[5]:


# Use double brackets to create a dataframe with a subset of features
rides[["destination", "source"]]

print(rides)
# In[ ]:




