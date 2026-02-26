#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import all libraries
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import pandas as pd


# In[2]:


# Load the abalone.csv data
abalone = pd.read_csv("abalone.csv")


# In[3]:


abalone


# In[4]:


# Return only the length and whole_weight features
abalone_lw = abalone[["length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight", "rings"]]

# Define a standardization scaler to transform values
standard_scaler = StandardScaler()

# Apply scaler and view result
standard_scaler.fit_transform(abalone_lw)


# In[5]:


# Define a normalization scaler to transform values
minmax_scaler = MinMaxScaler(feature_range = (-1, 1))

# Apply scaler and view result
minmax_scaler.fit_transform(abalone_lw)


# In[6]:


# Display standardized result as a dataframe
abalone_standardized = pd.DataFrame(
    standard_scaler.fit_transform(abalone_lw), columns=["length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight", "rings"]
)
abalone_standardized


# In[7]:


# Display normalized result as a dataframe
abalone_normalized = pd.DataFrame(
    minmax_scaler.fit_transform(abalone_lw), columns=["length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight", "rings"]
)
print(abalone_normalized)


# In[8]:


print(standard_scaler.mean_)


# In[9]:


print(standard_scaler.var_)


# In[10]:


print(minmax_scaler.data_min_)


# In[11]:


print(minmax_scaler.data_max_)


# In[12]:


print(minmax_scaler.data_range_)

