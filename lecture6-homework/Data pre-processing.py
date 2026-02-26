#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Loads the pandas and missingno libraries
import pandas as pd
import missingno as msno


# In[2]:


# Loads the rent.csv dataset and uses the following feature:
# beds, baths, sqft, nhood, city, county, address, and price
rent = pd.read_csv("rent.csv")
rent = rent[["beds", "baths", "sqft", "nhood", "city", "county", "address", "price"]]


# In[3]:


# Displays the number of non-missing values for each feature
rent.info()


# In[4]:


# Counts the number of missing values for each feature
rent.isnull().sum()


# In[5]:


# Displays the proportion of missing values for each feature by county
rent.isnull().groupby(rent["county"]).sum().div(rent.groupby(rent["county"]).size(), 0)


# In[6]:


# Removes the address feature
rent.drop(axis=0, labels=[0, 1, 2])


# In[7]:


# Drops all instances with missing values
rent.dropna(axis = 1)


# In[8]:


# Displays a bar chart for the number of missing values for each feature
msno.bar(rent)


# In[9]:


# Displays the distribution of missing values for different features
msno.matrix(rent)


# In[10]:


# Displays the nullity correlation matrix for a pair of features
msno.heatmap(rent)


# In[ ]:




