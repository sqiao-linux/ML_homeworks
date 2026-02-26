#!/usr/bin/env python
# coding: utf-8

# In[7]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[8]:


# Using a random sample of rides speeds up visualization
rides = pd.read_csv("cab_rides.csv")
rides = rides.sample(1000, random_state=123)


# In[9]:


rides.head()


# In[10]:


# sns.countplot() creates a bar plot
p = sns.countplot(data=rides, x="destination")

# matplotlib functions are used to customize labels
p.set_xlabel("destination", fontsize=14)
p.set_ylabel("Count", fontsize=14)

plt.show()
# In[5]:


# sns.histplot() creates a histogram
p = sns.histplot(data=rides, x="distance", bins=20)
p.set_xlabel("Distance (miles)", fontsize=14)
p.set_ylabel("Count", fontsize=14)

plt.show()
# In[6]:


# sns.scatterplot() creates a scatter plot
p = sns.scatterplot(
    data=rides, x="price", y="surge_multiplier", hue="cab_type", style="cab_type"
)
p.set_xlabel("Price", fontsize=14)
p.set_ylabel("Surge Multiplier", fontsize=14)
p.legend(title="Cab type")
plt.show()
