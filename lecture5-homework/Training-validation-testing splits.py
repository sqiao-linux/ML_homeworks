#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split


# In[2]:


wine = pd.read_csv("wine_sample.csv")
wine.head()


# In[3]:


X = wine[["density", "alcohol"]]
y = wine[["type"]]

# Set aside 10% of instances for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=123
)

# Split training again into 80% training and 10% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.3 / (1 - 0.2), random_state=124
)


# In[4]:


print("Instances in training:", len(X_train))
print("Instances in validation:", len(X_val))
print("Instances in testing:", len(X_test))


# In[5]:


# Plot training set
p = sns.scatterplot(
    x=X_train["density"],
    y=X_train["alcohol"],
    hue=np.ravel(y_train),
    style=np.ravel(y_train),
)
p.set_xlabel("Density", fontsize=14)
p.set_ylabel("Alcohol", fontsize=14)
plt.legend(title="Type")
plt.title("Training set", fontsize=16)


# In[6]:


# Plot validation set
p = sns.scatterplot(
    x=X_val["density"], y=X_val["alcohol"], hue=np.ravel(y_val), style=np.ravel(y_val)
)
p.set_xlabel("Density", fontsize=14)
p.set_ylabel("Alcohol", fontsize=14)
plt.legend(title="Type")
plt.title("Validation set", fontsize=16)


# In[7]:


# Plot testing set
p = sns.scatterplot(
    x=X_test["density"],
    y=X_test["alcohol"],
    hue=np.ravel(y_test),
    style=np.ravel(y_test),
)
p.set_xlabel("Density", fontsize=14)
p.set_ylabel("Alcohol", fontsize=14)
plt.legend(title="Type")
plt.title("Testing set", fontsize=16)

