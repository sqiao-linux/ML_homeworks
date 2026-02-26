#!/usr/bin/env python
# coding: utf-8

# In[1]:


import warnings
warnings.simplefilter("ignore") 


# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
from sklearn.linear_model import LinearRegression


# In[3]:


# Load the dataset
rent_all = pd.read_csv("rent18.csv")

# Keep subset of features, drop missing values
rent = rent_all[["price", "beds", "baths", "sqft", "room_in_apt"]].dropna()
rent.head()


# Use simple linear regression to predict rental price from square footage.

# In[4]:


# Define input and output features for predicting price based on square footage
X = rent[["beds"]]
y = rent[["price"]]
print(y)


# In[5]:


# Initialize and fit simple linear regression model
simpLinModel = LinearRegression()
simpLinModel.fit(X, y)


# In[6]:


# Estimated intercept weight
simpLinModel.intercept_


# In[7]:


# Estimated weight for sqft feature
simpLinModel.coef_


# In[8]:


# Plot the data and fitted model

# Find predicted values
yPredicted = simpLinModel.predict(X)

# Plot
plt.scatter(X, y, color="#1f77b4")
plt.plot(X, yPredicted, color="#ff7f0e", linewidth=2)
plt.xlabel("Bedrooms", fontsize=14)
plt.ylabel("Price ($)", fontsize=14)
plt.show()


# In[9]:


# Predict the price of a 2,500 square foot rental
simpLinModel.predict([[5]])


# Use multiple linear regression to predict price from square footage and number of bedrooms

# In[10]:


# Define input and output features
X = rent[["sqft", "baths"]]
y = rent[["price"]]


# In[11]:


# Initialize and fit multiple regression model
multRegModel = LinearRegression()
multRegModel.fit(X, y)


# In[12]:


# Estimated intercept weight
multRegModel.intercept_


# In[13]:


# Estimated weights for sqft and beds features
multRegModel.coef_


# In[14]:


# Predict the price of a 2,500 square foot rental with 2 bedrooms
multRegModel.predict([[2500, 2]])


# In[15]:


# Plot data and fitted model

# Create grid for prediction surface
Xvals = np.linspace(min(rent["sqft"]), max(rent["sqft"]), 20)
Yvals = np.linspace(min(rent["baths"]), max(rent["baths"]), 20)
Xg, Yg = np.meshgrid(Xvals, Yvals)
Zvals = np.array(
    multRegModel.intercept_[0]
    + (Xg * multRegModel.coef_[0, 0] + Yg * multRegModel.coef_[0, 1])
)

# Plot data and surface
fig = plt.figure(figsize=(10, 10))
ax = plt.axes(projection="3d")
ax.grid()
ax.scatter(rent[["sqft"]], rent[["baths"]], rent[["price"]], color="#1f77b4")
ax.set_xlabel("Square footage", fontsize=14)
ax.set_ylabel("Bathrooms", fontsize=14)
ax.set_zlabel("Price ($)", fontsize=14)
ax.plot_surface(Xg, Yg, Zvals, alpha=0.25, color="grey")
plt.show()


# Add code below to predict price from square footage, bedrooms, and bathrooms using a multiple regression model

# In[16]:


X = rent[["sqft", "beds", "baths"]]
y = rent[["price"]]


# In[17]:


multRegModel = LinearRegression()
multRegModel.fit(X, y)


# In[18]:


multRegModel.intercept_


# In[19]:


multRegModel.coef_


# In[20]:


multRegModel.predict([[2500, 2, 2]])


# In[ ]:





# In[ ]:




