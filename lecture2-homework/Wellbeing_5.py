#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import SplineTransformer


# In[2]:


# Load the dataset
wellbeing = pd.read_csv("city_wellbeing.csv")


# In[3]:


# Define input and output features
X = wellbeing[["NAI"]].values
y = wellbeing[["WBI_Physical"]].values


# ##### Linear spline regression model with 5 knots

# In[4]:


# Transofrm input feature into matrix needed for the spline regression model
spline = SplineTransformer(degree=1, n_knots=5, knots="quantile")
splinefit = spline.fit(X)
X_2 = spline.fit_transform(X)

# View first 5 rows
X_2[0:5,]


# In[5]:


# Initialize and fit a linear model
LSRModel = LinearRegression()
LSRModel.fit(X_2, y)


# In[6]:


# Plot the data, linear model, and spline model
x_vals = np.linspace(min(wellbeing["NAI"]), max(wellbeing["NAI"]), 100)
x_valsT = splinefit.transform(x_vals.reshape(-1, 1))
y_vals = LSRModel.predict(x_valsT)

p = sns.regplot(
    data=wellbeing,
    x="NAI",
    y="WBI_Physical",
    ci=False,
    line_kws={"ls": "--", "color": "black"},
)
plt.plot(x_vals, y_vals, color="#3ca02c", linewidth=3)
p.set_xlabel("Natural amenities index", fontsize=14)
p.set_ylabel("Physical well-being index", fontsize=14)
plt.show()


# In[ ]:




