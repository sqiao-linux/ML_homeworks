#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import SplineTransformer


# In[4]:


# Load the dataset
wellbeing = pd.read_csv("city_wellbeing.csv")


# In[5]:


# Define input and output features
X = wellbeing[["NAI"]].values
y = wellbeing[["WBI_Physical"]].values


# ### Linear spline regression model with a knot at the median

# In[13]:


# Transofrm input feature into matrix needed for the linear spline model
spline = SplineTransformer(degree=1, n_knots=3, knots="quantile")
splinefit = spline.fit(X)
X_1 = spline.fit_transform(X)

# View first 5 rows of input feature matrix
X_1[0:5,]


# In[7]:


# Initialize a linear model
LSRModel = LinearRegression()

# Fit the linear spline model
LSRModel.fit(X_1, y)


# In[8]:


# Linear spline model weights
print(LSRModel.intercept_)
print(LSRModel.coef_)


# In[9]:


# Predictions from the linear spline model
yPred = LSRModel.predict(X_1)
yPred[0:5]


# In[10]:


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
plt.plot(x_vals, y_vals, color="#ff7f0e", linewidth=3)
p.set_xlabel("Natural amenities index", fontsize=14)
p.set_ylabel("Physical well-being index", fontsize=14)
plt.show()


# In[11]:


# Prediction for Washington D.C. area, NAI = -0.76
LSRModel.predict(splinefit.transform([[-0.76]]))


# In[ ]:





# In[ ]:




