#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib


# In[2]:


#Data Collection
economy = pd.read_csv("india_macro_worldbank.csv")


# In[3]:


#Data Observation
economy


# In[4]:


economy.shape


# In[5]:


#Find Information of the data
economy.info()


# In[6]:


economy.describe()


# In[7]:


economy.isnull().sum()


# In[8]:


economy.duplicated().sum()


# In[9]:


#EDA Exploratory data Anlysis

economy.groupby("year")["gdp_usd"].sum().plot()


# In[10]:


economy.groupby("year")["gdp_growth"].sum().plot()


# In[11]:


economy["exports_pct_gdp"].sum()


# In[12]:


sum(economy["imports_pct_gdp"])


# In[13]:


#Feture engineering


# In[14]:


economy["GNP"] = economy["gdp_usd"]+economy["imports_pct_gdp"]-economy["exports_pct_gdp"]


# In[15]:


economy


# In[16]:


economy.drop(columns=["cpi","unemployment","capital_formation","gov_consumption","current_account"],inplace = True)


# In[17]:


economy


# In[18]:


economy.groupby("year")["GNP"].sum().plot()


# In[19]:


# train and test 80% is for training and 20 is for testing


# In[20]:


x = economy[["year"]]


# In[21]:


x


# In[22]:


y = economy[["gdp_usd"]]


# In[23]:


y


# In[24]:


#Data Split in training and testing 

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,shuffle=False)


# In[25]:


x_train


# In[26]:


x_test


# In[27]:


y_train


# In[28]:


y_test


# In[29]:


#import model and start training


# In[30]:


model = LinearRegression()


# In[31]:


model.fit(x_train,y_train)


# In[32]:


model.predict(x_test)


# In[33]:


year = 2027


# In[37]:


y_predict = model.predict(x)


# In[38]:


economy


# In[39]:


mae = mean_absolute_error(y,y_predict)


# In[40]:


mae


# In[41]:


joblib.dump(model,'economyr.pkl')


# In[ ]:




