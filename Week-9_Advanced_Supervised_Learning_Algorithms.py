#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Theory: Study advanced classification algorithms (Random Forest, Gradient Boosting, SVM) and ensemble learning.
# Hands-On: Implement a Random Forest or XGBoost classifier.
# Client Project: Implement an advanced classifier for client data (e.g., customer churn prediction).


# **Implement more advanced machine learning algorithms and techniques.**
# 
# **Perform clustering and unsupervised learning tasks**

# **What is Supervised Learning?**
# 
# - Supervised learning is a type of machine learning where a model is trained using labeled data.
# - input-output pairs and the goal is to learn a mapping from inputs to outputs to make predictions on new, unseen data.

# **1.Theory: Study advanced classification algorithms (Random Forest, Gradient Boosting, SVM) and ensemble learning.**

# **What is Random Forest?**
# 
# - An ensemble learning method that combines multiple decision trees to make a more robust and accurate classification.
# - Each decision tree is trained on a random subset of data and features (bagging).
# 
# **Advantages**
# - Reduces overfitting compared to a single decision tree.
# - Works well on large datasets and high-dimensional data.
# - Handles missing values.
# - Fast prediction after training.
# 
# **Disadvantages**
# - Can be slower to train than simple models.
# - Model complexity makes it harder to interpret.

# **What is Gradient Boosting?**
# 
# - A powerful ensemble technique where models (usually decision trees) are built sequentially.
# - Each new model tries to correct the mistakes of the previous one by minimizing a loss function.
# 
# **Implementations**
# 
# - XGBoost – Highly efficient and scalable.
# - LightGBM – Faster, optimized for large datasets.
# - CatBoost – Handles categorical variables automatically.
# 
# **Advantages**
# 
# - High accuracy on structured data.
# - Handles missing values.
# - Feature importance can be calculated.
# - Regularization options prevent overfitting.
# 
# **Disadvantages**
# 
# - Computationally expensive and slower to train.
# - Sensitive to noisy data and outliers if not tuned well.

# **What is SVM?**
# 
# - A classification algorithm that finds the optimal hyperplane separating data into classes with the maximum margin.
# 
# **Advantages**
# 
# - Works well on small-to-medium datasets.
# - Effective in high-dimensional space.
# - Robust to overfitting in clear-margin situations.
#     
# **Disadvantages**
# 
# - Poor performance with large datasets (slow training).
# - Choosing the right kernel and tuning hyperparameters (C, gamma) is critical.
# - No direct probability estimation unless calibrated.

# **What is Ensemble Learning?**
# - Ensemble Learning is a machine learning paradigm where multiple models (often called weak learners) are trained and combined to solve the same problem, with the goal of achieving better predictive performance compared to using a single model.

# **Types of Ensemble Learning**
# - 1.Bagging (Bootstrap Aggregating)
#     - Build multiple models (usually of the same type) using different random subsets of the training data (with replacement).
#     - Models are trained independently.
#     - Final prediction: Average (for regression) or majority vote (for classification).
#     - Example:
#     - Random Forest (collection of decision trees built using bagging)

# - 2.Boosting
#     - Train models sequentially.
#     - Each new model tries to correct errors made by the previous ones.
#     - Emphasizes difficult samples by giving them higher weight.
# - Algorithms:
#     - AdaBoost
#     - Gradient Boosting Machines (GBM)
#     - XGBoost
#     - LightGBM
#     - CatBoost

# - 3.Stacking (Stacked Generalization)
#     - Combines predictions from multiple different models (e.g., decision tree, SVM, k-NN).
#     - A meta model (usually a simple model like linear regression) is trained to learn how to best combine the base models' predictions.

# **Advantages of Ensemble Learning**
# 
# - Reduces model variance and bias
# - Better generalization on unseen data
# - Combines complementary strengths of different models

# **Disadvantages**

# - Requires more computational power
# - Harder to interpret compared to a single model
# - Longer training time

# **2. Hands-On: Implement a Random Forest or XGBoost classifier.**

# **Random Forest Classifier**
# 
# - An ensemble of decision trees.
# - Each tree is trained on a random subset of the data and features (bagging).
# - Final prediction is by majority voting (for classification).

# In[11]:


# Import libraries
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Evaluate performance
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# **XGBoost Classifier**
# 
# - Gradient Boosting framework.
# - Trains trees sequentially; each new tree tries to fix errors of previous ones.
# - Highly efficient and optimized for performance.

# In[16]:


# Import libraries
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train XGBoost model
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
xgb_model.fit(X_train, y_train)

# Make predictions
y_pred = xgb_model.predict(X_test)

# Evaluate performance
print("XGBoost Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# **3. Client Project: Implement an advanced classifier for client data (e.g., customer
# churn prediction).**

# **Import Libraries**

# In[17]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix


# **Load the Data**

# In[27]:


data=pd.read_csv(r"C:\Users\prati\OneDrive\Datafiles\customer_data.csv")
data


# In[28]:


print(data.head())


# **Data Preprocessing**

# In[29]:


# check null value
data.isnull().sum()


# In[37]:


# Fill numeric columns with median.
numeric_cols = data.select_dtypes(include=['number']).columns
data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())


# In[38]:


# Fill categorical columns with mode (most frequent value).
categorical_cols = data.select_dtypes(include=['object']).columns
for col in categorical_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)


# In[34]:


# convert categorical variables to numeric using one-hot-encoding
data=pd.get_dummies(data,drop_first=True)
data


# In[42]:


# Separate features and target
X=data.drop('Churn',axis=1)
y=data['Churn']
X,y


# **Train-Test Split**

# In[43]:


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
X_train,X_test,y_train,y_test


# **Train Random Forest Classifier**

# In[44]:


model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train,y_train)


# **Make Predictions**

# In[46]:


y_pred=model.predict(X_test)
y_pred


# **Evaluate the Model**

# In[47]:


print('Accuracy: ', accuracy_score(y_test,y_pred))
print('\nClassification Report:\n',classification_report(y_test, y_pred))


# In[48]:


# Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# **Feature Importance Visualization**

# In[50]:


importances=model.feature_importances_
feature_names=X.columns
plt.figure(figsize=(10,6))
sns.barplot(x=importances,y=feature_names)
plt.title('Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.show()

