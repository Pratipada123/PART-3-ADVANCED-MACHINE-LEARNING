#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Theory: Study clustering algorithms (K-means, DBSCAN, hierarchical clustering) and dimensionality reduction techniques (PCA, t-SNE).
# Hands-On: Apply K-means clustering and use PCA for dimensionality reduction.
# Client Project: Create a customer segmentation model based on purchasing behavior.


# **Clustering**

# - A method of unsupervised learning that groups similar data points together based on their features.
# 
# - Ensure data points in the same cluster are more similar to each other than to those in different clusters.

# **Unsupervised Learning**

# - A type of machine learning where the model works with unlabeled data (no predefined outputs).
# 
# - To find hidden patterns, groupings, or structures within the data.
# 
# - Examples: Clustering, dimensionality reduction, anomaly detection, association rule learning.

# **1. Theory: Study clustering algorithms (K-means, DBSCAN, hierarchical clustering) and dimensionality reduction techniques (PCA, t-SNE).**

# **Clustering Algorithms**

# - A method of unsupervised learning that groups similar data points together based on their features.
# - Ensure data points in the same cluster are more similar to each other than to those in different clusters.

# **K-Means Algorithms**
# 
# - Partition the dataset into k clusters by minimizing the distance between points and their cluster centroids.
# - Each cluster is represented by its centroid (the mean of the points in the cluster).
# 
# **Advantages**
# 
# - Simple and fast.
# - Works well with large datasets.
# - Easy to interpret.
# 
# **Limitations**
# 
# - Need to predefine K.
# - Sensitive to outliers.
# - Assumes clusters are spherical and of similar size.
# - May converge to a local minimum depending on initialization.

# **DBSCAN Algorithms**
# 
# - DBSCAN groups together points that are close in density and marks points in low-density regions as outliers.
# - It relies on two key parameters:
#     - ε (epsilon) → Radius of neighborhood around a point.
#     - MinPts → Minimum number of points required to form a dense region (cluster).

# **Advantages**
# 
# - Can find arbitrarily shaped clusters.
# - Handles noise and outliers well.
# 
# **Limitations**
# 
# - Struggles with varying densities.
# - Choice of parameters is tricky.

# **Hierarchical Clustering**
#   
# - Hierarchical clustering is a way of grouping similar things step by step to form a tree-like structure (called a dendrogram).
# - Imagine you have 10 people.
# - At first, each person is their own group.
# - Then, the two most similar people are grouped together.
# - the next most similar groups are merged.
# - This process continues until everyone is in one big group.

# **Advantages**
# - No need to predefine number of clusters (can cut dendrogram at any level).
# - Good for hierarchical data.
# 
# **Limitations**
# - Computationally expensive (O(n²)).
# - Sensitive to noise and distance metrics.

# **Dimensionality Reduction Techniques (PCA, t-SNE)**

# - Many datasets have too many features (columns) — this makes visualization, computation, and learning harder (the curse of dimensionality).
# - Dimensionality reduction means reducing the number of features while keeping as much useful information as possible.
# - Two popular techniques are PCA and t-SNE.

# **What is PCA**
# 
# - PCA is a dimensionality reduction technique.
# - It helps to reduce many features into a smaller number of features while keeping most of the important information.

# **Example**
# - Imagine students have marks in Math, Science, English, History, Geography (5 subjects).
# - That’s 5 dimensions of data.
# - But maybe Math and Science are highly related, and History and Geography are related too.
# - PCA finds the main patterns (new axes called principal components) and reduces these 5 subjects into maybe 2 components
# - One component might represent overall academic performance.
# - Another might represent science vs. arts preference.
# - Now, instead of analyzing 5 subjects, you can analyze just 2 features without losing much meaning.

# **What is t-SNE**

# - t-SNE stands for t-distributed Stochastic Neighbor Embedding.
# - It’s a dimensionality reduction technique mainly used for visualizing high-dimensional data in 2D or 3D.                                                      

# **Example**
#   
# - Imagine you have a dataset of handwritten digits (0–9) with 784 features (28×28 pixels for each image).
# - That’s too many dimensions to imagine.
# - If you use t-SNE, it reduces this to just 2D.
# - On the 2D map
# 
#     - All 0s will cluster together.
#     - All 1s will cluster together.

# **2. Hands-On: Apply K-means clustering and use PCA for dimensionality reduction.**

# **Import Libraries**
# - We need libraries for data handling, scaling, PCA, clustering, and visualization.

# In[2]:


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# **Load the Iris Dataset**

# In[3]:


iris = load_iris()
X = iris.data  
y = iris.target  
X,y


# **Scale the Data**

# In[4]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# **Apply PCA (Reduce to 2D)**

# In[5]:


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
X_pca


# **Apply K-Means Clustering**

# In[6]:


kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_pca)
clusters


# **Evaluate Clustering**

# In[7]:


score = silhouette_score(X_pca, clusters)
print("Silhouette Score:", score)


# **Visualize Clusters**

# In[8]:


plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap='viridis', s=50)
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], 
            c='red', marker='X', s=200, label='Centroids')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering on Iris (with PCA)")
plt.legend()
plt.show()


# **3. Client Project: Create a customer segmentation model based on purchasing behavior.**

# - To group (cluster) customers based on their purchasing behavior (like spending score, annual income, etc.) so businesses can:
# 
# - Identify high-value customers
# 
# - Design targeted marketing campaigns
# 
# - Improve customer satisfaction and loyalty

# **Import Libraries**

# In[9]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# **Load Dataset**
# 
# - We’ll use the Mall Customers dataset (publicly available on Kaggle).

# In[11]:


data = pd.read_csv(r"C:\Users\prati\OneDrive\Datafiles\Mall_Customers.csv")
data.head()


# **Explore Data**
# - Check for missing values and general info.

# In[12]:


data.info()
data.isnull().sum()


# In[13]:


sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=data)
plt.title("Income vs Spending Score")
plt.show()


# **Select Features for Clustering**
# 
# - We’ll use only numerical features that affect purchasing patterns.

# In[15]:


X = data[['Annual Income (k$)', 'Spending Score (1-100)']]
X


# **Find Optimal Number of Clusters (Elbow Method)**
# 
# - We’ll use the Elbow Method to decide the best number of clusters k.

# In[16]:


inertia = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(X)
    inertia.append(model.inertia_)

plt.plot(range(1, 11), inertia, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.show()


# **Apply K-Means Clustering**

# In[18]:


kmeans = KMeans(n_clusters=5, random_state=42)
data['Cluster'] = kmeans.fit_predict(X)
kmeans,data['Cluster']


# **Visualize the Clusters**

# In[19]:


plt.figure(figsize=(8,6))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', 
                hue='Cluster', data=data, palette='rainbow')
plt.title("Customer Segments")
plt.show()


# **Analyze Each Segment**

# In[21]:


data.groupby('Cluster').mean(numeric_only=True)


# - Target Cluster 0 for loyalty programs (they are your best customers).
# 
# - Offer discounts to Cluster 3 to increase spending.
# 
# - Upsell to Cluster 2 — they’re already engaged.
