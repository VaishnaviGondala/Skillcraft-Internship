# task02.py
# K-means clustering on Mall Customers Dataset

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import os
os.makedirs("output", exist_ok=True)
# Step 1: Load the dataset
data = pd.read_csv("Mall_Customers.csv")

print("First 5 rows of dataset:")
print(data.head())

# Step 2: Select useful features (Annual Income & Spending Score)
X = data[["Annual Income (k$)", "Spending Score (1-100)"]]

# Step 3: Find the optimal number of clusters (Elbow Method)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method - Optimal k")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Step 4: Apply K-means with chosen number of clusters (usually k=5)
kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Step 5: Visualize clusters
plt.figure(figsize=(8,6))

plt.scatter(X.values[y_kmeans == 0, 0], X.values[y_kmeans == 0, 1], s=100, label="Cluster 1")
plt.scatter(X.values[y_kmeans == 1, 0], X.values[y_kmeans == 1, 1], s=100, label="Cluster 2")
plt.scatter(X.values[y_kmeans == 2, 0], X.values[y_kmeans == 2, 1], s=100, label="Cluster 3")
plt.scatter(X.values[y_kmeans == 3, 0], X.values[y_kmeans == 3, 1], s=100, label="Cluster 4")
plt.scatter(X.values[y_kmeans == 4, 0], X.values[y_kmeans == 4, 1], s=100, label="Cluster 5")

# Plot cluster centers
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], 
            s=300, c="yellow", marker="X", label="Centroids")

plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()
