import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Step 1: Load the data
try:
    df = pd.read_csv('Mall_Customers.csv')
except FileNotFoundError:
    print("Error: 'Mall_Customers.csv' not found in the current directory.")
    exit(1)

print("First 5 rows of the dataset:")
print(df.head())

# Step 2: Select features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Step 3: Use Elbow Method to find the optimal number of clusters
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot the elbow curve
plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method to Determine Optimal Number of Clusters')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
plt.grid(True)
plt.show()

# Step 4: Fit the KMeans model with chosen number of clusters (e.g., 5)
optimal_k = 5  # You can select this based on the elbow plot
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Step 5: Analyze clusters
print("\nCluster Centers (Annual Income, Spending Score):")
print(kmeans.cluster_centers_)

print("\nCluster Profile (mean values):")
cluster_profiles = df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()
print(cluster_profiles)

print("\nNumber of customers in each cluster:")
print(df['Cluster'].value_counts())

# Step 6: Visualize the clusters
plt.figure(figsize=(8,6))
plt.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'],
            c=df['Cluster'], cmap='rainbow', edgecolor='k', s=60)
plt.title('Customer Segments')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.grid(True)
plt.show()

# Step 7: Identify target customers
# Let's assume target customers are those in clusters with both high income and spending score.
# You can define a simple heuristic: clusters whose centers have above-average income and spending score.

avg_income = df['Annual Income (k$)'].mean()
avg_spending = df['Spending Score (1-100)'].mean()

print(f"\nOverall Avg Annual Income: {avg_income:.2f}k$")
print(f"Overall Avg Spending Score: {avg_spending:.2f}")

# Find clusters meeting criteria:
target_clusters = []
for idx, row in cluster_profiles.iterrows():
    if row['Annual Income (k$)'] >= avg_income and row['Spending Score (1-100)'] >= avg_spending:
        target_clusters.append(idx)

print(f"\nIdentified Target Cluster(s): {target_clusters}")

# Step 8: Extract target customers
target_customers = df[df['Cluster'].isin(target_clusters)].copy()
print(f"\nNumber of target customers: {len(target_customers)}")
print(target_customers.head(10))

# Step 9: Save segmented data including cluster labels for marketing use
df.to_csv('Mall_Customers_Segmented.csv', index=False)
print("\nSegmented customer data saved as 'Mall_Customers_Segmented.csv'.")

target_customers.to_csv('Target_Customers.csv', index=False)
print("Target customers data saved as 'Target_Customers.csv'.")

# Script end
print("\nProcess completed successfully!")
