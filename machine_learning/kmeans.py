import numpy as np  # Import NumPy for numerical and array operations


class KMeans:  # Define the K-Means clustering class
    def __init__(self, k=3, max_iters=100, tol=1e-4, random_state=None):  # Initialize hyperparameters
        self.k = k  # Number of clusters to form
        self.max_iters = max_iters  # Maximum number of iterations before stopping
        self.tol = tol  # Convergence threshold for centroid movement
        self.random_state = random_state  # Optional seed for reproducible centroid initialization
        self.centroids = None  # Placeholder for the final cluster centroid coordinates (shape: k x n_features)
        self.labels_ = None  # Placeholder for the cluster assignment of each training sample

    def fit(self, X):  # Learn the cluster centroids from the input data X
        X = np.asarray(X, dtype=float)  # Convert input data to a float NumPy array
        n_samples, _ = X.shape  # Extract the total number of data points
        rng = np.random.default_rng(self.random_state)  # Create a random number generator

        random_idxs = rng.choice(n_samples, size=self.k, replace=False)  # Randomly pick k distinct sample indices
        self.centroids = X[random_idxs].copy()  # Initialize centroids using the selected data points

        for _ in range(self.max_iters):  # Repeat the assign-and-update steps up to max_iters times
            distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)  # Compute Euclidean distance from each point to each centroid
            labels = np.argmin(distances, axis=1)  # Assign each point to the index of its closest centroid

            new_centroids = np.empty_like(self.centroids)  # Allocate an array to hold updated centroids
            for i in range(self.k):  # Loop through each cluster index
                cluster_points = X[labels == i]  # Select all data points currently assigned to cluster i
                if len(cluster_points) > 0:  # Check that the cluster is not empty
                    new_centroids[i] = cluster_points.mean(axis=0)  # Set the new centroid to the mean of its assigned points
                else:  # Handle the edge case where a cluster ends up with zero points
                    new_centroids[i] = X[rng.integers(n_samples)]  # Reinitialize the empty centroid to a random data point

            shift = np.linalg.norm(new_centroids - self.centroids)  # Measure how far the centroids moved in this iteration
            self.centroids = new_centroids  # Update the stored centroids to the newly computed ones
            if shift < self.tol:  # Check if centroid movement is below the convergence tolerance
                break  # Stop iterating early once converged

        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)  # Recompute distances with final centroids
        self.labels_ = np.argmin(distances, axis=1)  # Store the final cluster label for every training sample

    def predict(self, X):  # Assign new data points to the nearest learned cluster centroid
        X = np.asarray(X, dtype=float)  # Convert input data to a float NumPy array
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)  # Compute distance from each new point to each centroid
        return np.argmin(distances, axis=1)  # Return the index of the closest centroid for each point

    def fit_predict(self, X):  # Convenience method to fit the model and return cluster labels in one step
        self.fit(X)  # Run K-Means on X to learn centroids
        return self.labels_  # Return the cluster assignments for X


# --- Quick Example Usage ---
if __name__ == "__main__":  # Run this example only when executing the script directly
    X = np.array([  # Create a toy 2D dataset with two obvious groups of points
        [1.0, 2.0],
        [1.5, 1.8],
        [1.2, 2.2],
        [8.0, 8.0],
        [8.5, 9.0],
        [9.0, 8.2]
    ])

    kmeans = KMeans(k=2, max_iters=100, random_state=42)  # Initialize K-Means with 2 clusters and a fixed seed
    labels = kmeans.fit_predict(X)  # Fit the model and get cluster labels for X

    print("Centroids:\n", kmeans.centroids)  # Print the final centroid coordinates
    print("Cluster labels:", labels)  # Print the cluster ID assigned to each point
    print("Prediction for [0.0, 1.0]:", kmeans.predict([[0.0, 1.0]]))  # Predict cluster for a new unseen point