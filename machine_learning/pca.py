import numpy as np  # Import NumPy for matrix operations and linear algebra


class PCA:  # Define the PCA dimensionality reduction class
    def __init__(self, n_components):  # Initialize PCA with the target number of dimensions
        self.n_components = n_components  # Number of principal components to keep
        self.components = None  # Placeholder for the top principal component vectors (shape: n_components x n_features)
        self.mean = None  # Placeholder for the per-feature mean of the training data
        self.explained_variance_ratio = None  # Placeholder for the fraction of variance captured by each component

    def fit(self, X):  # Compute the principal components from the training data X
        X = np.asarray(X, dtype=float)  # Convert input to a float NumPy array for numerical operations

        self.mean = np.mean(X, axis=0)  # Compute the mean of each feature column
        X_centered = X - self.mean  # Subtract the mean so every feature is centered at zero

        cov = np.cov(X_centered.T)  # Compute the covariance matrix (transpose so each row represents a feature)

        eigenvalues, eigenvectors = np.linalg.eigh(cov)  # Compute eigenvalues and eigenvectors for the symmetric covariance matrix

        idxs = np.argsort(eigenvalues)[::-1]  # Get indices that sort eigenvalues from largest to smallest
        eigenvalues = eigenvalues[idxs]  # Reorder eigenvalues in descending order
        eigenvectors = eigenvectors[:, idxs]  # Reorder eigenvector columns to match the sorted eigenvalues

        self.components = eigenvectors[:, :self.n_components].T  # Keep the top n_components eigenvectors as rows

        total_variance = np.sum(eigenvalues)  # Sum all eigenvalues to get the total variance in the data
        self.explained_variance_ratio = eigenvalues[:self.n_components] / total_variance  # Compute variance ratio for kept components

    def transform(self, X):  # Project new or training data X onto the learned principal components
        X = np.asarray(X, dtype=float)  # Convert input to a float NumPy array
        X_centered = X - self.mean  # Center the data using the training mean (avoid data leakage)
        return np.dot(X_centered, self.components.T)  # Project centered data into the lower-dimensional subspace

    def fit_transform(self, X):  # Convenience method to fit PCA and transform X in one step
        self.fit(X)  # Learn the mean and principal components from X
        return self.transform(X)  # Return the projected lower-dimensional representation


# --- Quick Example Usage ---
if __name__ == "__main__":  # Run this example only when executing the script directly
    X = np.array([  # Create a toy 2D dataset with 5 samples strongly correlated along the diagonal
        [2.5, 2.4],
        [0.5, 0.7],
        [2.2, 2.9],
        [1.9, 2.2],
        [3.1, 3.0]
    ])

    pca = PCA(n_components=1)  # Initialize PCA to reduce from 2D down to 1D
    X_projected = pca.fit_transform(X)  # Fit PCA on X and project it onto the 1st principal component

    print("Original shape:", X.shape)  # Expected: (5, 2)
    print("Projected shape:", X_projected.shape)  # Expected: (5, 1)
    print("Explained variance ratio:", pca.explained_variance_ratio)  # Fraction of total variance preserved in 1D
    print("Projected data:\n", X_projected)  # Print the 1D coordinates along the principal axis