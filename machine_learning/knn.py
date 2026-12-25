# Import Counter to easily count class votes among the k nearest neighbors
from collections import Counter
# Import NumPy for vectorized math, arrays, and synthetic data generation
import numpy as np


# Define a class for k-Nearest Neighbors classification
class KNN:
    # Initialize the model with the number of neighbors k (default: 3)
    def __init__(self, k=3):
        # Store k so we know how many closest points vote on each prediction
        self.k = k
        # Placeholder for training feature matrix X
        self.X_train = None
        # Placeholder for training label vector y
        self.y_train = None

    # Store the training data (k-NN is a "lazy learner" with no weight training step)
    def fit(self, X, y):
        # Save training features as a NumPy array
        self.X_train = np.array(X)
        # Save training labels as a NumPy array
        self.y_train = np.array(y)

    # Compute the Euclidean (straight-line) distance between two feature vectors
    def _euclidean_distance(self, x1, x2):
        # Subtract element-wise, square differences, sum them, and take the square root
        return np.sqrt(np.sum((x1 - x2) ** 2))

    # Predict the class label for a single new data point x
    def _predict_single(self, x):
        # Compute the distance from x to every point in the training set
        distances = [self._euclidean_distance(x, x_train) for x_train in self.X_train]
        # Get the indices of the k smallest distances (the k nearest neighbors)
        k_indices = np.argsort(distances)[: self.k]
        # Look up the class labels corresponding to those k nearest neighbors
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        # Find the most common label among the k neighbors (majority vote)
        most_common = Counter(k_nearest_labels).most_common(1)
        # Return the winning label (element [0][0] extracts the label from [(label, count)])
        return most_common[0][0]

    # Predict class labels for an array of multiple input points X
    def predict(self, X):
        # Run _predict_single on each point x in X and return results as a NumPy array
        return np.array([self._predict_single(x) for x in X])


# Run this block only when executing the script directly
if __name__ == "__main__":
    # Fix the random seed so the generated data and results are reproducible
    np.random.seed(42)

    # Generate 20 points for class 0 centered around (-2, -2)
    class_0 = np.random.randn(20, 2) + np.array([-2.0, -2.0])
    # Generate 20 points for class 1 centered around (+2, +2)
    class_1 = np.random.randn(20, 2) + np.array([2.0, 2.0])

    # Stack both classes vertically into one training feature matrix (shape: [40, 2])
    X_train = np.vstack((class_0, class_1))
    # Create the corresponding label vector: twenty 0s followed by twenty 1s
    y_train = np.hstack((np.zeros(20, dtype=int), np.ones(20, dtype=int)))

    # Define two unseen test points (one near each cluster)
    X_test = np.array([[-1.5, -2.5], [2.5, 1.5]])

    # Create a k-NN classifier using k=3 nearest neighbors
    knn = KNN(k=3)
    # "Train" the model by storing the training dataset
    knn.fit(X_train, y_train)

    # Predict class labels for the unseen test points
    test_preds = knn.predict(X_test)
    # Print the predicted classes for the test points
    print("Test point predictions:", test_preds)

    # Check accuracy on the training data (note: with k=1 this is always 100%)
    train_preds = knn.predict(X_train)
    # Calculate the fraction of training samples classified correctly
    accuracy = np.mean(train_preds == y_train)
    # Print the training accuracy as a percentage
    print(f"Training accuracy:     {accuracy * 100:.2f}%")