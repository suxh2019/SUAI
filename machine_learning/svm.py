# Import NumPy for vectorized math, arrays, and random number generation
import numpy as np


# Define a class for a binary Linear Support Vector Machine (labels: -1 and +1)
class LinearSVM:
    # Initialize hyperparameters when creating an instance of the model
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        # Step size for each gradient descent update
        self.lr = learning_rate
        # Regularization strength controlling the margin vs. misclassification tradeoff
        self.lambda_param = lambda_param
        # Total number of passes (epochs) over the training dataset
        self.n_iters = n_iters
        # Weight vector w (initialized during training once feature count is known)
        self.w = None
        # Bias scalar b (shifts the decision boundary away from the origin)
        self.b = None

    # Train the SVM on feature matrix X (shape: [n_samples, n_features]) and labels y
    def fit(self, X, y):
        # Unpack the number of training examples and features per example
        n_samples, n_features = X.shape
        # Convert labels strictly to -1 (negative class) or +1 (positive class)
        y_ = np.where(y <= 0, -1, 1)

        # Initialize all weights to zero
        self.w = np.zeros(n_features)
        # Initialize bias to zero
        self.b = 0.0

        # Loop over the dataset for n_iters epochs
        for _ in range(self.n_iters):
            # Iterate through each individual training sample (index idx and vector x_i)
            for idx, x_i in enumerate(X):
                # Check whether the sample is correctly classified outside the margin (>= 1)
                condition = y_[idx] * (np.dot(x_i, self.w) + self.b) >= 1

                # Case 1: Point is safely outside the margin (hinge loss gradient is 0)
                if condition:
                    # Only shrink w via the L2 regularization gradient (2 * lambda * w)
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                # Case 2: Point violates the margin or is misclassified
                else:
                    # Update w using both L2 regularization and the hinge loss subgradient
                    self.w -= self.lr * (2 * self.lambda_param * self.w - y_[idx] * x_i)
                    # Update bias b using the hinge loss subgradient with respect to b
                    self.b += self.lr * y_[idx]

    # Predict class labels (-1 or +1) for new input samples X
    def predict(self, X):
        # Compute the signed distance score: w^T x + b
        linear_output = np.dot(X, self.w) + self.b
        # Return +1 for non-negative scores and -1 for negative scores
        return np.where(linear_output >= 0, 1, -1)


# Run this block only when executing the script directly
if __name__ == "__main__":
    # Fix the random seed so the generated data and results are reproducible
    np.random.seed(42)

    # Generate 50 points for class -1 centered around (-2, -2)
    class_neg = np.random.randn(50, 2) + np.array([-2.0, -2.0])
    # Generate 50 points for class +1 centered around (+2, +2)
    class_pos = np.random.randn(50, 2) + np.array([2.0, 2.0])

    # Stack both classes vertically into a single feature matrix X (shape: [100, 2])
    X = np.vstack((class_neg, class_pos))
    # Create the corresponding label vector y: fifty -1s followed by fifty +1s
    y = np.hstack((-np.ones(50), np.ones(50)))

    # Create a LinearSVM model with default-friendly hyperparameters
    svm = LinearSVM(learning_rate=0.001, lambda_param=0.01, n_iters=1000)
    # Train the model on the synthetic dataset
    svm.fit(X, y)

    # Generate predictions on the training data to verify the learned boundary
    predictions = svm.predict(X)
    # Compute classification accuracy as the fraction of matching labels
    accuracy = np.mean(predictions == y)

    # Print the learned weight vector w
    print("Learned weights (w):", svm.w)
    # Print the learned bias term b
    print("Learned bias (b):   ", round(svm.b, 4))
    # Print the final accuracy as a percentage
    print(f"Training accuracy:   {accuracy * 100:.2f}%")

    # Define two new unseen test points (one in each cluster region)
    test_points = np.array([[-3.0, -2.5], [2.5, 3.0]])
    # Predict classes for the two test points
    test_preds = svm.predict(test_points)
    # Display the predictions for the unseen points
    print("Test point predictions:", test_preds)