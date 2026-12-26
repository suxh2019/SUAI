# Import NumPy for vectorized math, arrays, and synthetic data generation
import numpy as np


# Define a class for a Gaussian Naive Bayes classifier
class GaussianNaiveBayes:
    # Initialize placeholders for learned statistics (filled during fit)
    def __init__(self, eps=1e-9):
        # Small constant added to variance to prevent division by zero
        self.eps = eps
        # Unique class labels found in the training data
        self._classes = None
        # Mean of each feature for each class (shape: [n_classes, n_features])
        self._mean = None
        # Variance of each feature for each class (shape: [n_classes, n_features])
        self._var = None
        # Prior probability P(class) for each class (shape: [n_classes])
        self._priors = None

    # Train the model by computing the mean, variance, and prior for each class
    def fit(self, X, y):
        # Convert inputs to NumPy arrays for consistent indexing
        X = np.array(X)
        y = np.array(y)
        # Unpack the number of training examples and features per example
        n_samples, n_features = X.shape
        # Find all distinct class labels
        self._classes = np.unique(y)
        # Count how many distinct classes exist
        n_classes = len(self._classes)

        # Allocate arrays to store mean, variance, and prior for every class
        self._mean = np.zeros((n_classes, n_features), dtype=np.float64)
        self._var = np.zeros((n_classes, n_features), dtype=np.float64)
        self._priors = np.zeros(n_classes, dtype=np.float64)

        # Loop over each class index and class label
        for idx, c in enumerate(self._classes):
            # Select all training rows that belong to class c
            X_c = X[y == c]
            # Compute the mean of each feature across samples in class c
            self._mean[idx, :] = X_c.mean(axis=0)
            # Compute the variance of each feature across samples in class c
            self._var[idx, :] = X_c.var(axis=0) + self.eps
            # Compute the class prior probability: fraction of samples in class c
            self._priors[idx] = X_c.shape[0] / float(n_samples)

    # Compute the Gaussian log-likelihood log P(x_j | class_idx) for each feature
    def _log_gaussian_pdf(self, class_idx, x):
        # Retrieve the learned mean vector for this class
        mean = self._mean[class_idx]
        # Retrieve the learned variance vector for this class
        var = self._var[class_idx]
        # Evaluate log of the Gaussian PDF element-wise: -0.5*log(2*pi*var) - ((x-mean)^2)/(2*var)
        return -0.5 * np.log(2.0 * np.pi * var) - ((x - mean) ** 2) / (2.0 * var)

    # Predict the class label for a single input sample x
    def _predict_single(self, x):
        # List to store the unnormalized log-posterior score for each class
        posteriors = []

        # Loop through each class to compute log P(c) + sum_j log P(x_j | c)
        for idx in range(len(self._classes)):
            # Compute the log of the prior probability P(class)
            log_prior = np.log(self._priors[idx])
            # Sum the log-likelihoods across all features (the "naive" independence assumption)
            log_likelihood = np.sum(self._log_gaussian_pdf(idx, x))
            # Add log prior and log likelihood to get the log posterior
            posteriors.append(log_prior + log_likelihood)

        # Return the class label with the highest log-posterior score
        return self._classes[np.argmax(posteriors)]

    # Predict class labels for an array of multiple input samples X
    def predict(self, X):
        # Run _predict_single on each sample in X and return results as a NumPy array
        return np.array([self._predict_single(x) for x in X])


# Run this block only when executing the script directly
if __name__ == "__main__":
    # Fix the random seed so the generated data and results are reproducible
    np.random.seed(42)

    # Generate 50 points for class 0 centered around (-2, -2)
    class_0 = np.random.randn(50, 2) + np.array([-2.0, -2.0])
    # Generate 50 points for class 1 centered around (+2, +2)
    class_1 = np.random.randn(50, 2) + np.array([2.0, 2.0])

    # Stack both classes vertically into a single feature matrix X (shape: [100, 2])
    X = np.vstack((class_0, class_1))
    # Create the corresponding label vector y: fifty 0s followed by fifty 1s
    y = np.hstack((np.zeros(50, dtype=int), np.ones(50, dtype=int)))

    # Instantiate the Gaussian Naive Bayes classifier
    gnb = GaussianNaiveBayes()
    # Train the model by estimating per-class means, variances, and priors
    gnb.fit(X, y)

    # Generate predictions on the training dataset
    predictions = gnb.predict(X)
    # Compute classification accuracy as the fraction of matching labels
    accuracy = np.mean(predictions == y)
    # Print the training accuracy as a percentage
    print(f"Training accuracy:     {accuracy * 100:.2f}%")

    # Define two new unseen test points (one near each cluster)
    test_points = np.array([[-3.0, -2.5], [2.5, 3.0]])
    # Predict class labels for the unseen test points
    test_preds = gnb.predict(test_points)
    # Display the predictions for the unseen points
    print("Test point predictions:", test_preds)