import numpy as np  # Import NumPy for vectorized matrix and array operations


class LinearRegression:  # Define a class for Linear Regression trained via gradient descent
    def __init__(self, lr: float = 0.01, n_iters: int = 1000):  # Initialize training hyperparameters
        self.lr = lr  # Store the learning rate controlling gradient descent step size
        self.n_iters = n_iters  # Store the total number of training iterations
        self.weights = None  # Initialize weight vector placeholder (shape: n_features,)
        self.bias = None  # Initialize scalar bias term placeholder

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:  # Train the model on input features X and targets y
        n_samples, n_features = X.shape  # Extract number of samples (n) and number of features (d)
        self.weights = np.zeros(n_features)  # Initialize all feature weights to zero
        self.bias = 0.0  # Initialize the scalar intercept (bias) to zero

        for _ in range(self.n_iters):  # Loop over the specified number of gradient descent epochs
            y_pred = X @ self.weights + self.bias  # Compute linear predictions: y_hat = Xw + b
            error = y_pred - y  # Compute prediction residuals (y_hat - y) for each sample

            dw = (2 / n_samples) * (X.T @ error)  # Compute gradient of MSE loss with respect to weights
            db = (2 / n_samples) * np.sum(error)  # Compute gradient of MSE loss with respect to bias

            self.weights -= self.lr * dw  # Update weights in the opposite direction of the gradient
            self.bias -= self.lr * db  # Update bias in the opposite direction of the gradient

    def predict(self, X: np.ndarray) -> np.ndarray:  # Generate continuous predictions for new inputs X
        return X @ self.weights + self.bias  # Return dot product of features and learned weights plus bias


# --- Example Usage ---
np.random.seed(42)  # Set random seed for reproducible synthetic data generation
X_reg = 2 * np.random.rand(100, 1)  # Generate 100 random 1D input features in [0, 2)
y_reg = 4 + 3 * X_reg[:, 0] + np.random.randn(100) * 0.5  # Generate noisy targets y = 4 + 3x + noise

lin_model = LinearRegression(lr=0.1, n_iters=1000)  # Instantiate LinearRegression with lr=0.1
lin_model.fit(X_reg, y_reg)  # Fit weights and bias to the synthetic training dataset
preds_reg = lin_model.predict(np.array([[0.0], [2.0]]))  # Predict outputs at x = 0.0 and x = 2.0
print(f"Learned weight: {lin_model.weights[0]:.3f}, bias: {lin_model.bias:.3f}")  # Print learned parameters (~3.0 and ~4.0)
print(f"Predictions at x=0 and x=2: {preds_reg}")  # Print predicted target values