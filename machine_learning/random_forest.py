from collections import Counter  # Import Counter to find the most common class label (majority vote)
import numpy as np  # Import NumPy for numerical and array operations


class Node:  # Define a node structure for the decision trees
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):  # Initialize node attributes
        self.feature = feature  # Index of the feature used to split at this node
        self.threshold = threshold  # Threshold value used to divide left and right branches
        self.left = left  # Left child node (samples with feature <= threshold)
        self.right = right  # Right child node (samples with feature > threshold)
        self.value = value  # Predicted class label (only set for leaf nodes)

    def is_leaf(self):  # Helper method to check if this node is a leaf
        return self.value is not None  # A node is a leaf if it stores a class prediction


class DecisionTree:  # Define a single decision tree classifier used inside the forest
    def __init__(self, max_depth=10, min_samples_split=2, max_features=None, rng=None):  # Initialize tree hyperparameters
        self.max_depth = max_depth  # Maximum allowed depth of the tree
        self.min_samples_split = min_samples_split  # Minimum samples required to attempt a split
        self.max_features = max_features  # Number of random features considered at each split
        self.rng = rng if rng is not None else np.random.default_rng()  # Random number generator
        self.root = None  # Placeholder for the root node of the fitted tree

    def fit(self, X, y):  # Train the decision tree on feature matrix X and labels y
        X = np.asarray(X, dtype=float)  # Convert features to a float NumPy array
        y = np.asarray(y)  # Convert labels to a NumPy array
        n_features = X.shape[1]  # Count total number of features
        self.max_features = n_features if self.max_features is None else min(self.max_features, n_features)  # Cap max_features
        self.root = self._grow_tree(X, y, depth=0)  # Recursively build the tree starting at depth 0

    def _grow_tree(self, X, y, depth):  # Recursively split data to build the tree
        n_samples, n_features = X.shape  # Get current number of samples and features
        n_labels = len(np.unique(y))  # Count distinct class labels in the current node

        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:  # Check stopping conditions
            return Node(value=self._most_common_label(y))  # Return a leaf node with the majority class

        feat_idxs = self.rng.choice(n_features, size=self.max_features, replace=False)  # Randomly select feature subset
        best_feat, best_thresh = self._best_split(X, y, feat_idxs)  # Find the split that minimizes Gini impurity

        if best_feat is None:  # Stop if no valid split improves the separation
            return Node(value=self._most_common_label(y))  # Return a leaf node with the majority class

        left_idxs = X[:, best_feat] <= best_thresh  # Boolean mask for samples going to the left child
        right_idxs = X[:, best_feat] > best_thresh  # Boolean mask for samples going to the right child

        left_child = self._grow_tree(X[left_idxs], y[left_idxs], depth + 1)  # Recursively grow the left subtree
        right_child = self._grow_tree(X[right_idxs], y[right_idxs], depth + 1)  # Recursively grow the right subtree
        return Node(feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)  # Return internal node

    def _best_split(self, X, y, feat_idxs):  # Search candidate features and thresholds for the best split
        best_gini = float("inf")  # Track the lowest weighted Gini impurity found so far
        split_idx, split_thresh = None, None  # Initialize best feature index and threshold

        for feat_idx in feat_idxs:  # Loop through each randomly chosen feature
            X_col = X[:, feat_idx]  # Extract all values for this feature
            thresholds = np.unique(X_col)  # Test each unique value as a candidate split threshold

            for thresh in thresholds:  # Loop through each candidate threshold
                left_mask = X_col <= thresh  # Samples routed left by this threshold
                right_mask = X_col > thresh  # Samples routed right by this threshold

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:  # Skip degenerate splits with an empty side
                    continue  # Move to the next threshold

                gini = self._weighted_gini(y[left_mask], y[right_mask])  # Compute weighted Gini impurity of the split
                if gini < best_gini:  # Check if this split is better than the previous best
                    best_gini = gini  # Update the lowest Gini impurity
                    split_idx = feat_idx  # Record the best feature index
                    split_thresh = thresh  # Record the best threshold value

        return split_idx, split_thresh  # Return the best feature and threshold found

    def _gini(self, y):  # Compute Gini impurity for a single group of labels
        _, counts = np.unique(y, return_counts=True)  # Count occurrences of each class
        probs = counts / len(y)  # Convert counts into class probabilities
        return 1.0 - np.sum(probs ** 2)  # Return Gini impurity: 1 - sum(p_i^2)

    def _weighted_gini(self, y_left, y_right):  # Compute sample-weighted Gini impurity of two child nodes
        n = len(y_left) + len(y_right)  # Total number of samples across both children
        return (len(y_left) / n) * self._gini(y_left) + (len(y_right) / n) * self._gini(y_right)  # Weighted average

    def _most_common_label(self, y):  # Return the majority class label in y
        return Counter(y).most_common(1)[0][0]  # Extract the label with the highest count

    def predict(self, X):  # Predict class labels for all samples in X
        X = np.asarray(X, dtype=float)  # Convert input data to a float NumPy array
        return np.array([self._traverse_tree(x, self.root) for x in X])  # Traverse tree for each sample

    def _traverse_tree(self, x, node):  # Route a single sample x from a node down to a leaf
        if node.is_leaf():  # Base case: reached a leaf node
            return node.value  # Return the stored class label (must be indented 4 spaces under `if`)
        if x[node.feature] <= node.threshold:  # Check if sample belongs to the left branch
            return self._traverse_tree(x, node.left)  # Recurse into the left child
        return self._traverse_tree(x, node.right)  # Otherwise recurse into the right child