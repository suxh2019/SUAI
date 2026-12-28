import numpy as np  # Import NumPy for array operations and math
from collections import Counter  # Import Counter to find the most common class label


class Node:  # Define a class to represent a single node in the decision tree
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):  # Initialize node attributes
        self.feature = feature  # Index of the feature used to split at this node (None for leaf)
        self.threshold = threshold  # Threshold value used for the split (None for leaf)
        self.left = left  # Left child node (samples with feature <= threshold)
        self.right = right  # Right child node (samples with feature > threshold)
        self.value = value  # Predicted class label (only set if this is a leaf node)

    def is_leaf_node(self):  # Helper method to check whether this node is a leaf
        return self.value is not None  # A node is a leaf if it stores a predicted class value


class DecisionTreeClassifier:  # Define the Decision Tree classifier class
    def __init__(self, min_samples_split=2, max_depth=10):  # Set tree hyperparameters
        self.min_samples_split = min_samples_split  # Minimum samples required to attempt a split
        self.max_depth = max_depth  # Maximum allowed depth of the tree
        self.root = None  # Placeholder for the root node of the trained tree

    def fit(self, X, y):  # Train the decision tree on features X and labels y
        X = np.asarray(X)  # Convert input features to a NumPy array if not already one
        y = np.asarray(y)  # Convert target labels to a NumPy array if not already one
        self.root = self._grow_tree(X, y)  # Recursively build the tree starting from depth 0

    def _grow_tree(self, X, y, depth=0):  # Recursively construct the tree
        n_samples, n_features = X.shape  # Get number of samples and number of features at this node
        n_labels = len(np.unique(y))  # Count how many unique class labels exist at this node

        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:  # Check stopping conditions
            leaf_value = self._most_common_label(y)  # Pick the majority class as the leaf's prediction
            return Node(value=leaf_value)  # Return a leaf node

        best_feature, best_threshold = self._best_split(X, y, n_features)  # Find the split that maximizes Gini gain

        if best_feature is None:  # Handle case where no valid split exists (e.g., identical features)
            return Node(value=self._most_common_label(y))  # Return a leaf node with the majority class

        left_idxs, right_idxs = self._split(X[:, best_feature], best_threshold)  # Partition indices using best split
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)  # Recursively build the left subtree
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)  # Recursively build the right subtree
        return Node(best_feature, best_threshold, left, right)  # Return the internal decision node

    def _best_split(self, X, y, n_features):  # Search all features and thresholds for the best split
        best_gain = -1  # Initialize best Gini gain to a value lower than any valid gain
        split_idx, split_threshold = None, None  # Placeholders for the best feature index and threshold

        for feat_idx in range(n_features):  # Loop through each feature column
            X_column = X[:, feat_idx]  # Extract the values of the current feature
            thresholds = np.unique(X_column)  # Get all unique values to test as split thresholds

            for thr in thresholds:  # Loop through each candidate threshold
                gain = self._gini_gain(y, X_column, thr)  # Compute Gini gain for splitting on (feat_idx, thr)

                if gain > best_gain:  # Check if this split improves over the best found so far
                    best_gain = gain  # Update the best Gini gain
                    split_idx = feat_idx  # Update the best feature index
                    split_threshold = thr  # Update the best threshold value

        return split_idx, split_threshold  # Return the optimal feature index and threshold

    def _gini_gain(self, y, X_column, threshold):  # Compute reduction in Gini impurity from a split
        parent_gini = self._gini(y)  # Calculate Gini impurity before splitting

        left_idxs, right_idxs = self._split(X_column, threshold)  # Split sample indices into left and right groups

        if len(left_idxs) == 0 or len(right_idxs) == 0:  # Ignore splits that leave either side empty
            return -1  # Return -1 so empty splits are never selected

        n = len(y)  # Total number of samples at the parent node
        n_l, n_r = len(left_idxs), len(right_idxs)  # Number of samples in the left and right children
        g_l, g_r = self._gini(y[left_idxs]), self._gini(y[right_idxs])  # Gini impurity of each child
        child_gini = (n_l / n) * g_l + (n_r / n) * g_r  # Weighted average Gini impurity of the children

        return parent_gini - child_gini  # Gini gain is parent impurity minus weighted child impurity

    def _split(self, X_column, split_threshold):  # Partition indices based on a feature column and threshold
        left_idxs = np.argwhere(X_column <= split_threshold).flatten()  # Indices where value <= threshold
        right_idxs = np.argwhere(X_column > split_threshold).flatten()  # Indices where value > threshold
        return left_idxs, right_idxs  # Return left and right index arrays

    def _gini(self, y):  # Calculate Gini impurity: 1 - sum(p_i^2)
        _, counts = np.unique(y, return_counts=True)  # Count occurrences of each class label
        probabilities = counts / len(y)  # Convert counts into class probabilities
        return 1.0 - np.sum(probabilities ** 2)  # Return Gini impurity (0 means completely pure)

    def _most_common_label(self, y):  # Find the most frequent class label in y
        counter = Counter(y)  # Count frequency of each label
        return counter.most_common(1)[0][0]  # Return the label with the highest count

    def predict(self, X):  # Predict class labels for a batch of input samples
        X = np.asarray(X)  # Convert input samples to a NumPy array if needed
        return np.array([self._traverse_tree(x, self.root) for x in X])  # Traverse the tree for each sample

    def _traverse_tree(self, x, node):  # Recursively walk the tree to classify a single sample x
        if node.is_leaf_node():  # Stop if we have reached a leaf node
            return node.value  # Return the leaf's predicted class label

        if x[node.feature] <= node.threshold:  # Check the split condition for this node
            return self._traverse_tree(x, node.left)  # Move to the left child if condition holds
        return self._traverse_tree(x, node.right)  # Otherwise move to the right child


# --- Quick Example Usage ---
if __name__ == "__main__":  # Run the example only when this script is executed directly
    X_train = np.array([[2, 3], [1, 1], [3, 2], [6, 7], [7, 8], [8, 6]])  # Define toy 2D training features
    y_train = np.array([0, 0, 0, 1, 1, 1])  # Define binary class labels for training

    tree = DecisionTreeClassifier(min_samples_split=2, max_depth=3)  # Instantiate the classifier
    tree.fit(X_train, y_train)  # Train the decision tree on the toy dataset

    X_test = np.array([[2, 2], [7, 7]])  # Define two test points to classify
    predictions = tree.predict(X_test)  # Predict class labels for the test points
    print("Predictions:", predictions)  # Expected output: Predictions: [0 1]