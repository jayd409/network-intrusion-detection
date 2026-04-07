import numpy as np

class DecisionStump:
    """Single-level decision tree using Gini impurity."""

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left_class = None
        self.right_class = None

    def gini(self, y):
        """Calculate Gini impurity."""
        _, counts = np.unique(y, return_counts=True)
        return 1 - np.sum((counts / len(y)) ** 2)

    def fit(self, X, y, feature_indices):
        """Find best split using random subset of features."""
        best_gain = -1

        for feat_idx in feature_indices:
            X_feat = X[:, feat_idx]

            # Sample quantiles for faster threshold search
            thresholds = np.quantile(X_feat, np.linspace(0.1, 0.9, 15))
            thresholds = np.unique(thresholds)

            for threshold in thresholds:
                left_mask = X_feat <= threshold
                right_mask = ~left_mask

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                y_left, y_right = y[left_mask], y[right_mask]
                gini_parent = self.gini(y)
                gini_child = (len(y_left) / len(y) * self.gini(y_left) +
                             len(y_right) / len(y) * self.gini(y_right))
                gain = gini_parent - gini_child

                if gain > best_gain:
                    best_gain = gain
                    self.feature = feat_idx
                    self.threshold = threshold
                    self.left_class = np.bincount(y_left).argmax()
                    self.right_class = np.bincount(y_right).argmax()

    def predict(self, X):
        """Predict class for samples."""
        if self.feature is None:
            return np.zeros(len(X), dtype=int)

        predictions = np.zeros(len(X), dtype=int)
        left_mask = X[:, self.feature] <= self.threshold
        predictions[left_mask] = self.left_class
        predictions[~left_mask] = self.right_class
        return predictions


class RandomForest:
    """Ensemble of decision stumps with bootstrap sampling."""

    def __init__(self, n_trees=50, random_state=42):
        self.n_trees = n_trees
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None
        self.feature_usage = None

    def fit(self, X, y):
        """Train forest with bootstrap sampling."""
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]
        n_feature_subset = max(1, int(np.sqrt(n_features)))
        self.feature_usage = np.zeros(n_features)

        for _ in range(self.n_trees):
            indices = rng.choice(len(X), len(X), replace=True)
            X_sample, y_sample = X[indices], y[indices]

            feature_indices = rng.choice(n_features, n_feature_subset, replace=False)

            tree = DecisionStump()
            tree.fit(X_sample, y_sample, feature_indices)
            self.trees.append(tree)

            if tree.feature is not None:
                self.feature_usage[tree.feature] += 1

        self.feature_importances_ = self.feature_usage / self.feature_usage.sum()

    def predict(self, X):
        """Majority vote across all trees."""
        predictions = np.array([tree.predict(X) for tree in self.trees])
        return np.apply_along_axis(lambda x: np.bincount(x).argmax(), 0, predictions)

    def feature_importance(self):
        """Return normalized feature importance scores."""
        return self.feature_importances_
