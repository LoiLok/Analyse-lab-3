import unittest
import numpy as np
from tree import DecisionTree, CRITERIA, impurity

class TreeTests(unittest.TestCase):
    def test_separable(self):
        X = np.array([[0], [1], [2], [3]], dtype=float)
        y = np.array([0, 0, 1, 1])
        for criterion in CRITERIA:
            tree = DecisionTree(criterion, max_depth=2, min_leaf=1).fit(X, y)
            np.testing.assert_array_equal(tree.predict(X), y)
            self.assertEqual(tree.root.threshold, 1.5)

    def test_impurity(self):
        self.assertAlmostEqual(float(impurity(1, 2, "entropy")), 1)
        self.assertAlmostEqual(float(impurity(1, 2, "gini")), 0.5)

    def test_leaf(self):
        tree = DecisionTree("gini", max_depth=0, min_leaf=1)
        tree.fit(np.array([[0], [1], [2]]), np.array([1, 1, 0]))
        np.testing.assert_array_equal(tree.predict(np.array([[3], [4]])), [1, 1])

if __name__ == "__main__":
    unittest.main()
