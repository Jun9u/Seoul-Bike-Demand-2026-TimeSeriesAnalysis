import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_samples

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_clusters import manual_scores
from cluster_methods import alternate_medoids, geometry, mapping, pairwise, refine_swaps


class ClusteringTests(unittest.TestCase):
    def test_medoid_solution_has_no_improving_swap(self):
        v = np.random.default_rng(42).dirichlet([1, 2, 1], size=25)
        d = pairwise(v, "kmedoids")
        _, initial = alternate_medoids(d, 3, 7)
        labels, c = refine_swaps(d, initial)
        cost = d[:, c].min(axis=1).sum()
        np.testing.assert_array_equal(labels, d[:, c].argmin(axis=1))
        for j in range(len(c)):
            for h in np.setdiff1d(np.arange(len(d)), c):
                swapped = c.copy()
                swapped[j] = h
                self.assertGreaterEqual(d[:, swapped].min(axis=1).sum() + 1e-9, cost)

    def test_geometries_and_singleton_silhouette(self):
        v = np.array([[0.1, 0.9], [0.2, 0.8], [0.99, 0.01]])
        np.testing.assert_allclose(pairwise(v, "kmedoids"), cdist(v, v, "cityblock") / 2)
        np.testing.assert_allclose(geometry(v, "kmeans") ** 2, v)
        d = pairwise(geometry(v, "kmeans"), "kmeans")
        lab = np.array([0, 0, 1])
        np.testing.assert_allclose(
            manual_scores(d, lab)[0], silhouette_samples(d, lab, metric="precomputed")
        )
        with self.assertRaises(ValueError):
            geometry(v * 2, "kmeans")

    def test_label_permutation_preserves_matches(self):
        a = np.array([0, 0, 1, 1, 2, 2])
        b = np.array([1, 1, 2, 2, 0, 0])
        np.testing.assert_array_equal(mapping(a, b, 3)[b], a)
