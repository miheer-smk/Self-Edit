from dataclasses import FrozenInstanceError
from unittest import TestCase

import numpy as np

from metadata_fixtures import DENSE, QWEN3, TINY, inventory
from selfedit.inspection import describe, inspect_router


class RoutingTests(TestCase):
    def setUp(self):
        self.cat = describe(TINY, inventory(TINY))
        self.logits = np.log(np.array([[4., 3., 2., 1.]], dtype=np.float32))
        self.ids = np.array([[0, 1]])
        self.weights = np.array([[.4, .3]])

    def test_derived_and_observed_are_distinct(self):
        ref, = inspect_router(self.cat, 0, self.logits)
        self.assertEqual((ref.source, ref.expert_ids, ref.position), ("derived", (0, 1), (0,)))
        self.assertFalse(ref.boundary_tie)
        self.assertAlmostEqual(sum(ref.weights), .7, places=6)
        actual, = inspect_router(self.cat, 0, self.logits, ids=self.ids, weights=self.weights)
        self.assertEqual((actual.source, actual.weights), ("observed", (.4, .3)))
        self.assertEqual(self.ids.tolist(), [[0, 1]])
        self.assertEqual(self.weights.tolist(), [[.4, .3]])
        self.assertEqual(tuple(self.logits[0]), actual.logits)
        self.ids.fill(3)
        self.weights.fill(0.)
        self.logits.fill(0.)
        self.assertEqual((actual.expert_ids, actual.weights), ((0, 1), (.4, .3)))
        self.assertGreater(actual.logits[0], 1.)
        with self.assertRaises(FrozenInstanceError):
            actual.source = "modified"

    def test_qwen3_normalization(self):
        cfg = dict(QWEN3, num_hidden_layers=1, num_experts=4, num_experts_per_tok=2)
        cat = describe(cfg, inventory(cfg))
        got, = inspect_router(cat, 0, self.logits, ids=self.ids, weights=self.weights / .7)
        self.assertAlmostEqual(sum(got.weights), 1.)
        with self.assertRaises(ValueError):
            inspect_router(cat, 0, self.logits, ids=self.ids, weights=self.weights)

    def test_mask_and_cutoff_ties(self):
        x = np.zeros((2, 3, 4))
        x.flags.writeable = False
        mask = np.array([[True, False, False], [False, True, True]])
        routes = inspect_router(self.cat, 1, x, mask=mask)
        self.assertEqual([r.position for r in routes], [(0, 0), (1, 1), (1, 2)])
        self.assertTrue(all(r.boundary_tie and r.expert_ids == (0, 1) for r in routes))
        observed = inspect_router(self.cat, 1, x, mask=mask,
                                  ids=np.tile([3, 0], (2, 3, 1)), weights=np.full((2, 3, 2), .25))
        self.assertTrue(all(r.boundary_tie and r.expert_ids == (3, 0) for r in observed))
        self.assertEqual(inspect_router(self.cat, 1, x, mask=~np.ones_like(mask)), ())

    def test_invalid_observed_pairs(self):
        for ids, weights in ((None, self.weights), (self.ids, None), ([[0, 0]], self.weights),
                             ([[0, 4]], self.weights), ([[-1, 0]], self.weights),
                             ([[0., 1.]], self.weights), ([[0, 2]], [[.4, .2]]),
                             ([[0, 1]], [[.3, .4]]), ([[0]], [[.4]]),
                             (self.ids, [[0., np.nan]]), (self.ids, [[1., -.1]])):
            with self.subTest(ids=ids, weights=weights), self.assertRaises(ValueError):
                inspect_router(self.cat, 0, self.logits,
                               ids=None if ids is None else np.asarray(ids),
                               weights=None if weights is None else np.asarray(weights))

    def test_invalid_logits_mask_layer_and_dense(self):
        for x in (np.empty((0, 4)), np.ones(4), np.ones((2, 3)), np.ones((1, 4), dtype=int),
                  np.full((1, 4), np.inf), np.full((1, 4), 1.e100), np.full((1, 4), np.nan)):
            with self.assertRaises(ValueError):
                inspect_router(self.cat, 0, x)
        for mask in (np.ones((2,), bool), np.ones((1,), int)):
            with self.assertRaises(ValueError):
                inspect_router(self.cat, 0, self.logits, mask=mask)
        for layer in (-1, True, 2):
            with self.assertRaises(ValueError):
                inspect_router(self.cat, layer, self.logits)
        with self.assertRaises(ValueError):
            inspect_router(describe(DENSE, inventory(DENSE)), 0, self.logits)
