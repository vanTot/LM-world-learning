import itertools
import random
import unittest

import numpy as np

import unary_worlds as uw
from classes_fol import P, V, PredApp, Neg, Ex, Conj


def brute_force_consistent(M, subsets):
    actual = uw.cells(M)
    return {c for c in itertools.product((0, 1), repeat=M.shape[0])
            if all(any(all(c[i] == a[i] for i in s) for a in actual) for s in subsets if s)}


class TestUnaryWorlds(unittest.TestCase):
    def test_extension_matrix_and_merge(self):
        A, B, R = P("A", 1), P("B", 1), P("R", 2)
        world = [(A, frozenset({(0,), (2,)})), (B, frozenset({(2,), (3,)})), (R, frozenset({(0, 1)}))]
        preds = uw.unary_predicates([R, B, A])
        self.assertEqual(preds, [A, B])
        M = uw.extension_matrix(world, preds, [0, 1, 2, 3, 4])
        self.assertEqual(M.astype(int).tolist(), [[1, 0, 1, 0, 0], [0, 0, 1, 1, 0]])
        Mm, groups = uw.merge_indistinguishable(M, [0, 1, 2, 3, 4])
        self.assertEqual(groups, [[0], [1, 4], [2], [3]])  # 1 and 4 satisfy no unary predicate
        self.assertEqual(Mm.astype(int).tolist(), [[1, 0, 1, 0], [0, 0, 1, 1]])

    def test_consistent_cells_example(self):
        M = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]], dtype=bool)  # cells 110, 011, 101
        one = [(i,) for i in range(3)]
        two = list(itertools.combinations(range(3), 2))
        self.assertEqual(len(uw.consistent_cells(M, one)), 8)
        self.assertEqual(uw.consistent_cells(M, two) - uw.cells(M), {(1, 1, 1)})  # no pair is jointly false
        self.assertEqual(uw.consistent_cells(M, [(0, 1, 2)]), uw.cells(M))
        self.assertEqual(uw.redundant_individuals(M, one), [])  # each one is the only one falsifying a predicate
        M4 = np.concatenate([M, np.ones((3, 1), dtype=bool)], axis=1)  # + an individual with cell 111
        self.assertEqual(uw.redundant_individuals(M4, one), [3])
        self.assertEqual(uw.redundant_individuals(M4, two), [3])  # each pair is jointly true of another one
        self.assertEqual(uw.redundant_individuals(M4, [(0, 1, 2)]), [])

    def test_consistent_cells_brute_force(self):
        rng = random.Random(0)
        for _ in range(40):
            p, n = rng.randint(1, 6), rng.randint(1, 6)
            M = np.array([[rng.random() < 0.5 for _ in range(n)] for _ in range(p)], dtype=bool)
            subsets = [tuple(sorted(rng.sample(range(p), rng.randint(1, p)))) for _ in range(rng.randint(1, 5))]
            got = uw.consistent_cells(M, subsets)
            self.assertEqual(got, brute_force_consistent(M, subsets))
            self.assertTrue(uw.cells(M) <= got)
            for j in uw.redundant_individuals(M, subsets):  # removing it changes no projection
                rest = np.delete(M, j, axis=1)
                self.assertEqual(uw.consistent_cells(rest, subsets), got)

    def test_depth_bound_subsets(self):
        self.assertEqual(len(uw.depth_bound_subsets(6, 3)[0]), 2)  # (∃x(A(x)∧B(x))): depth 3
        self.assertEqual(len(uw.depth_bound_subsets(6, 5)[0]), 6)  # min(6, 8)

    def test_scope_predicate_sets(self):
        A, B, C = P("A", 1), P("B", 1), P("C", 1)
        x, y = V("x"), V("y")
        # (∃x(A(x)∧(∃y(B(x)∧C(y))))) and (∃x(A(x)∧(∃x B(x)))) (shadowing)
        f = Ex(x, Conj(PredApp(A, [x]), Ex(y, Conj(PredApp(B, [x]), PredApp(C, [y])))))
        self.assertEqual(sorted(map(sorted, uw.scope_predicate_sets(f))), [["A", "B"], ["C"]])
        g = Ex(x, Conj(PredApp(A, [x]), Neg(Ex(x, PredApp(B, [x])))))
        self.assertEqual(sorted(map(sorted, uw.scope_predicate_sets(g))), [["A"], ["B"]])
        self.assertEqual(sorted(map(sorted, uw.maximal_sets([frozenset("A"), frozenset("AB"), frozenset("C")]))),
                         [["A", "B"], ["C"]])


if __name__ == "__main__":
    unittest.main()
