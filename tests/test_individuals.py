import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:  # these tests need the training environment
    torch = None


def explicit_loo_r2(X, Y, lam):
    n = len(Y)
    sse = sst = 0.0
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        Xk, Yk = X[keep], Y[keep]
        xm, ym = Xk.mean(0), Yk.mean(0)
        W = np.linalg.solve((Xk - xm).T @ (Xk - xm) + lam * np.eye(X.shape[1]), (Xk - xm).T @ (Yk - ym))
        sse += ((Y[i] - ym - (X[i] - xm) @ W) ** 2).sum()
        sst += ((Y[i] - ym) ** 2).sum()
    return 1 - sse / sst


@unittest.skipIf(torch is None, "torch not installed")
class TestIndividualsFromEmbeddings(unittest.TestCase):
    def setUp(self):
        import individuals_from_embeddings as ie
        self.ie = ie
        rng = np.random.default_rng(0)
        self.rng = rng
        self.M = (rng.random((16, 6)) < 0.5).astype(float)  # 16 predicates, 6 individuals
        self.W = rng.normal(size=(6, 32))  # one vector per individual

    def test_loo_formula(self):
        Y = self.M @ self.W + self.rng.normal(size=(16, 32))
        for lam in (1e-2, 1.0, 10.0):
            self.assertAlmostEqual(self.ie.loo_ridge_r2(self.M, Y, lam), explicit_loo_r2(self.M, Y, lam), places=8)
        self.assertAlmostEqual(self.ie.loo_ridge_r2(np.ones((16, 1)), Y, 1.0), 0.0, places=8)  # constant feature

    def test_additive_structure_is_found(self):
        ie = self.ie
        E = 3.0 + self.M @ self.W + 0.3 * self.rng.normal(size=(16, 32))
        r2, _ = ie.best_r2(self.M, E, ie.DEFAULT_LAMBDAS)
        self.assertGreater(r2, 0.8)
        null, p = ie.permutation_test(self.M, E, ie.DEFAULT_LAMBDAS, 200, self.rng)
        self.assertLess(p, 0.01)
        self.assertLess(null.mean(), 0.2)
        other = (self.rng.random((16, 6)) < 0.5).astype(float)  # another world
        self.assertLess(ie.best_r2(other, E, ie.DEFAULT_LAMBDAS)[0], 0.3)
        self.assertGreater(ie.similarity_correlation(E, self.M), 0.5)
        variance, _ = ie.pca_spectrum(E)
        self.assertGreater(sum(variance[:6]), 0.95)  # (at most 6 dimensions: the individuals)

    def test_no_structure(self):
        ie = self.ie
        E = self.rng.normal(size=(16, 32))
        self.assertLess(ie.best_r2(self.M, E, ie.DEFAULT_LAMBDAS)[0], 0.1)
        _, p = ie.permutation_test(self.M, E, ie.DEFAULT_LAMBDAS, 200, self.rng)
        self.assertGreater(p, 0.01)

    def test_expected_dimension(self):
        ie = self.ie
        E = self.M @ self.W
        res = ie.analyse(E, self.M, [self.M], [1.0], 0, self.rng)
        self.assertEqual(res["expected_dimension"], 6)
        same_size = np.zeros((16, 6))  # 16 predicates, each true of 3 of the 6 individuals
        for row in same_size:
            row[self.rng.choice(6, 3, replace=False)] = 1
        self.assertEqual(np.linalg.matrix_rank(same_size), 6)
        res = ie.analyse(same_size @ self.W, same_size, [same_size], [1.0], 0, self.rng)
        self.assertEqual(res["expected_dimension"], 5)  # the columns sum to a constant, absorbed by the intercept
        self.assertGreater(sum(res["pca_explained_variance"][:5]), 1 - 1e-9)

    def test_predicate_vectors_electra(self):
        # the discriminator of an ELECTRA-style model has no output vectors
        import torch
        from individuals_from_embeddings import predicate_vectors
        vocab = ["[PAD]", "[MASK]", "A", "B", "a"]
        sd = {"tok_emb.weight": torch.randn(5, 4), "mlm_head.weight": torch.randn(5, 4)}
        self.assertEqual(set(predicate_vectors(sd, vocab, ["A", "B"])), {"input", "output"})
        sd["mlm_head.weight"] = torch.randn(1, 4)
        vectors = predicate_vectors(sd, vocab, ["A", "B"])
        self.assertEqual(set(vectors), {"input"})
        self.assertTrue(np.allclose(vectors["input"], sd["tok_emb.weight"][2:4].numpy()))

    def test_predicate_tokens(self):
        from classes_fol import P
        preds = [P("A", 1), P("C", 1)]
        for notation in ("infix", "polish"):
            self.assertEqual(self.ie.predicate_tokens(preds, "char", notation), ["A", "C"])
            with self.assertRaises(ValueError):
                self.ie.predicate_tokens(preds, "bigram2", notation)
        self.assertEqual(self.ie.predicate_tokens(preds, "bigram", "infix"), ["A(", "C("])
        with self.assertRaises(ValueError):  # (a predicate is followed by a variable: "Aa", "Ab", ...)
            self.ie.predicate_tokens(preds, "bigram", "polish")


if __name__ == "__main__":
    unittest.main()
