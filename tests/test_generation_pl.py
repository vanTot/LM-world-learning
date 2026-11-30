import itertools
import unittest

import tf_generation as tfg
from classes import InterpretationFunc, PLetter, Neg, Conj


def all_pl_formulas(letters, max_depth):
    # brute force: all the formula strings of depth <= max_depth (depth(letter) = 1)
    by_depth = {1: list(letters)}
    for d in range(2, max_depth + 1):
        shallower = [f for e in range(1, d - 1) for f in by_depth[e]]
        cur = [f"(¬{f})" for f in by_depth[d - 1]]
        cur += [f"({a}∧{b})" for a in by_depth[d - 1] for b in shallower + by_depth[d - 1]]
        cur += [f"({a}∧{b})" for a in shallower for b in by_depth[d - 1]]
        by_depth[d] = cur
    return [f for d in by_depth for f in by_depth[d]]


class TestPLClasses(unittest.TestCase):
    def test_check(self):
        i = InterpretationFunc({"a"})
        a, b = PLetter("a"), PLetter("b")
        self.assertTrue(a.check(i))
        self.assertFalse(b.check(i))
        self.assertTrue(Neg(b).check(i))
        self.assertFalse(Conj(a, b).check(i))
        self.assertTrue(Conj(a, Neg(b)).check(i))
        self.assertEqual(str(Conj(a, Neg(b))), "(a∧(¬b))")

    def test_eq(self):
        self.assertEqual(Neg(PLetter("a")), Neg(PLetter("a")))
        self.assertNotEqual(Neg(PLetter("a")), PLetter("a"))


class TestPLEnumeration(unittest.TestCase):
    def check_bijection(self, number_pl, act_world, max_depth):
        tfg.setup(number_pl, max_depth, act_world, [])
        i_func = InterpretationFunc(set(act_world))
        trues = [tfg.true_le(i) for i in range(tfg.Ts[max_depth])]
        falses = [tfg.false_le(i) for i in range(tfg.Fs[max_depth])]
        self.assertTrue(all(f.check(i_func) for f in trues))
        self.assertFalse(any(f.check(i_func) for f in falses))
        t_strs, f_strs = [str(f) for f in trues], [str(f) for f in falses]
        self.assertEqual(len(set(t_strs)), len(t_strs), "duplicate true formulas")
        self.assertEqual(len(set(f_strs)), len(f_strs), "duplicate false formulas")
        self.assertEqual(set(t_strs) | set(f_strs), set(all_pl_formulas(tfg.letters, max_depth)))

    def test_bijection(self):
        self.check_bijection(4, {"a", "c"}, 3)
        self.check_bijection(5, {"b"}, 3)
        self.check_bijection(3, {"a", "b"}, 4)

    def test_depth_blocks(self):
        # indices in [Ts[d-1], Ts[d]) are exactly the formulas of depth d
        def depth(s):
            return 1 + max(itertools.accumulate((c == "(") - (c == ")") for c in s), default=0)
        tfg.setup(4, 4, {"a", "b"}, [])
        for d in range(1, 5):
            for i in range(tfg.Ts[d - 1], min(tfg.Ts[d], tfg.Ts[d - 1] + 300)):
                self.assertEqual(depth(str(tfg.true_le(i))), d)
            for i in range(tfg.Fs[d - 1], min(tfg.Fs[d], tfg.Fs[d - 1] + 300)):
                self.assertEqual(depth(str(tfg.false_le(i))), d)

    def test_alt_world_reindexing(self):
        # All worlds have the same number of true letters, so the index tables are world-independent and
        # decoding indices with an alternative world gives formulas true/false in that world (used by reps.py).
        tfg.setup(5, 3, {"a", "b"}, [])
        tables = (dict(tfg.Tc), dict(tfg.Fc))
        tfg.setup(5, 3, {"c", "e"}, [])
        self.assertEqual(tables, (dict(tfg.Tc), dict(tfg.Fc)))
        i_func = InterpretationFunc({"c", "e"})
        self.assertTrue(all(tfg.true_le(i).check(i_func) for i in range(0, tfg.Ts[3], 7)))
        self.assertFalse(any(tfg.false_le(i).check(i_func) for i in range(0, tfg.Fs[3], 7)))

    def test_n_true_letters(self):
        self.assertEqual(tfg.n_true_letters(100, 0.29), 29)
        self.assertEqual(tfg.n_true_letters(7, 0.5), 3)
        self.assertEqual(tfg.n_true_letters(10, 0.5), 5)

    def test_proportion_count(self):
        from common import proportion_count
        self.assertEqual(proportion_count(100, 0.29), 29)
        self.assertEqual(proportion_count(9, 0.5), 4)
        self.assertEqual(proportion_count(3, 0.4), 1)
        # identical to the plain truncation whenever there is no floating-point error
        for n in range(0, 200):
            for p in (0.1, 0.25, 0.4, 0.5, 0.75):
                exact = (n * round(p * 100)) // 100
                self.assertEqual(proportion_count(n, p), exact, (n, p))


if __name__ == "__main__":
    unittest.main()
