import itertools
import random
import unittest
from functools import lru_cache

import tf_generation_fol as tff
from classes_fol import P, V, C, PredApp, Neg, Ex, Conj, InterpretationFunc, Model, VarAssignment


def all_closed_formulas(preds, variables, max_depth):
    # brute force: all closed formula strings of depth <= max_depth
    @lru_cache(None)
    def by_depth(d, bag):  # formulas of depth d whose free variables are in `bag`
        if d == 1:
            return [f"{p._name}({','.join(args)})" for p in preds
                    for args in itertools.product(sorted(bag), repeat=p.arity)]
        res = [f"(¬{f})" for f in by_depth(d - 1, bag)]
        for x in variables:
            res += [f"(∃{x}{f})" for f in by_depth(d - 1, bag | {x})]
        shallower = [f for e in range(1, d - 1) for f in by_depth(e, bag)]
        res += [f"({a}∧{b})" for a in by_depth(d - 1, bag) for b in shallower + by_depth(d - 1, bag)]
        res += [f"({a}∧{b})" for a in shallower for b in by_depth(d - 1, bag)]
        return res
    return [f for d in range(1, max_depth + 1) for f in by_depth(d, frozenset())]


def model_from_world(world, domain):
    return Model(set(domain), InterpretationFunc({}, {pred: set(t) for pred, t in world}))


class TestFOLClasses(unittest.TestCase):
    def setUp(self):
        self.A, self.R = P("A", 1), P("R", 2)
        self.x, self.y = V("x"), V("y")
        self.m = Model({0, 1, 2}, InterpretationFunc({C("c"): 2}, {self.A: {(0,)}, self.R: {(0, 1), (1, 1)}}))

    def check(self, f):
        return f.check_closed(self.m)

    def test_semantics(self):
        A, R, x, y = self.A, self.R, self.x, self.y
        self.assertTrue(self.check(Ex(x, PredApp(A, [x]))))
        self.assertFalse(self.check(PredApp(A, [C("c")])))
        self.assertTrue(self.check(Ex(y, Neg(Ex(x, PredApp(R, [x, y]))))))  # y=0 or y=2 has no R-predecessor
        self.assertFalse(self.check(Neg(Ex(x, Ex(y, PredApp(R, [x, y]))))))
        self.assertTrue(self.check(Ex(x, Conj(PredApp(A, [x]), Ex(y, PredApp(R, [x, y]))))))
        self.assertFalse(self.check(Ex(x, Conj(PredApp(A, [x]), Ex(y, PredApp(R, [y, x]))))))
        # shadowing: the inner quantifier rebinds x
        self.assertTrue(self.check(Ex(x, Conj(PredApp(A, [x]), Ex(x, PredApp(R, [x, x]))))))

    def test_assignment_not_mutated(self):
        f = VarAssignment({})
        g = f.assign(self.x, 1)
        self.assertNotIn(self.x, f._dic)
        self.assertEqual(g.map([self.x, C("c")]), [1, C("c")])


class TestFOLEnumeration(unittest.TestCase):
    def check_bijection(self, preds, n_vars, max_depth):
        variables = [chr(ord("a") + i) for i in range(n_vars)]
        tff.setup([0, 1], variables, preds, 0, 2, 1, max_depth, None, [])
        got = [str(tff.form_le(i, 0, [])) for i in range(tff.S[max_depth][0])]
        self.assertEqual(len(set(got)), len(got), "duplicate formulas")
        self.assertEqual(set(got), set(all_closed_formulas(preds, variables, max_depth)))

    def test_bijection(self):
        self.check_bijection([P("A", 1), P("B", 2)], 2, 4)
        self.check_bijection([P("A", 1)], 3, 4)
        self.check_bijection([P("A", 1), P("B", 1), P("C", 2)], 2, 4)

    def test_zero_ary_predicates(self):
        # used to loop forever: 0-ary predicates are closed atoms
        self.check_bijection([P("A", 0), P("B", 1)], 2, 3)

    def test_generate_worlds_prop_spread_small_extension(self):
        # used to crash with randint(2, 1) when prop_tf * (number of tuples) < 2
        random.seed(0)
        preds = [P("A", 1), P("B", 2)]
        worlds = tff.generate_worlds(preds, [0, 1, 2], 5, 0.5, prop_spread=True)
        self.assertGreaterEqual(len(worlds), 2)
        for w in worlds:
            sizes = {pred: len(t) for pred, t in w}
            self.assertLessEqual(sizes[P("A", 1)], 1)
            self.assertLessEqual(sizes[P("B", 2)], 4)

    def test_generate_worlds_sizes(self):
        random.seed(0)
        preds = [P("A", 1), P("B", 2)]
        worlds = tff.generate_worlds(preds, list(range(4)), 6, 0.5)
        self.assertEqual(len(worlds), 6)
        self.assertEqual(len(set(worlds)), 6)
        for w in worlds:
            self.assertEqual({pred: len(t) for pred, t in w}, {P("A", 1): 2, P("B", 2): 8})

    def test_load_worlds(self):
        import pickle, tempfile
        from pathlib import Path
        random.seed(0)
        preds = [P("A", 1), P("B", 2)]
        worlds = tff.generate_worlds(preds, list(range(4)), 4, 0.5)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pickle.dump({"domain": list(range(4)), "predicates": [("A", 1), ("B", 2)]}, open(d / "params.pkl", "wb"))
            pickle.dump(worlds[0], open(d / "act_world.pkl", "wb"))
            pickle.dump(worlds[1:], open(d / "alt_worlds.pkl", "wb"))
            for k in range(4):
                domain, p, act, alt = tff.load_worlds(d, k, 4, 2, 1, 2)
                self.assertEqual((domain, p, act), (list(range(4)), preds, worlds[k]))
                self.assertEqual(alt, [w for i, w in enumerate(worlds) if i != k])  # same order
            for bad in ((4, 4, 2, 1, 2), (0, 5, 2, 1, 2), (0, 4, 3, 1, 2), (0, 4, 2, 1, 1)):
                with self.assertRaises(ValueError):
                    tff.load_worlds(d, *bad)


if __name__ == "__main__":
    unittest.main()
