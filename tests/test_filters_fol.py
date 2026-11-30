import unittest

import filter_uw_fol as fu
import filter_uw_fol2 as fu2
import tf_generation_fol as tff
from classes_fol import P, V, PredApp, Neg, Ex, Conj, InterpretationFunc, Model

A, B, R = P("A", 1), P("B", 1), P("R", 2)
a, b = V("a"), V("b")


def model(ext):
    return Model({0, 1, 2}, InterpretationFunc({}, ext))


class TestBoundPositions(unittest.TestCase):
    def test_sibling_scopes(self):
        e1, e2 = Ex(a, PredApp(A, [a])), Ex(a, PredApp(B, [a]))
        f = Conj(e1, e2)
        s = str(f)  # ((∃aA(a))∧(∃aB(a)))
        pos = fu.bound_positions(f)
        self.assertEqual(pos[e1], [3, 6])
        self.assertEqual(pos[e2], [12, 15])
        self.assertTrue(all(s[i] == "a" for i in pos[e1] + pos[e2]))

    def test_shadowing_and_nesting(self):
        inner = Ex(a, PredApp(R, [a, b]))
        mid = Ex(b, Conj(PredApp(A, [a]), inner))
        outer = Ex(a, mid)
        s = str(outer)  # (∃a(∃b(A(a)∧(∃aR(a,b)))))
        pos = fu.bound_positions(outer)
        self.assertEqual([s[i] for i in pos[outer]], ["a", "a"])
        self.assertEqual([s[i] for i in pos[inner]], ["a", "a"])
        self.assertEqual([s[i] for i in pos[mid]], ["b", "b"])
        self.assertFalse(set(pos[outer]) & set(pos[inner]))
        self.assertEqual(pos[inner][1], s.index("R(") + 2)
        self.assertEqual(pos[mid][1], s.index("R(") + 4)


class TestUniqueWitness(unittest.TestCase):
    def test_sibling_scope_not_attributed(self):
        # A has a unique element (0), B has two: only the occurrences bound by the A-quantifier get a witness
        f = Conj(Ex(a, PredApp(A, [a])), Ex(a, PredApp(B, [a])))
        m = model({A: {(0,)}, B: {(1,), (2,)}})
        self.assertEqual(fu.unique_witness_positions(f, m), [(3, 0), (6, 0)])

    def test_shadowed_quantifier(self):
        # (∃a(B(a)∧(∃aA(a)))): the inner a has a unique witness (0); the outer one has two (1 and 2)
        f = Ex(a, Conj(PredApp(B, [a]), Ex(a, PredApp(A, [a]))))
        m = model({A: {(0,)}, B: {(1,), (2,)}})
        s = str(f)
        res = fu.unique_witness_positions(f, m)
        inner_binder = s.rindex("∃") + 1
        self.assertEqual(res, [(inner_binder, 0), (s.index("A(") + 2, 0)])

    def test_nested(self):
        # (∃a(∃bR(a,b))) with R = {(0,1)}: both variables have a unique witness
        f = Ex(a, Ex(b, PredApp(R, [a, b])))
        m = model({R: {(0, 1)}})
        s = str(f)
        res = sorted(fu.unique_witness_positions(f, m))
        self.assertEqual(res, [(2, 0), (5, 1), (s.index("R(") + 2, 0), (s.index("R(") + 4, 1)])


class TestWitnessVariants(unittest.TestCase):
    def test_many_shadowing_quantifiers(self):
        # used to raise "Ran out of spare variable names" (deduplicate_quantifiers needed a globally fresh
        # name for every shadowing quantifier); only `a` is available here
        inner = lambda P_: Ex(a, Conj(PredApp(P_, [a]), Ex(a, PredApp(P_, [a]))))
        f = Conj(inner(A), inner(B))
        m = model({A: {(0,)}, B: {(1,), (2,)}})
        s = str(f)
        res = fu.unique_witness_positions(f, m)
        self.assertEqual({s[c] for c, _ in res}, {"a"})
        self.assertEqual({w for _, w in res}, {0})
        self.assertEqual(max(c for c, _ in res) < s.index("B("), True)
        self.assertEqual(len(res), 4)  # two quantifiers over A, each with its binder + one occurrence

    def test_variant_semantics(self):
        # removing the inner ∃a of (∃a(A(a)∧(∃aR(a,a)))) must not let the outer ∃a capture its variable
        inner = Ex(a, PredApp(R, [a, a]))
        f = Ex(a, Conj(PredApp(A, [a]), inner))
        variants = dict((node, v) for v, node in fu.remove_one_ex_variants(f))
        self.assertEqual(str(variants[inner]), "(∃a(A(a)∧R(__witness__,__witness__)))")
        self.assertEqual(str(variants[f]), "(A(__witness__)∧(∃aR(a,a)))")


class TestSingletonOccurrences(unittest.TestCase):
    def test_no_duplicates(self):
        # used to sweep the same indices several times until target_count was reached, duplicating records
        preds = [P("A", 1), P("R", 2)]
        tff.setup([0, 1, 2], ["a", "b"], preds, 1, 2, 1, 3, None, [])
        m = model({preds[0]: {(0,)}, preds[1]: {(0, 1), (2, 2)}})
        indices = [i for i in range(tff.S[3][0]) if tff.form_le(i, 0, []).check_closed(m)][:30]
        records, _ = fu2.collect_singleton_occurrences(indices, m, [0, 1, 2], target_count=10 ** 6)
        keys = [(r["idx"], r["char_idx"]) for r in records]
        self.assertGreater(len(keys), 0)
        self.assertEqual(len(keys), len(set(keys)))
        for r in records:
            self.assertEqual(r["formula_str"][r["char_idx"]], r["orig_var"])
        limited, _ = fu2.collect_singleton_occurrences(indices, m, [0, 1, 2], target_count=3)
        self.assertEqual(limited, records[:3])


if __name__ == "__main__":
    unittest.main()
