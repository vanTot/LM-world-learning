import random
import unittest

import tf_generation as tfg
import tf_generation_fol as tff
from classes_fol import P
from common import render, formula_string, position_map, symbols, build_vocab


def parse_polish(s, arities):
    # parses a Polish-notation string (arities: predicate name -> arity; None for PL) into the infix string
    def parse(i):
        c = s[i]
        if c == "¬":
            body, j = parse(i + 1)
            return f"(¬{body})", j
        if c == "∧":
            left, j = parse(i + 1)
            right, k = parse(j)
            return f"({left}∧{right})", k
        if c == "∃":
            body, j = parse(i + 2)
            return f"(∃{s[i + 1]}{body})", j
        if arities is None:  # propositional letter
            return c, i + 1
        n = arities[c]
        return f"{c}({','.join(s[i + 1:i + 1 + n])})", i + 1 + n
    out, end = parse(0)
    assert end == len(s), s
    return out


class TestNotation(unittest.TestCase):
    def pl_formulas(self):
        tfg.setup(3, 4, {"a", "b"}, [])
        return ([tfg.true_le(i) for i in range(0, tfg.Ts[4], 5)] +
                [tfg.false_le(i) for i in range(0, tfg.Fs[4], 101)])

    def fol_formulas(self, preds):
        tff.setup([0, 1], ["a", "b"], preds, 0, 2, 1, 4, None, [])
        return [tff.form_le(i, 0, []) for i in range(0, tff.S[4][0], 3)]

    PREDS = [P("A", 0), P("B", 1), P("C", 2)]

    def test_infix_is_str(self):
        for f in self.pl_formulas() + self.fol_formulas(self.PREDS):
            self.assertEqual(formula_string(f, "infix"), str(f))
            self.assertEqual("".join(c for c, _ in render(f, "infix")), str(f))  # (including "A()")

    def test_examples(self):
        from classes import PLetter, Neg as PNeg, Conj as PConj
        from classes_fol import V, PredApp, Neg, Ex, Conj
        self.assertEqual(formula_string(PConj(PLetter("a"), PNeg(PLetter("b"))), "polish"), "∧a¬b")
        A, B, a, b = P("A", 1), P("B", 2), V("a"), V("b")
        f = Ex(a, Conj(PredApp(A, [a]), Neg(PredApp(B, [a, b]))))
        self.assertEqual(str(f), "(∃a(A(a)∧(¬B(a,b))))")
        self.assertEqual(formula_string(f, "polish"), "∃a∧Aa¬Bab")

    def test_polish_is_unambiguous(self):
        # the Polish strings parse back to the formulas (so distinct formulas have distinct strings)
        for f in self.pl_formulas():
            self.assertEqual(parse_polish(formula_string(f, "polish"), None), str(f))
        arities = {p._name: p.arity for p in self.PREDS}
        fs = self.fol_formulas(self.PREDS)
        for f in fs:
            self.assertEqual(parse_polish(formula_string(f, "polish"), arities), str(f))
        self.assertEqual(len({formula_string(f, "polish") for f in fs}), len(fs))

    def test_position_map(self):
        for f in self.pl_formulas() + self.fol_formulas(self.PREDS):
            inf, pol = str(f), formula_string(f, "polish")
            m = position_map(f, "infix", "polish")
            self.assertEqual(sorted(m.values()), list(range(len(pol))))  # every Polish character, once
            self.assertEqual(set(m), {i for i, c in enumerate(inf) if c not in "(),"})
            for i, j in m.items():
                self.assertEqual(inf[i], pol[j])
            back = position_map(f, "polish", "infix")
            self.assertEqual({j: i for i, j in m.items()}, back)

    def test_position_map_identifies_occurrences(self):
        # the same variable occurring several times: each occurrence is mapped to its own position
        from classes_fol import V, PredApp, Ex, Conj
        B, a = P("B", 2), V("a")
        f = Ex(a, Conj(PredApp(B, [a, a]), PredApp(B, [a, a])))  # (∃a(B(a,a)∧B(a,a)))  /  ∃a∧BaaBaa
        m = position_map(f, "infix", "polish")
        self.assertEqual([m[i] for i, c in enumerate(str(f)) if c == "a"], [1, 4, 5, 7, 8])

    def test_symbols(self):
        self.assertEqual(symbols("pl", "polish"), ["∧", "¬"])
        self.assertEqual(symbols("fol", "polish"), ["∃", "∧", "¬"])
        chars = {c for f in self.pl_formulas() for c in formula_string(f, "polish")}
        self.assertEqual(chars, set(symbols("pl", "polish")) | set(tfg.letters))
        chars = {c for f in self.fol_formulas(self.PREDS) for c in formula_string(f, "polish")}
        self.assertEqual(chars, set(symbols("fol", "polish")) | {"A", "B", "C", "a", "b"})

    def test_build_vocab(self):
        letters = ["a", "b"]
        self.assertEqual(build_vocab("pl", False, "char", letters, notation="polish"),
                         ["[PAD]", "[MASK]", "∧", "¬", "a", "b"])
        self.assertEqual(build_vocab("pl", False, "char", letters), build_vocab("pl", False, "char", letters,
                                                                                 notation="infix"))
        with self.assertRaises(ValueError):
            build_vocab("pl", False, "char", letters, notation="lisp")


try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class TestEncodePolish(unittest.TestCase):
    def test_encode(self):
        import training as tr
        tfg.setup(4, 3, {"a", "c"}, [])
        try:
            tr.tfg, tr.tokenization, tr.cls, tr.arch, tr.notation = tfg, "char", False, "bert", "polish"
            vocab = build_vocab("pl", False, "char", tfg.letters, notation="polish")
            tr.tok_to_id = {t: i for i, t in enumerate(vocab)}
            for i in range(tfg.Ts[1], tfg.Ts[3], 41):
                s = formula_string(tfg.true_le(i), "polish")
                ids, mask = tr.encode(i, 20)
                self.assertEqual([vocab[j] for j in ids[:len(s)]], list(s))
                self.assertEqual(sum(mask), len(s))
                self.assertEqual(tr.seq_len(tr.formula_text(i)), len(s))
        finally:
            tr.notation = "infix"


if __name__ == "__main__":
    unittest.main()
