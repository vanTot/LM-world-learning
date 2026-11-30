import pickle
import tempfile
import unittest

from common import BIGRAM2_FILLER
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:  # these tests need the training environment
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class TestTraining(unittest.TestCase):
    def setUp(self):
        import training as tr
        import tf_generation as tfg
        self.tr = tr
        tfg.setup(4, 3, {"a", "c"}, [])
        tr.tfg = tfg
        alphabet = ["∧", "¬", "(", ")"] + tfg.letters
        tr.cls = False
        self.vocabs = {
            "char": ["[PAD]", "[MASK]"] + alphabet,
            "bigram": ["[PAD]", "[MASK]"] + [x + y for x in alphabet for y in alphabet],
            "bigram2": ["[PAD]", "[MASK]"] + [x + y for x in alphabet for y in alphabet]
                       + [x + BIGRAM2_FILLER for x in alphabet],
        }

    def test_build_vocab(self):
        from common import build_vocab
        for tokenization, vocab in self.vocabs.items():
            self.assertEqual(build_vocab("pl", False, tokenization, self.tr.tfg.letters), vocab)
            self.assertEqual(build_vocab("pl", True, tokenization, self.tr.tfg.letters), ["[CLS]"] + vocab)

    def test_build_vocab_gpt(self):
        from common import build_vocab
        letters = self.tr.tfg.letters
        for tokenization, vocab in self.vocabs.items():
            gpt = build_vocab("pl", False, tokenization, letters, arch="gpt")
            self.assertEqual(gpt, ["[PAD]", "[BOS]", "[EOS]"] + vocab[2:])  # same tokens after the special ones
        with self.assertRaises(ValueError):
            build_vocab("pl", True, "char", letters, arch="gpt")

    def test_encode_matches_seq_len(self):
        tr = self.tr
        for tokenization, vocab in self.vocabs.items():
            tr.tokenization = tokenization
            tr.tok_to_id = {t: i for i, t in enumerate(vocab)}
            for i in range(tr.tfg.Ts[2], tr.tfg.Ts[3], 37):
                s = str(tr.tfg.true_le(i))
                ids, mask = tr.encode(i, 60)
                self.assertEqual(sum(mask), tr.seq_len(s), (tokenization, s))
                self.assertEqual(len(ids), 60)

    def test_no_masked_token_batch_is_skipped(self):
        tr = self.tr
        tr.mask_id = 1

        def fail(*args):
            raise AssertionError("model should not be called on a batch without masked tokens")
        tr.model = fail
        ids = torch.zeros((2, 5), dtype=torch.long)
        self.assertIsNone(tr.train_step(ids, torch.zeros((2, 5), dtype=torch.long)))


@unittest.skipIf(torch is None, "torch not installed")
class TestMasking(unittest.TestCase):
    def test_mlm_prob(self):
        import training as tr
        tr.cls, tr.mask_id = False, 1
        ids, mask = torch.full((200, 50), 5), torch.ones((200, 50), dtype=torch.long)
        try:
            for p in (0.15, 0.5):
                tr.mlm_prob = p
                torch.manual_seed(0)
                masked, labels = tr.mask_tokens(ids, mask)
                rate = (labels != tr.IGNORE_INDEX).float().mean().item()
                self.assertAlmostEqual(rate, p, delta=0.02)
                self.assertTrue(((masked == 1) == (labels != tr.IGNORE_INDEX)).all())
        finally:
            tr.mlm_prob = tr.DEFAULT_MLM_PROB


class TestFormulaSymbols(unittest.TestCase):
    # the symbol lists of the vocabulary must cover the characters produced by the formulas' __str__ methods
    def test_pl(self):
        import tf_generation as tfg
        from common import PL_SYMBOLS
        tfg.setup(3, 4, {"a"}, [])
        chars = {c for i in range(0, tfg.Ts[4], 3) for c in str(tfg.true_le(i))}
        chars |= {c for i in range(0, tfg.Fs[4], 97) for c in str(tfg.false_le(i))}
        self.assertEqual(chars, set(PL_SYMBOLS) | set(tfg.letters))

    def test_fol(self):
        import tf_generation_fol as tff
        from classes_fol import P
        from common import FOL_SYMBOLS
        tff.setup([0, 1], ["a", "b"], [P("A", 1), P("B", 2)], 1, 2, 1, 4, None, [])
        chars = {c for i in range(0, tff.S[4][0], 7) for c in str(tff.form_le(i, 0, []))}
        self.assertEqual(chars, set(FOL_SYMBOLS) | {"A", "B", "a", "b"})

    def test_tokenize(self):
        from common import tokenize
        self.assertEqual(tokenize("(¬a)", "char"), ["(", "¬", "a", ")"])
        self.assertEqual(tokenize("(¬a)", "bigram"), ["(¬", "¬a", "a)"])
        self.assertEqual(tokenize("(¬ab)", "bigram2"), ["(¬", "ab", ")" + BIGRAM2_FILLER])


class TestAlphabets(unittest.TestCase):
    def test_alphabets(self):
        from common import pl_letters, fol_variables, fol_predicates, vocab_letters
        self.assertEqual(pl_letters(3), ["a", "b", "c"])
        self.assertEqual(fol_predicates(2) + fol_variables(1), ["A", "B", "a"])
        self.assertEqual(vocab_letters("fol", number_pr=2, number_vr=1), ["A", "B", "a"])
        self.assertEqual(len(pl_letters(26)), 26)
        for f in (pl_letters, fol_variables, fol_predicates):
            with self.assertRaises(ValueError):  # used to silently return only 26 names
                f(27)


@unittest.skipIf(torch is None, "torch not installed")
class TestPlotHelpers(unittest.TestCase):
    def test_model_params_formats(self):
        from common import normalize_model_params, MODEL_PARAM_KEYS
        values = ("ds", False, 128, 10, 128, 4, 2, False, "bigram2", "fol")
        d = dict(zip(MODEL_PARAM_KEYS, values + ("gpt",)), args={"seed": 3})
        self.assertEqual(normalize_model_params(d), d)
        no_arch = {k: v for k, v in d.items() if k != "arch"}  # saved before `arch` existed
        self.assertEqual(normalize_model_params(no_arch)["arch"], "bert")
        self.assertNotIn("arch", no_arch)  # not modified in place
        self.assertEqual(normalize_model_params(values), dict(zip(MODEL_PARAM_KEYS, values + ("bert",))))
        legacy9 = normalize_model_params(values[:9])
        self.assertEqual((legacy9["tokenization"], legacy9["logic"]), ("bigram2", "pl"))
        legacy8 = normalize_model_params(values[:8])
        self.assertEqual((legacy8["tokenization"], legacy8["logic"], legacy8["layers"]), ("bigram", "pl", 2))

    def test_best_checkpoint(self):
        from plot_preds_fol import find_checkpoint
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for e in range(1, 8):
                (d / f"epoch_{e}.pt").touch()
            self.assertEqual(find_checkpoint(d, "best").name, "epoch_7.pt")  # legacy fallback
            with open(d / "history.pkl", "wb") as f:
                pickle.dump({"history": [], "best_epoch": 2, "best_dev_loss": 0.1}, f)
            self.assertEqual(find_checkpoint(d, "best").name, "epoch_2.pt")
            self.assertEqual(find_checkpoint(d, "5").name, "epoch_5.pt")


if __name__ == "__main__":
    unittest.main()
