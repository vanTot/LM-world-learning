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
class TestArchitectures(unittest.TestCase):
    def setUp(self):
        import training as tr
        import tf_generation as tfg
        from common import build_vocab
        self.tr = tr
        tfg.setup(4, 3, {"a", "c"}, [])
        tr.tfg, tr.tokenization, tr.cls = tfg, "char", False
        self.vocab = build_vocab("pl", False, "char", tfg.letters, arch="gpt")
        tr.tok_to_id = {t: i for i, t in enumerate(self.vocab)}
        tr.vocab_size, tr.hidden, tr.heads, tr.layers, tr.max_len, tr.pad_id = len(self.vocab), 16, 2, 2, 30, 0

    def tearDown(self):
        self.tr.arch = "bert"

    def test_encode_gpt(self):
        tr = self.tr
        tr.arch = "gpt"
        ids, mask = tr.encode(0, 12)
        s = str(tr.tfg.true_le(0))
        self.assertEqual([self.vocab[i] for i in ids[:len(s) + 2]], ["[BOS]"] + list(s) + ["[EOS]"])
        self.assertEqual(sum(mask), len(s) + 2)
        self.assertTrue(all(i == 0 for i in ids[len(s) + 2:]))

    def test_next_token_labels(self):
        ids = torch.tensor([[1, 7, 8, 2, 0, 0], [1, 9, 2, 0, 0, 0]])
        mask = (ids != 0).long()
        labels = self.tr.next_token_labels(ids, mask)
        I = self.tr.IGNORE_INDEX
        self.assertEqual(labels.tolist(), [[7, 8, 2, I, I, I], [9, 2, I, I, I, I]])

    def hidden_states(self, arch, ids):
        tr = self.tr
        tr.arch = arch
        torch.manual_seed(0)
        model = tr.EncoderTransformer().eval()
        with torch.no_grad():
            return model(ids, torch.ones_like(ids))[0]

    def test_causality(self):
        a = torch.tensor([[1, 5, 6, 7, 8, 9, 2]])
        b = a.clone()
        b[0, 4] = 10  # change the token at position 4
        for arch, causal in (("gpt", True), ("bert", False), ("electra", False)):
            ha, hb = self.hidden_states(arch, a), self.hidden_states(arch, b)
            self.assertEqual(torch.allclose(ha[0, :4], hb[0, :4]), causal, arch)  # earlier positions
            self.assertFalse(torch.allclose(ha[0, 4:], hb[0, 4:]), arch)  # this and later positions

    def test_gpt_train_step(self):
        tr = self.tr
        tr.arch = "gpt"
        torch.manual_seed(0)
        tr.model = tr.EncoderTransformer()
        tr.optimizer = torch.optim.AdamW(tr.model.parameters(), lr=3e-3)
        tr.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tr.IGNORE_INDEX)
        batch = [tr.encode(i, 30) for i in range(0, 40, 3)]
        ids, mask = torch.tensor([b[0] for b in batch]), torch.tensor([b[1] for b in batch])
        losses = [tr.train_step(ids, mask) for _ in range(30)]
        self.assertTrue(all(l == l for l in losses))  # no NaN
        self.assertLess(losses[-1], losses[0] / 2)


@unittest.skipIf(torch is None, "torch not installed")
class TestElectra(unittest.TestCase):
    def setUp(self):
        import training as tr
        import tf_generation as tfg
        from common import build_vocab
        self.tr = tr
        tfg.setup(4, 3, {"a", "c"}, [])
        self.vocab = build_vocab("pl", False, "char", tfg.letters, arch="electra")
        tr.tfg, tr.tokenization, tr.cls, tr.arch = tfg, "char", False, "electra"
        tr.tok_to_id = {t: i for i, t in enumerate(self.vocab)}
        tr.vocab_size, tr.hidden, tr.heads, tr.layers, tr.max_len = len(self.vocab), 16, 2, 2, 30
        tr.pad_id, tr.mask_id = self.vocab.index("[PAD]"), self.vocab.index("[MASK]")
        tr.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tr.IGNORE_INDEX)
        tr.disc_weight, tr.mlm_prob = 50.0, 0.3
        batch = [tr.encode(i, 30) for i in range(0, 40, 3)]
        self.ids, self.mask = torch.tensor([b[0] for b in batch]), torch.tensor([b[1] for b in batch])

    def tearDown(self):
        self.tr.arch, self.tr.mlm_prob, self.tr.generator = "bert", self.tr.DEFAULT_MLM_PROB, None

    def test_replacements_and_labels(self):
        # a generator that prefers the special tokens, then the letter "a": the masked tokens become "a" (special
        # tokens are never sampled), and exactly the changed tokens are labeled as replaced
        tr = self.tr
        a = tr.tok_to_id["a"]
        seen = {}

        class Generator(torch.nn.Module):
            def forward(self, ids, mask):
                logits = torch.full(ids.shape + (tr.vocab_size,), -50.0)
                logits[..., [tr.pad_id, tr.mask_id]] = 50.0
                logits[..., a] = 0.0
                return None, logits

        class Discriminator(torch.nn.Module):
            def forward(self, ids, mask):
                seen["input"] = ids.clone()
                return None, torch.zeros(ids.shape + (1,))

        tr.generator, tr.model = Generator(), Discriminator()
        torch.manual_seed(0)
        masked, labels = tr.mask_tokens(self.ids, self.mask)
        _, disc_loss = tr.electra_losses(self.ids, self.mask, masked, labels)
        is_masked = labels != tr.IGNORE_INDEX
        expected = torch.where(is_masked, torch.full_like(self.ids, a), self.ids)
        self.assertTrue(torch.equal(seen["input"], expected))
        self.assertTrue(is_masked.any() and (is_masked & (self.ids == a)).any())  # (some sampled tokens are original)
        # with zero logits, the loss is log 2 whatever the labels: check the labels with logits of the right sign
        replaced = (expected != self.ids) & self.mask.bool()
        tr.model = type("D", (torch.nn.Module,), {"forward": lambda self_, ids, mask:
                                                   (None, (replaced.float() * 2 - 1).unsqueeze(-1) * 30)})()
        _, disc_loss = tr.electra_losses(self.ids, self.mask, masked, labels)
        self.assertLess(disc_loss.item(), 1e-6)

    def test_train_step(self):
        tr = self.tr
        torch.manual_seed(0)
        tr.model = tr.EncoderTransformer()
        tr.generator = tr.EncoderTransformer(hidden_size=8, out_size=tr.vocab_size)
        self.assertEqual(tr.model.mlm_head.out_features, 1)  # (the discriminator's head)
        self.assertEqual(tr.generator.tok_emb.embedding_dim, 8)
        tr.optimizer = torch.optim.AdamW(list(tr.model.parameters()) + list(tr.generator.parameters()), lr=3e-3)
        losses = [tr.train_step(self.ids, self.mask) for _ in range(150)]
        self.assertTrue(all(l == l for l in losses if l is not None))  # no NaN
        # (noisy: new masks and replacements at each step)
        first, last = [l for l in losses[:20] if l is not None], [l for l in losses[-20:] if l is not None]
        self.assertLess(sum(last) / len(last), 0.7 * sum(first) / len(first))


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
        d = dict(zip(MODEL_PARAM_KEYS, values + ("gpt", "polish")), args={"seed": 3})
        self.assertEqual(normalize_model_params(d), d)
        no_arch = {k: v for k, v in d.items() if k not in ("arch", "notation")}  # saved before they existed
        self.assertEqual(normalize_model_params(no_arch)["arch"], "bert")
        self.assertEqual(normalize_model_params(no_arch)["notation"], "infix")
        self.assertNotIn("arch", no_arch)  # not modified in place
        self.assertEqual(normalize_model_params(values),
                         dict(zip(MODEL_PARAM_KEYS, values + ("bert", "infix"))))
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
