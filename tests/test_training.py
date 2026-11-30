import pickle
import tempfile
import unittest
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
                       + [x + tr.BIGRAM2_FILLER for x in alphabet],
        }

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
class TestPlotHelpers(unittest.TestCase):
    def test_model_params_formats(self):
        from common import normalize_model_params, MODEL_PARAM_KEYS
        values = ("ds", False, 128, 10, 128, 4, 2, False, "bigram2", "fol")
        d = dict(zip(MODEL_PARAM_KEYS, values), args={"seed": 3})
        self.assertIs(normalize_model_params(d), d)
        self.assertEqual(normalize_model_params(values), dict(zip(MODEL_PARAM_KEYS, values)))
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
