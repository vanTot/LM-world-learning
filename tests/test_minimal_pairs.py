import itertools
import unittest

import numpy as np
import torch

import training as tr
from common import build_vocab, tokenize, BOS_TOKEN, EOS_TOKEN, MASK_TOKEN, PAD_TOKEN
from minimal_pairs import auc, log_probs, own_advantage, assignment_test

STRINGS = ["∃aAa", "¬∃a∧Aa¬Ba", "∃a∃b∧AaBb"]


def tiny_model(arch, seed=0):
    # (params, state dict, vocab) of a small randomly initialized model
    # (tr.arch: read by EncoderTransformer; reset to "bert" afterwards)
    vocab = build_vocab("fol", False, "char", ["A", "B", "a", "b"], arch=arch, notation="polish")
    params = {"hidden": 16, "heads": 2, "layers": 2, "arch": arch, "cls": False, "tokenization": "char",
              "notation": "polish"}
    tr.vocab_size, tr.max_len = len(vocab), 16
    tr.hidden, tr.heads, tr.layers, tr.arch, tr.cls = 16, 2, 2, arch, False
    tr.pad_id = vocab.index(PAD_TOKEN)
    torch.manual_seed(seed)
    try:
        return params, tr.EncoderTransformer().state_dict(), vocab
    finally:
        tr.arch = "bert"


def run(model, ids):
    _, logits = model(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long))
    return torch.log_softmax(logits[0].double(), -1)


class TestMinimalPairs(unittest.TestCase):
    def test_auc(self):
        rng = np.random.default_rng(0)
        scores = rng.integers(0, 4, 30).astype(float)  # (with ties)
        labels = rng.random(30) < 0.4
        pairs = [(p, n) for p in scores[labels] for n in scores[~labels]]
        expected = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p, n in pairs])
        self.assertAlmostEqual(auc(scores, labels), expected)
        self.assertTrue(np.isnan(auc(scores, np.ones(30, dtype=bool))))

    def test_gpt_log_probs(self):
        # each token predicted from its prefix alone (no padding, no later tokens)
        params, sd, vocab = tiny_model("gpt")
        got = log_probs(params, sd, vocab, STRINGS, "cpu")
        model = tr.EncoderTransformer()
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            for s, g in zip(STRINGS, got):
                ids = [vocab.index(t) for t in [BOS_TOKEN] + tokenize(s, "char") + [EOS_TOKEN]]
                expected = sum(run(model, ids[:t])[-1, ids[t]].item() for t in range(1, len(ids)))
                self.assertAlmostEqual(g, expected, places=4)

    def test_bert_pseudo_log_likelihood(self):
        # each token masked in turn, in its formula alone (no padding)
        params, sd, vocab = tiny_model("bert")
        got = log_probs(params, sd, vocab, STRINGS, "cpu")
        model = tr.EncoderTransformer()
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            for s, g in zip(STRINGS, got):
                ids = [vocab.index(t) for t in tokenize(s, "char")]
                expected = 0.0
                for t in range(len(ids)):
                    masked = list(ids)
                    masked[t] = vocab.index(MASK_TOKEN)
                    expected += run(model, masked)[t, ids[t]].item()
                self.assertAlmostEqual(g, expected, places=4)

    def test_electra_scores(self):
        # sum over the tokens of log(1 - P(replaced)), each formula alone (no padding)
        params, sd, vocab = tiny_model("electra")
        self.assertEqual(sd["mlm_head.weight"].shape[0], 1)
        got = log_probs(params, sd, vocab, STRINGS, "cpu")
        model = tr.EncoderTransformer()
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            for s, g in zip(STRINGS, got):
                ids = [vocab.index(t) for t in tokenize(s, "char")]
                _, logits = model(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long))
                expected = torch.nn.functional.logsigmoid(-logits[0, :, 0].double()).sum().item()
                self.assertAlmostEqual(g, expected, places=4)

    def test_advantage_and_assignments(self):
        # each model's Δ predicts its own world: positive advantage, the true assignment is the best one
        rng = np.random.default_rng(0)
        truths = {w: rng.random(200) < 0.5 for w in "xyz"}
        deltas = {m: truths[w] + rng.normal(0, 0.5, 200) for m, w in zip("XYZ", "xyz")}
        own = dict(zip("XYZ", "xyz"))
        self.assertGreater(own_advantage(deltas, truths, own), 0.3)
        p, n = assignment_test(deltas, truths, own)
        self.assertEqual(n, len(list(itertools.permutations("xyz"))))
        self.assertAlmostEqual(p, 1 / n)
        # a constant offset per model or per world doesn't matter (AUC)
        shifted = {m: d + 5 * i for i, (m, d) in enumerate(deltas.items())}
        self.assertAlmostEqual(own_advantage(shifted, truths, own), own_advantage(deltas, truths, own))


if __name__ == "__main__":
    unittest.main()
