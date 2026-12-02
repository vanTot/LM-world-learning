# Do language models trained on the true sentences of a world know that world? Minimal pairs: for a closed formula
# φ, exactly one of φ and ¬φ is true in any world; a model that knows its world should give the true one the higher
# probability.
#
# Score of a model for φ:  Δ(φ) = log p(φ) - log p(¬φ)
#   - GPT-style models: the log-probability of the formula (each token given the previous ones, including [EOS]);
#   - BERT-style models: the pseudo-log-likelihood (each token masked in turn, given all the others);
#   - ELECTRA-style models: the log-probability, according to the discriminator, that no token was replaced
#     (sum over the tokens of log(1 - P(replaced))).
# φ and ¬φ have different lengths, so Δ has an offset that depends on the model and not on the world; the main
# measure is therefore the AUC of Δ as a predictor of the truth of φ in a world (insensitive to a constant offset):
# 0.5 = no knowledge of that world, 1 = Δ separates perfectly the φ true in it from the φ false in it. The raw
# accuracy (the true formula of the pair is the more probable) is also reported.
#
# The models must have been trained on datasets sharing their language (generated with tf_generation_fol.py
# --worlds_from ... --world k), so that all of them can be scored on the same pairs, against each world: the
# AUC of model j against world i forms a grid whose diagonal (each model against its own world) should beat the
# rest. The formulas φ are drawn with a depth uniform in [min_depth, max_depth] (max_depth defaults to the maximum
# depth of the datasets minus 1, so that ¬φ is in the training distribution); a φ is excluded if φ or ¬φ is in the
# training set of one of the models, and (by default) if it has the same truth value in all the worlds of the
# models (it could not tell them apart). Significance: a permutation test over the assignments of the worlds to the
# models (the differences between models matter more than the sampling of the formulas). Controls: the untrained
# models (same architecture, initialization of the model before training).
import argparse
import itertools
import json
import math
import pickle
import random

import numpy as np
import torch
from scipy.stats import rankdata

import training as tr
import tf_generation_fol as tfg
from classes_fol import Model, InterpretationFunc, Neg
from common import (DATASET_DIR, PROBE_RESULTS_DIR, tokenize, special_tokens, formula_string, BOS_TOKEN, EOS_TOKEN,
                    CLS_TOKEN, PAD_TOKEN)
from individuals_from_embeddings import load_model, set_model_globals, untrained_state_dict, setup_dataset
from unary_worlds import load_dataset_worlds

# dataset parameters that must be identical for the formula indices to denote the same formulas in all the datasets
SHARED_PARAMS = ("domain", "variables", "predicates")


# ---------------------------------------------------------------- scores
def auc(scores, labels):
    # area under the ROC curve of `scores` as a predictor of the boolean `labels` (ties count 1/2; NaN if a class
    # is empty)
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def encode_string(s, length):
    # (token ids, attention mask) of the formula string `s`, with the special tokens of the model, padded to `length`
    ids = [tr.tok_to_id[t] for t in tokenize(s, tr.tokenization)]
    if tr.arch == "gpt":
        ids = [tr.tok_to_id[BOS_TOKEN]] + ids + [tr.tok_to_id[EOS_TOKEN]]
    elif tr.cls:
        ids = [tr.tok_to_id[CLS_TOKEN]] + ids
    n = len(ids)
    return ids + [tr.pad_id] * (length - n), [1] * n + [0] * (length - n)


def log_probs(params, state_dict, vocab, strings, device, batch_size=512):
    # the log-probability (GPT-style), pseudo-log-likelihood (BERT-style) or log-probability that no token was
    # replaced (ELECTRA-style) of each formula string, for a model
    set_model_globals(params, state_dict, vocab)
    length = max(len(tokenize(s, tr.tokenization)) for s in strings) + len(special_tokens(tr.arch, tr.cls))
    if length > tr.max_len:
        raise ValueError(f"Formulas of {length} tokens are longer than the maximum length of the model ({tr.max_len}).")
    enc = [encode_string(s, length) for s in strings]
    ids, att = torch.tensor([e[0] for e in enc]), torch.tensor([e[1] for e in enc])
    model = tr.EncoderTransformer()
    model.load_state_dict(state_dict)
    model.to(device).eval()
    out = torch.zeros(len(strings), dtype=torch.float64)
    with torch.no_grad():
        if tr.arch == "gpt":
            labels = tr.next_token_labels(ids, att)
            for b in range(0, len(ids), batch_size):
                _, logits = model(ids[b:b + batch_size].to(device), att[b:b + batch_size].to(device))
                lab = labels[b:b + batch_size].to(device)
                lp = torch.log_softmax(logits.double(), -1)
                keep = lab != tr.IGNORE_INDEX
                tok = lp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                out[b:b + batch_size] = (tok * keep).sum(1).cpu()
        elif tr.arch == "electra":
            judged = att.bool()
            if tr.cls:
                judged[:, 0] = False
            for b in range(0, len(ids), batch_size):
                _, logits = model(ids[b:b + batch_size].to(device), att[b:b + batch_size].to(device))
                original = torch.nn.functional.logsigmoid(-logits.squeeze(-1).double())  # log(1 - P(replaced))
                out[b:b + batch_size] = (original * judged[b:b + batch_size].to(device)).sum(1).cpu()
        else:
            # one row per (formula, position): the formula with that position masked
            first = 1 if tr.cls else 0
            rows = [(f, t) for f in range(len(strings)) for t in range(first, int(att[f].sum()))]
            for b in range(0, len(rows), batch_size):
                chunk = rows[b:b + batch_size]
                f_idx = torch.tensor([f for f, _ in chunk])
                t_idx = torch.tensor([t for _, t in chunk])
                inputs = ids[f_idx].clone()
                targets = inputs[torch.arange(len(chunk)), t_idx].clone()
                inputs[torch.arange(len(chunk)), t_idx] = tr.mask_id
                _, logits = model(inputs.to(device), att[f_idx].to(device))
                lp = torch.log_softmax(logits[torch.arange(len(chunk)), t_idx.to(device)].double(), -1)
                tok = lp.gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1).cpu()
                out.index_add_(0, f_idx, tok)
    return out.numpy()


def pair_scores(params, state_dict, vocab, formulas, device):
    # Δ(φ) = log p(φ) - log p(¬φ) for each formula φ (in the notation of the model)
    pos = [formula_string(phi, params["notation"]) for phi in formulas]
    neg = [formula_string(Neg(phi), params["notation"]) for phi in formulas]
    lp = log_probs(params, state_dict, vocab, pos + neg, device)
    return lp[:len(pos)] - lp[len(pos):]


def grid(deltas, truths):
    # {model: {world: {"auc", "accuracy"}}}: Δ of each model against the truth values in each world
    return {m: {w: {"auc": auc(d, truths[w]),
                    "accuracy": float(np.mean((d > 0) == truths[w]))}
                for w in truths}
            for m, d in deltas.items()}


def own_advantage(deltas, truths, own, rng=None):
    # mean over models of (AUC against its own world - mean AUC against the other worlds); with `rng`, computed on
    # a bootstrap resample of the formulas
    n = len(next(iter(truths.values())))
    sel = rng.integers(0, n, n) if rng is not None else np.arange(n)
    adv = []
    for m, d in deltas.items():
        others = [w for w in truths if w != own[m]]
        if not others:
            continue
        a = {w: auc(d[sel], truths[w][sel]) for w in truths}
        adv.append(a[own[m]] - np.mean([a[w] for w in others]))
    return float(np.mean(adv)) if adv else float("nan")


def assignment_test(deltas, truths, own, max_perm=10_000, seed=0):
    # p-value of the own-world advantage when the worlds are randomly reassigned to the models (all the
    # permutations of the own worlds if there are at most max_perm of them, else max_perm random ones, plus the
    # true assignment): it accounts for the differences between models, which a resampling of the formulas ignores
    names = list(deltas)
    labels = [own[m] for m in names]
    observed = own_advantage(deltas, truths, own)
    if math.factorial(len(names)) <= max_perm:
        perms = list(itertools.permutations(labels))
    else:
        rng = np.random.default_rng(seed)
        perms = [tuple(labels)] + [tuple(rng.permutation(labels)) for _ in range(max_perm)]
    stats = [own_advantage(deltas, truths, dict(zip(names, perm))) for perm in perms]
    return float(np.mean([s >= observed - 1e-12 for s in stats])), len(perms)


# ---------------------------------------------------------------- formulas
def world_model(world, domain):
    return Model(set(domain), InterpretationFunc(set(), {pred: set(tuples) for pred, tuples in world}))


def draw_pairs(n_pairs, min_depth, max_depth, worlds, domain, excluded, contingent, seed, max_attempts=1_000_000):
    # Returns (indices, formulas, truths) for n_pairs formulas φ (see the header); truths: {world: bool array}
    random.seed(seed)
    models = {w: world_model(world, domain) for w, world in worlds.items()}
    sampler = tfg.DepthSampler(min_depth, max_depth)
    indices, formulas, truths = [], [], {w: [] for w in worlds}
    attempts = 0
    while len(indices) < n_pairs:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Only {len(indices)} formulas found after {max_attempts} attempts.")
        idx = sampler.draw()
        phi = tfg.form_le(idx, 0, [])
        if formula_string(phi, "polish") in excluded or formula_string(Neg(phi), "polish") in excluded:
            continue
        values = {w: phi.check_closed(m) for w, m in models.items()}
        if contingent and len(set(values.values())) < 2:
            continue
        indices.append(idx)
        formulas.append(phi)
        for w, val in values.items():
            truths[w].append(val)
    return indices, formulas, {w: np.array(v) for w, v in truths.items()}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Minimal pairs φ / ¬φ: do the models know their world?")
    ap.add_argument("--models", nargs="+", required=True, help="model folders (in model/)")
    ap.add_argument("--epoch", default="best")
    ap.add_argument("--n_pairs", type=int, default=2000)
    ap.add_argument("--min_depth", type=int, default=2, help="minimum depth of φ")
    ap.add_argument("--max_depth", type=int, default=None,
                    help="maximum depth of φ (default: maximum depth of the datasets - 1)")
    ap.add_argument("--all_formulas", action="store_true",
                    help="keep the φ that have the same truth value in all the worlds of the models")
    ap.add_argument("--untrained", action="store_true", help="also score the untrained models")
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples for the advantage interval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=None, help="default: probe_results/minimal_pairs_<first model>.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = {name: load_model(name, args.epoch) for name in args.models}
    own = {name: m[0]["dataset_folder"] for name, m in models.items()}
    datasets = list(dict.fromkeys(own.values()))
    ds_params, worlds, excluded = {}, {}, set()
    for ds in datasets:
        ds_params[ds], ds_worlds = load_dataset_worlds(DATASET_DIR / ds)
        worlds[ds] = ds_worlds[0]
    ref = ds_params[datasets[0]]
    for ds in datasets[1:]:
        for key in SHARED_PARAMS:
            if ds_params[ds][key] != ref[key]:
                raise ValueError(f"The datasets {datasets[0]} and {ds} have different {key}.")
    if len(datasets) < 2 and not args.all_formulas:
        ap.error("the models were trained on a single world, so no formula can have different truth values in their "
                 "worlds: use --all_formulas")
    max_depth = args.max_depth if args.max_depth is not None else min(p["max_depth"] for p in ds_params.values()) - 1
    if not 2 <= args.min_depth <= max_depth:
        raise ValueError(f"Invalid depths: [{args.min_depth}, {max_depth}].")
    # (the tables must cover the training formulas, to exclude them, and ¬φ)
    setup_dataset(dict(ref, max_depth=max(max(p["max_depth"] for p in ds_params.values()), max_depth + 1)),
                  worlds[datasets[0]])
    for ds in datasets:
        with open(DATASET_DIR / ds / "train.pkl", "rb") as f:
            excluded |= {formula_string(tfg.form_le(i, 0, []), "polish") for i in pickle.load(f)}

    indices, formulas, truths = draw_pairs(args.n_pairs, args.min_depth, max_depth, worlds, ref["domain"], excluded,
                                           not args.all_formulas, args.seed)
    print(f"{len(formulas)} formulas φ of depth {args.min_depth}-{max_depth} "
          f"({'all' if args.all_formulas else 'not the same truth value in all the worlds'})")
    for w in truths:
        print(f"  true in {w}: {truths[w].mean():.2f}")

    deltas = {name: pair_scores(p, sd, voc, formulas, device) for name, (p, sd, voc, _) in models.items()}
    results = {"models": {name: {"dataset": own[name], "checkpoint": str(m[3])} for name, m in models.items()},
               "worlds": datasets, "n_pairs": len(formulas), "min_depth": args.min_depth, "max_depth": max_depth,
               "contingent_only": not args.all_formulas,
               "truth_agreement": {w1: {w2: float(np.mean(truths[w1] == truths[w2])) for w2 in truths}
                                   for w1 in truths},
               "trained": grid(deltas, truths)}
    several = len(datasets) > 1  # (the own-world advantage needs other worlds)
    if several:
        rng = np.random.default_rng(args.seed)
        adv = own_advantage(deltas, truths, own)
        boot = [own_advantage(deltas, truths, own, rng) for _ in range(args.n_boot)]
        p_value, n_assign = assignment_test(deltas, truths, own, seed=args.seed)
        results["advantage"] = {"value": adv, "ci95_formulas": [float(np.nanpercentile(boot, 2.5)),
                                                                float(np.nanpercentile(boot, 97.5))],
                                "p_assignments": p_value, "n_assignments": n_assign}
    if args.untrained:
        u_deltas = {}
        for name, (p, sd, voc, _) in models.items():
            seed = p.get("args", {}).get("seed", 0)
            u_deltas[name] = pair_scores(p, untrained_state_dict(p, sd, voc, seed), voc, formulas, device)
        results["untrained"] = grid(u_deltas, truths)
        if several:
            results["untrained_advantage"] = own_advantage(u_deltas, truths, own)

    for kind in ("trained", "untrained"):
        if kind not in results:
            continue
        print(f"\nAUC of Δ = log p(φ) - log p(¬φ) against the truth of φ ({kind}; rows: models, columns: worlds; "
              f"* = own world)")
        print(" " * 12 + " ".join(f"{w[-10:]:>11}" for w in datasets))
        for name in models:
            cells = [f"{results[kind][name][w]['auc']:>10.3f}{'*' if w == own[name] else ' '}" for w in datasets]
            print(f"{name[-11:]:>11} " + " ".join(cells))
    if several:
        ci = results["advantage"]["ci95_formulas"]
        print(f"\nown-world advantage (AUC own - mean AUC others): {adv:+.3f}\n"
              f"  p = {p_value:.3f} over {n_assign} assignments of the worlds to the models"
              f"{' (the minimum is 1/' + str(n_assign) + ')' if n_assign < 100 else ''}\n"
              f"  95% interval over resamples of the formulas (ignores the variation between models): "
              f"{ci[0]:+.3f} to {ci[1]:+.3f}")
        if args.untrained:
            print(f"untrained: {results['untrained_advantage']:+.3f}")
    else:
        print("\n(a single world: no own-world advantage)")

    out = args.output or PROBE_RESULTS_DIR / f"minimal_pairs_{args.models[0]}.json"
    PROBE_RESULTS_DIR.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
