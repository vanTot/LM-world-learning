# Do the individuals of the world show up in the static encodings of the unary predicates of a language model?
#
# Each unary predicate A has two static vectors in a model: its input embedding (a row of tok_emb) and its output
# vector (a row of mlm_head, untied). Its extension in the world is a 0/1 vector over the individuals (see
# unary_worlds.py). Hypothesis: there is one vector w_d per individual d such that, for every unary predicate A,
#     emb(A) ≈ b + sum of the w_d for d in the extension of A,      i.e.   E ≈ 1 b + M W
# (E: one row per predicate; M: extension matrix, one row per predicate, one column per distinguishable individual).
#
# Score: leave-one-predicate-out R² of a ridge regression of E on M (W and b are fitted on the other predicates, and
# the held-out predicate's vector is predicted from its extension; the baseline predicts the mean of the other
# predicates' vectors, so R² <= 0 means no relation). The ridge penalty is the best of a fixed grid, for every
# score (including the controls, so that they are compared on an equal footing). Controls:
#   - the other worlds: the same predicates with different extensions; the models trained on datasets generated
#     with tf_generation_fol.py --worlds_from <dataset> --world k share the predicates and the worlds, so the score
#     of each model can be computed against each world (the world the model was trained on should score best);
#   - a permutation test: the rows of M are shuffled (each predicate gets the extension of another one);
#   - extension sizes only: the regression on the number of individuals in the extension of each predicate (which
#     could be encoded only because it correlates with the frequency of the predicate in the true sentences);
#   - untrained models: the same architecture, randomly initialized.
# Before the vectors, a check that the models know their world at all: on the true sentences of a world (dev_t of
# a dataset), the model trained on that world should predict the masked predicates better than models trained on
# other worlds (same sentences, same masks); otherwise, the vectors cannot be expected to encode the world.
# Also reported: the Spearman correlation between the cosine similarities of the predicates' vectors and the
# correlations of their extensions, and the PCA spectrum of the predicates' vectors (if the hypothesis holds, the
# vectors lie close to a subspace whose dimension is the number of distinguishable individuals).
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

import training as tr
import tf_generation_fol as tfg
from classes_fol import P
from common import (MODEL_DIR, DATASET_DIR, PROBE_RESULTS_DIR, PLOTS_DIR, load_model_params, check_saved_vocab,
                    tokenize, special_tokens, formula_string, PAD_TOKEN, MASK_TOKEN)
from plot_preds_fol import find_checkpoint
from reps import infer_arch_from_state_dict
from unary_worlds import unary_predicates, extension_matrix, merge_indistinguishable, load_dataset_worlds

DEFAULT_LAMBDAS = [10.0 ** e for e in range(-3, 4)]
EMBEDDINGS = {"input": "tok_emb.weight", "output": "mlm_head.weight"}


# ---------------------------------------------------------------- scores
def loo_ridge_r2(X, Y, lam):
    # Leave-one-out R² of the ridge regression of Y (n x h) on X (n x f), with an unpenalized intercept: each row of Y
    # is predicted by the regression fitted on the other rows, and compared with the mean of the other rows. Uses the
    # exact leave-one-out formula of linear smoothers (residual_i / (1 - H_ii)).
    X, Y = np.asarray(X, dtype=float).reshape(len(Y), -1), np.asarray(Y, dtype=float)
    n = len(Y)
    Xa = np.hstack([np.ones((n, 1)), X])
    penalty = lam * np.eye(Xa.shape[1])
    penalty[0, 0] = 0.0
    H = Xa @ np.linalg.solve(Xa.T @ Xa + penalty, Xa.T)
    loo_residuals = (Y - H @ Y) / (1.0 - np.diag(H))[:, None]
    baseline_residuals = (Y - Y.mean(0)) * n / (n - 1)  # y_i - mean of the other rows
    return 1.0 - (loo_residuals ** 2).sum() / (baseline_residuals ** 2).sum()


def best_r2(X, Y, lambdas):
    # (R², penalty) of the best penalty of the grid
    scores = [loo_ridge_r2(X, Y, lam) for lam in lambdas]
    i = int(np.argmax(scores))
    return float(scores[i]), lambdas[i]


def permutation_test(M, E, lambdas, n_perm, rng):
    # R² with the rows of M shuffled; returns (null scores, p-value of the actual score)
    actual, _ = best_r2(M, E, lambdas)
    null = np.array([best_r2(M[rng.permutation(len(M))], E, lambdas)[0] for _ in range(n_perm)])
    return null, float((1 + (null >= actual).sum()) / (1 + n_perm))


def similarity_correlation(E, M):
    # Spearman correlation between the cosine similarities of the rows of E and the (Pearson) correlations of the
    # rows of M, over the pairs of predicates (pairs involving a constant extension are left out)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    Mc = M - M.mean(1, keepdims=True)
    norms = np.linalg.norm(Mc, axis=1)
    i, j = np.triu_indices(len(E), 1)
    keep = (norms[i] > 0) & (norms[j] > 0)
    if keep.sum() < 3:
        return float("nan")
    corr = (Mc[i] * Mc[j]).sum(1)[keep] / (norms[i] * norms[j])[keep]
    return float(spearmanr((En[i] * En[j]).sum(1)[keep], corr).statistic)


def pca_spectrum(E):
    # explained variance ratios of the principal components of the rows of E, and the participation ratio
    # (sum λ)² / sum λ², an effective number of dimensions
    s = np.linalg.svd(E - E.mean(0), compute_uv=False) ** 2
    return (s / s.sum()).tolist(), float(s.sum() ** 2 / (s ** 2).sum())


# ---------------------------------------------------------------- models
def predicate_tokens(preds, tokenization, notation):
    # the token of each unary predicate: the predicate itself, or, in infix notation, the bigram "A(" (a predicate is
    # always followed by "("); otherwise (bigram2, or bigram in Polish notation, where a predicate is followed by a
    # variable), the tokens containing a predicate also contain other symbols, which vary
    if tokenization == "char":
        return [pr._name for pr in preds]
    if tokenization == "bigram" and notation == "infix":
        return [pr._name + "(" for pr in preds]
    raise ValueError(f"The predicates have no static encoding with the {tokenization!r} tokenization in "
                     f"{notation} notation.")


def load_model(name, epoch):
    # Returns (model params, state dict, vocabulary, checkpoint path) of a trained model.
    folder = MODEL_DIR / name
    params = load_model_params(folder)
    if params["logic"] != "fol":
        raise ValueError(f"{name} is not a FOL model.")
    checkpoint = find_checkpoint(folder, epoch)
    state_dict = torch.load(checkpoint, map_location="cpu")
    with open(folder / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    check_saved_vocab(folder, vocab)
    if len(vocab) != state_dict["tok_emb.weight"].shape[0]:
        raise ValueError(f"The vocabulary of {name} doesn't match its checkpoint.")
    return params, state_dict, vocab, checkpoint


def untrained_state_dict(params, state_dict, vocab, seed):
    # the parameters of a randomly initialized model with the same architecture (with the seed of the model, its
    # initialization before training: training.py creates the model right after seeding torch)
    set_model_globals(params, state_dict, vocab)
    torch.manual_seed(seed)
    return tr.EncoderTransformer().state_dict()


def predicate_vectors(state_dict, vocab, tokens):
    # {"input": E_in, "output": E_out}: the static vectors of the tokens (one row per token); the discriminator of an
    # ELECTRA-style model has no output vectors (its output layer has a single output), only "input"
    ids = [vocab.index(t) for t in tokens]
    return {kind: state_dict[key][ids].double().numpy() for kind, key in EMBEDDINGS.items()
            if state_dict[key].shape[0] == len(vocab)}


# ---------------------------------------------------------------- does the model know its world?
def set_model_globals(params, state_dict, vocab):
    # sets the module-level settings of training.py (read by encode, EncoderTransformer and mask_tokens)
    tr.vocab_size, tr.max_len = infer_arch_from_state_dict(state_dict)
    tr.hidden, tr.heads, tr.layers, tr.arch = params["hidden"], params["heads"], params["layers"], params["arch"]
    tr.cls, tr.tokenization, tr.notation, tr.tfg = params["cls"], params["tokenization"], params["notation"], tfg
    tr.tok_to_id = {t: i for i, t in enumerate(vocab)}
    tr.pad_id, tr.mask_id = vocab.index(PAD_TOKEN), tr.tok_to_id.get(MASK_TOKEN)
    tr.mlm_prob = params.get("args", {}).get("mlm_prob", tr.DEFAULT_MLM_PROB)


def setup_dataset(params, act_world):
    tfg.setup(params["domain"], params["variables"], [P(n, a) for n, a in params["predicates"]],
              params["min_arity"], params["max_arity"], params["min_depth"], params["max_depth"], act_world, [])


def predicate_loss(params, state_dict, vocab, pred_tokens, indices, seed, device, batch_size=256):
    # Mean loss of a model on the predicates of the formulas `indices` (of the dataset set up in tfg): the masked
    # predicates (BERT-style models; the masks only depend on `seed` and on the tokenized formulas, so models with
    # the same tokenization see the same masks) or the next tokens that are predicates (GPT-style models).
    set_model_globals(params, state_dict, vocab)
    lengths = [len(tokenize(formula_string(tfg.form_le(i, 0, []), tr.notation), tr.tokenization)) for i in indices]
    length = max(lengths) + len(special_tokens(tr.arch, tr.cls))
    if length > tr.max_len:
        raise ValueError(f"Formulas of {length} tokens are longer than the maximum length of the model ({tr.max_len}).")
    enc = [tr.encode(i, length) for i in indices]
    ids, att = torch.tensor([e[0] for e in enc]), torch.tensor([e[1] for e in enc])
    if tr.arch == "gpt":
        inputs, labels = ids, tr.next_token_labels(ids, att)
    else:
        prob = torch.full(ids.shape, tr.mlm_prob) * att
        if tr.cls:
            prob[:, 0] = 0.0
        masked = torch.bernoulli(prob, generator=torch.Generator().manual_seed(seed)).bool()
        inputs = ids.masked_fill(masked, tr.mask_id)
        labels = ids.masked_fill(~masked, tr.IGNORE_INDEX)
    pred_ids = torch.tensor([vocab.index(t) for t in pred_tokens])
    model = tr.EncoderTransformer()
    model.load_state_dict(state_dict)
    model.to(device).eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for b in range(0, len(ids), batch_size):
            _, logits = model(inputs[b:b + batch_size].to(device), att[b:b + batch_size].to(device))
            lab = labels[b:b + batch_size].to(device).reshape(-1)
            keep = torch.isin(lab, pred_ids.to(device))
            losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1])[keep], lab[keep],
                                                       reduction="sum")
            total, count = total + losses.item(), count + int(keep.sum())
    return total / count if count else float("nan")


def world_knowledge(models, preds, n_sentences, seed, device):
    # {"datasets": [...], "loss": {model: {dataset: loss on the predicates of its dev_t}}, "advantage": {dataset: mean
    # loss of the other models - loss of the model trained on it}}; the datasets are those of the models
    # (ELECTRA-style models, which predict no tokens, are left out: see minimal_pairs.py)
    models = {name: m for name, m in models.items() if m[0]["arch"] != "electra"}
    datasets = list(dict.fromkeys(m[0]["dataset_folder"] for m in models.values()))
    loss = {name: {} for name in models}
    for ds in datasets:
        params, worlds = load_dataset_worlds(DATASET_DIR / ds)
        setup_dataset(params, worlds[0])
        with open(DATASET_DIR / ds / "dev_t.pkl", "rb") as f:
            indices = pickle.load(f)[:n_sentences]
        for name, (m_params, state_dict, vocab, _) in models.items():
            tokens = predicate_tokens(preds, m_params["tokenization"], m_params["notation"])
            loss[name][ds] = predicate_loss(m_params, state_dict, vocab, tokens, indices, seed, device)
    advantage = {}
    for ds in datasets:
        own = [n for n in models if models[n][0]["dataset_folder"] == ds]
        others = [n for n in models if models[n][0]["dataset_folder"] != ds]
        if own and others:
            advantage[ds] = float(np.mean([loss[n][ds] for n in others]) - np.mean([loss[n][ds] for n in own]))
    return {"datasets": datasets, "loss": loss, "advantage": advantage, "chance": float(np.log(len(preds)))}


def analyse(E, M_own, matrices, lambdas, n_perm, rng):
    # scores of the vectors E of the predicates against the extension matrix of the model's world (M_own) and
    # against the matrices of all the reference worlds
    r2, lam = best_r2(M_own, E, lambdas)
    null, p_value = permutation_test(M_own, E, lambdas, n_perm, rng) if n_perm > 0 else (np.array([np.nan]), None)
    variance, participation = pca_spectrum(E)
    return {
        "r2": r2, "lambda": lam,
        "r2_worlds": [best_r2(M, E, lambdas)[0] for M in matrices],
        "r2_extension_size": best_r2(M_own.sum(1, keepdims=True), E, lambdas)[0],
        "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)), "p_value": p_value,
        "similarity_correlation": similarity_correlation(E, M_own.astype(float)),
        "pca_explained_variance": variance, "participation_ratio": participation,
        # the dimension of the subspace in which E would lie if E = 1 b + M W exactly (rank of the centered M; e.g.
        # n - 1 for n individuals if all the extensions have the same size, as the columns of M then sum to a constant)
        "expected_dimension": int(np.linalg.matrix_rank(M_own - M_own.mean(0))),
    }


# ---------------------------------------------------------------- plots
# reference palette (categorical slots in fixed order, text inks, surface)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, SURFACE, MUTED = "#191919", "#666666", "#e7e7e7", "#ffffff", "#9c9c9c"


def fit_ridge(X, Y, lam):
    # (b, W) of the ridge regression Y ≈ b + X W fitted on all the rows (unpenalized intercept)
    xm, ym = X.mean(0), Y.mean(0)
    Xc = X - xm
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (Y - ym))
    return ym - xm @ W, W


def pca_axes(E, n=2):
    # the mean of the rows of E and its first `n` principal directions (rows)
    mean = E.mean(0)
    _, _, Vt = np.linalg.svd(E - mean, full_matrices=False)
    return mean, Vt[:n]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_spectra(results, path):
    import matplotlib.pyplot as plt
    kinds = [k for k in EMBEDDINGS if any(k in res["trained"] for res in results["models"].values())]
    fig, axes = plt.subplots(1, len(kinds), figsize=(5 * len(kinds), 3.6), sharey=True, facecolor=SURFACE)
    names = list(results["models"])
    for ax, kind in zip(np.atleast_1d(axes), kinds):
        style(ax)
        for i, name in enumerate(names):
            res = results["models"][name]
            if kind not in res["trained"]:
                continue
            v = res["trained"][kind]["pca_explained_variance"]
            color = SERIES[i] if len(names) <= len(SERIES) else SERIES[0]
            label = f"{name} (world {res['world']})" if len(names) <= len(SERIES) else None
            ax.plot(range(1, len(v) + 1), v, color=color, linewidth=2, marker="o", markersize=4, label=label)
        untrained = [u["pca_explained_variance"] for res in results["models"].values()
                     for u in res["untrained"].get(kind, [])]
        if untrained:
            v = np.mean(untrained, axis=0)
            ax.plot(range(1, len(v) + 1), v, color=MUTED, linewidth=2, linestyle="--", label="untrained (mean)")
        for n in sorted({res["trained"][kind]["expected_dimension"] for res in results["models"].values()}):
            ax.axvline(n + 0.5, color=INK_2, linewidth=1, linestyle=":")
            ax.annotate(f"expected dimension: {n}", (n + 0.5, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, -10), textcoords="offset points", color=INK_2, fontsize=8)
        ax.set_title(f"{kind} vectors of the unary predicates", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("principal component", color=INK_2, fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("explained variance ratio", color=INK_2, fontsize=9)
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_biplot(E, M, groups, pred_names, lam, title, path):
    # predicates on the first two principal components, with the fitted vector w_d of each individual as an arrow
    # (if E ≈ b + M W, a predicate sits at the sum of the arrows of the individuals in its extension, relative to b)
    import matplotlib.pyplot as plt
    mean, axes2 = pca_axes(E)
    pts = (E - mean) @ axes2.T
    _, W = fit_ridge(M, E, lam)
    arrows = W @ axes2.T
    fig, ax = plt.subplots(figsize=(6, 5.5), facecolor=SURFACE)
    style(ax)
    ax.scatter(pts[:, 0], pts[:, 1], s=36, color=INK_2, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for (x, y), name in zip(pts, pred_names):
        ax.annotate(name, (x, y), xytext=(4, 3), textcoords="offset points", color=INK, fontsize=8)
    for d, ((x, y), g) in enumerate(zip(arrows, groups)):
        color = SERIES[d] if len(groups) <= len(SERIES) else SERIES[0]
        ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2))
        r = np.hypot(x, y) or 1.0
        ax.annotate(f"individual {','.join(map(str, g))}", (x, y), xytext=(14 * x / r, 14 * y / r),
                    textcoords="offset points", ha="left" if x >= 0 else "right", va="bottom" if y >= 0 else "top",
                    color=INK, fontsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel("PC 1", color=INK_2, fontsize=9)
    ax.set_ylabel("PC 2", color=INK_2, fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_individual_panels(E, M, groups, pred_names, lam, title, path):
    # one panel per individual: the predicates on the first two principal components, filled if the individual is
    # in their extension, hollow otherwise, with the fitted vector of the individual
    import matplotlib.pyplot as plt
    mean, axes2 = pca_axes(E)
    pts = (E - mean) @ axes2.T
    _, W = fit_ridge(M, E, lam)
    arrows = W @ axes2.T
    n = len(groups)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False, facecolor=SURFACE)
    for d, ax in enumerate(axs.flat):
        if d >= n:
            ax.axis("off")
            continue
        style(ax)
        member = M[:, d].astype(bool)
        ax.scatter(pts[~member, 0], pts[~member, 1], s=30, facecolor="none", edgecolor=MUTED, linewidth=1.2,
                   label="not in the extension")
        ax.scatter(pts[member, 0], pts[member, 1], s=30, color=SERIES[0], edgecolor=SURFACE, linewidth=1,
                   label="in the extension", zorder=3)
        ax.annotate("", arrows[d], (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.5))
        ax.set_title(f"individual {','.join(map(str, groups[d]))}", color=INK, fontsize=9, loc="left")
        ax.set_aspect("equal", adjustable="datalim")
    axs.flat[0].legend(frameon=False, fontsize=7, labelcolor=INK_2, loc="best")
    fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Do the individuals of the world show up in the static encodings "
                                                 "of the unary predicates of FOL models?")
    parser.add_argument("--models", nargs="+", required=True, help="names of the folders of the models")
    parser.add_argument("--epoch", default="best", help="epoch of the checkpoints ('best': best dev loss)")
    parser.add_argument("--worlds_from", default=None,
                        help="name of the folder of the dataset whose worlds (actual and alternative) are the "
                             "reference worlds (default: the dataset of the first model)")
    parser.add_argument("--n_perm", type=int, default=1000, help="number of permutations of the permutation test")
    parser.add_argument("--untrained_seeds", type=int, default=3,
                        help="number of randomly initialized models (per model) used as controls")
    parser.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS, help="ridge penalties")
    parser.add_argument("--n_sentences", type=int, default=2000,
                        help="number of dev_t sentences of each dataset used to check that the models know their world")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plots_dir", default=None,
                        help="folder of the plots (default: plots/individuals/<first model>); 'none': no plots")
    parser.add_argument("--output", default=None, help="path of the JSON results "
                        "(default: probe_results/individuals_<first model>.json)")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    models = {name: load_model(name, args.epoch) for name in args.models}
    ref_name = args.worlds_from or models[args.models[0]][0]["dataset_folder"]
    ref_params, worlds = load_dataset_worlds(DATASET_DIR / ref_name)
    domain = ref_params["domain"]
    preds = unary_predicates([P(name, arity) for name, arity in ref_params["predicates"]])
    if len(preds) < 2:
        raise ValueError(f"{ref_name} has fewer than 2 unary predicates.")
    matrices = [merge_indistinguishable(extension_matrix(w, preds, domain), domain)[0] for w in worlds]

    results = {"reference_dataset": ref_name, "predicates": [pr._name for pr in preds],
               "n_individuals": len(domain),
               "n_distinguishable": [int(M.shape[1]) for M in matrices], "models": {}, "args": vars(args)}
    print(f"Reference worlds: {ref_name} ({len(worlds)} worlds), {len(preds)} unary predicates, {len(domain)} "
          f"individuals ({', '.join(map(str, results['n_distinguishable']))} distinguishable in each world)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wk = world_knowledge(models, preds, args.n_sentences, args.seed, device)
    results["world_knowledge"] = wk
    print(f"\nDo the models know their world? Loss on the predicates of the true sentences (dev_t) of each dataset "
          f"(chance: {wk['chance']:.3f}):")
    print(f"  {'model':40} " + " ".join(f"{ds[-12:]:>12}" for ds in wk["datasets"]))
    for name in wk["loss"]:
        own = models[name][0]["dataset_folder"]
        print(f"  {name[-40:]:40} " + " ".join(f"{wk['loss'][name][ds]:11.4f}" + ("*" if ds == own else " ")
                                              for ds in wk["datasets"]))
    if wk["advantage"]:
        print(f"  {'advantage of the own model':40} " + " ".join(
            f"{wk['advantage'][ds]:+11.4f} " if ds in wk["advantage"] else f"{'-':>11} " for ds in wk["datasets"]))
        print("  (*: the model trained on the dataset; advantage: mean loss of the other models minus loss of the "
              "model trained on the dataset, > 0 if the models know their world)")
    if len(wk["loss"]) < len(models):
        print("  (ELECTRA-style models predict no tokens and are left out: use minimal_pairs.py)")

    for name, (params, state_dict, vocab, checkpoint) in models.items():
        ds_params, ds_worlds = load_dataset_worlds(DATASET_DIR / params["dataset_folder"])
        if ds_params["domain"] != ref_params["domain"] or ds_params["predicates"] != ref_params["predicates"]:
            raise ValueError(f"The dataset of {name} doesn't have the domain and predicates of {ref_name}.")
        own = ds_worlds[0]
        own_index = worlds.index(own) if own in worlds else None
        M_own, groups = merge_indistinguishable(extension_matrix(own, preds, domain), domain)
        tokens = predicate_tokens(preds, params["tokenization"], params["notation"])
        res = {"checkpoint": checkpoint.name, "dataset": params["dataset_folder"], "world": own_index,
               "n_distinguishable": int(M_own.shape[1]), "trained": {}, "untrained": {}}
        for kind, E in predicate_vectors(state_dict, vocab, tokens).items():
            res["trained"][kind] = analyse(E, M_own, matrices, args.lambdas, args.n_perm, rng)
        for s in range(args.untrained_seeds):
            init = predicate_vectors(untrained_state_dict(params, state_dict, vocab, s), vocab, tokens)
            for kind, E in init.items():
                res["untrained"].setdefault(kind, []).append(analyse(E, M_own, matrices, args.lambdas, 0, rng))
        results["models"][name] = res
        res["_plot"] = (predicate_vectors(state_dict, vocab, tokens), M_own, groups)  # (removed before saving)

        print(f"\n{name} ({checkpoint.name}; trained on world {own_index} of {ref_name}, "
              f"{M_own.shape[1]} distinguishable individuals)")
        print(f"  {'':8} {'R²':>7} {'null 95%':>9} {'p':>7} {'size R²':>8} {'sim ρ':>7} {'PR':>6} "
              f"{'untrained R²':>13}   R² against each reference world")
        for kind, r in res["trained"].items():
            untrained = [u["r2"] for u in res["untrained"].get(kind, [])]
            u = f"{np.mean(untrained):.3f}" if untrained else "-"
            worlds_str = " ".join(f"{x:.3f}" + ("*" if i == own_index else "") for i, x in enumerate(r["r2_worlds"]))
            p = f"{r['p_value']:.4f}" if r["p_value"] is not None else "-"
            print(f"  {kind:8} {r['r2']:7.3f} {r['null_95']:9.3f} {p:>7} {r['r2_extension_size']:8.3f} "
                  f"{r['similarity_correlation']:7.3f} {r['participation_ratio']:6.2f} {u:>13}   {worlds_str}")
    print("\n(R²: leave-one-predicate-out R² of the regression of the predicates' vectors on their extensions in "
          "the model's world; null 95%: 95th percentile with shuffled extensions; p: permutation p-value; size R²: "
          "regression on the extension sizes only; sim ρ: correlation between the similarities of the vectors "
          "and of the extensions; PR: participation ratio of the PCA spectrum; *: the model's world)")

    plot_data = {name: res.pop("_plot") for name, res in results["models"].items()}
    if args.plots_dir != "none":
        plots_dir = Path(args.plots_dir) if args.plots_dir else PLOTS_DIR / "individuals" / args.models[0]
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_spectra(results, plots_dir / "spectra.png")
        names = [pr._name for pr in preds]
        for name, (vectors, M_own, groups) in plot_data.items():
            for kind, E in vectors.items():
                lam = results["models"][name]["trained"][kind]["lambda"]
                title = f"{name}: {kind} vectors (R² {results['models'][name]['trained'][kind]['r2']:.3f})"
                plot_biplot(E, M_own, groups, names, lam, title, plots_dir / f"biplot_{name}_{kind}.png")
                plot_individual_panels(E, M_own, groups, names, lam, title,
                                       plots_dir / f"individuals_{name}_{kind}.png")
        print(f"Plots saved in {plots_dir}")

    output = Path(args.output) if args.output else PROBE_RESULTS_DIR / f"individuals_{args.models[0]}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=1)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
