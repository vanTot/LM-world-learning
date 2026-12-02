# Conventions shared by several scripts (file formats, ...), defined once so that they cannot diverge.
import pickle
import string
from pathlib import Path

# Folders (next to the scripts) where the datasets, models, representations, probing results and plots are saved.
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "model"
REPS_DIR = PROJECT_ROOT / "reps"
PROBE_RESULTS_DIR = PROJECT_ROOT / "probe_results"
PLOTS_DIR = PROJECT_ROOT / "plots"


def reps_folder(model, epoch, rep_type, dataset_folder):
    # folder of the representations (written by reps.py, read by probe.py) of the formulas of `dataset_folder`
    # computed by `model` at `epoch` (rep_type: "mean", "cls" or "last"); each file is named after a set of formulas
    # (e.g. "dev_t", or "dev_t_0" for alternative world 0)
    return REPS_DIR / model / str(epoch) / rep_type / dataset_folder


# Fields of a model's params.pkl (written by training.py). params.pkl is a dict with these keys (plus "args",
# all the command-line arguments of training.py); older versions stored a tuple of these values, in this order.
MODEL_PARAM_KEYS = ("dataset_folder", "cls", "batch_size", "epochs", "hidden", "heads", "layers", "r_bias",
                    "tokenization", "logic", "arch", "notation")
# masked LM with bidirectional attention / next-token LM with causal attention / replaced-token detection with
# bidirectional attention (the discriminator of ELECTRA; same vocabulary as BERT-style models)
ARCHS = ("bert", "gpt", "electra")


def normalize_model_params(params):
    # Returns the parameters of a model as a dict, whether `params` is a dict or a legacy tuple.
    if isinstance(params, dict):
        d = dict(params)
    else:
        params = tuple(params)
        # legacy tuples: 10 fields; 9 fields before `logic` was added (PL only); 8 before `tokenization` (bigram only)
        assert len(params) in (8, 9, 10), f"unexpected model params.pkl content: {params}"
        d = dict(zip(MODEL_PARAM_KEYS, params))
        d.setdefault("tokenization", "bigram")
        d.setdefault("logic", "pl")
    d.setdefault("arch", "bert")  # all the models trained before `arch` was added are BERT-style
    d.setdefault("notation", "infix")  # and were trained on fully bracketed formulas
    return d


def load_model_params(model_folder):
    # Returns the parameters of the model saved in `model_folder` (see MODEL_PARAM_KEYS) as a dict.
    with open(Path(model_folder) / "params.pkl", "rb") as f:
        return normalize_model_params(pickle.load(f))


# ---------------------------------------------------------------- vocabulary and tokenization
CLS_TOKEN, PAD_TOKEN, MASK_TOKEN = "[CLS]", "[PAD]", "[MASK]"  # BERT-style models
BOS_TOKEN, EOS_TOKEN = "[BOS]", "[EOS]"  # GPT-style models (beginning and end of a formula)
# Non-letter characters of the formulas in infix notation; they must match the __str__ methods of classes.py and
# classes_fol.py (and render() below).
PL_SYMBOLS = ["∧", "¬", "(", ")"]
FOL_SYMBOLS = ["∃", "∧", "¬", "(", ")", ","]
BIGRAM2_FILLER = "_"  # placeholder second char for the odd trailing character, bigram2 only
TOKENIZATIONS = ("char", "bigram", "bigram2")
# How formulas are written: "infix": fully bracketed, e.g. (∃a(A(a)∧(¬B(a,b)))); "polish": prefix notation, without
# brackets nor commas, e.g. ∃a∧Aa¬Bab (unambiguous, as the arity of each predicate is fixed and names are one character)
NOTATIONS = ("polish", "infix")
DEFAULT_NOTATION = "polish"


def symbols(logic, notation="infix"):
    # the non-letter characters of the formulas
    syms = PL_SYMBOLS if logic == "pl" else FOL_SYMBOLS
    if notation == "infix":
        return list(syms)
    if notation == "polish":
        return [c for c in syms if c not in "(),"]
    raise ValueError(f"unknown notation: {notation!r}")


def render(formula, notation, path=()):
    # Returns the string of a formula (PL: classes.py, FOL: classes_fol.py) in `notation`, as a list of
    # (character, tag) pairs; the tag identifies the occurrence of a symbol independently of the notation (the path of
    # its subformula in the formula tree and its role in it), and is None for brackets and commas.
    import classes as pl
    import classes_fol as fol
    infix = notation == "infix"
    if notation not in NOTATIONS:
        raise ValueError(f"unknown notation: {notation!r}")

    def name(n, role):
        return [(c, (path, role, j)) for j, c in enumerate(n)]

    if isinstance(formula, pl.PLetter):
        return name(formula._p, "letter")
    if isinstance(formula, fol.PredApp):
        out = name(formula._pred._name, "pred")
        if infix:
            out.append(("(", None))  # (also for 0-ary predicates: "A()")
        for k, arg in enumerate(formula._args):
            if infix and k > 0:
                out.append((",", None))
            out += name(arg._name, ("arg", k))
        if infix:
            out.append((")", None))
        return out
    if isinstance(formula, (pl.Neg, fol.Neg)):
        body = render(formula._phi, notation, path + (0,))
        return [("(", None), ("¬", (path, "¬", 0))] + body + [(")", None)] if infix else [("¬", (path, "¬", 0))] + body
    if isinstance(formula, fol.Ex):
        head = [("∃", (path, "∃", 0))] + name(formula._v._name, "var")
        body = render(formula._phi, notation, path + (0,))
        return [("(", None)] + head + body + [(")", None)] if infix else head + body
    if isinstance(formula, (pl.Conj, fol.Conj)):
        left = render(formula._phi, notation, path + (0,))
        right = render(formula._psi, notation, path + (1,))
        op = [("∧", (path, "∧", 0))]
        return [("(", None)] + left + op + right + [(")", None)] if infix else op + left + right
    raise TypeError(f"Unhandled formula type: {type(formula)}")


def formula_string(formula, notation):
    # the string of a formula in `notation`
    if notation == "infix":
        return str(formula)
    return "".join(c for c, _ in render(formula, notation))


def position_map(formula, source, target):
    # {position in the string in `source` notation: position of the same symbol in the string in `target` notation},
    # for all the characters that are not brackets or commas
    positions = {tag: i for i, (_, tag) in enumerate(render(formula, target)) if tag is not None}
    return {i: positions[tag] for i, (_, tag) in enumerate(render(formula, source)) if tag is not None}


def tokenize(formula, tokenization):
    # Splits the string of a formula into tokens.
    if tokenization == "bigram":  # overlapping pairs
        return [formula[j:j + 2] for j in range(len(formula) - 1)]
    elif tokenization == "bigram2":  # non-overlapping pairs
        toks = [formula[j:j + 2] for j in range(0, len(formula), 2)]
        if len(toks[-1]) == 1:  # odd length: pad the leftover char with the filler
            toks[-1] = toks[-1] + BIGRAM2_FILLER
        return toks
    elif tokenization == "char":
        return list(formula)
    raise ValueError(f"unknown tokenization: {tokenization!r}")


def build_vocab(logic, use_cls, tokenization, letters, arch="bert", notation="infix"):
    # Returns the vocabulary (list of tokens; a token's id is its index) of a model.
    # letters: the predicate/variable or propositional letters of the formulas
    alphabet = symbols(logic, notation) + list(letters)
    if arch in ("bert", "electra"):
        vocab = ([CLS_TOKEN] if use_cls else []) + [PAD_TOKEN, MASK_TOKEN]
    elif arch == "gpt":
        if use_cls:
            raise ValueError("[CLS] is not supported by GPT-style models (it would only see itself)")
        vocab = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]
    else:
        raise ValueError(f"unknown architecture: {arch!r}")
    if tokenization == "char":
        return vocab + alphabet
    vocab += [c1 + c2 for c1 in alphabet for c2 in alphabet]
    if tokenization == "bigram2":
        vocab += [c + BIGRAM2_FILLER for c in alphabet]  # padded tokens for odd trailing chars
    elif tokenization != "bigram":
        raise ValueError(f"unknown tokenization: {tokenization!r}")
    return vocab


def n_prefix_tokens(arch, use_cls):
    # number of special tokens before the tokens of the formula: [CLS] (BERT-style, optional) or [BOS] (GPT-style)
    return 1 if (arch == "gpt" or use_cls) else 0


def special_tokens(arch, use_cls):
    # the special tokens added to the tokens of a formula (not padding): [CLS], or [BOS] and [EOS]
    if arch == "gpt":
        return [BOS_TOKEN, EOS_TOKEN]
    return [CLS_TOKEN] if use_cls else []


def check_saved_vocab(model_folder, vocab):
    # If the model folder contains the vocabulary saved at training time, checks that `vocab` is identical.
    path = Path(model_folder) / "vocab.pkl"
    if path.exists():
        with open(path, "rb") as f:
            saved = pickle.load(f)
        if saved != vocab:
            raise ValueError(f"The rebuilt vocabulary differs from the one saved at training time ({path}).")


# ---------------------------------------------------------------- worlds
def proportion_count(n, proportion):
    # number of elements (rounded down) corresponding to `proportion` of `n` elements
    # (the epsilon avoids floating-point truncation errors, e.g. int(100 * 0.29) == 28)
    return int(n * proportion + 1e-9)


# ---------------------------------------------------------------- alphabets
def _alphabet(letters, n, what):
    if not 0 <= n <= len(letters):
        raise ValueError(f"at most {len(letters)} {what} are supported (single-character names), got {n}")
    return list(letters[:n])


def pl_letters(number_pl):  # propositional letters: a, b, c, ...
    return _alphabet(string.ascii_lowercase, number_pl, "propositional letters")


def fol_variables(number_vr):  # FOL variables: a, b, c, ...
    return _alphabet(string.ascii_lowercase, number_vr, "variables")


def fol_predicates(number_pr):  # FOL predicate names: A, B, C, ...
    return _alphabet(string.ascii_uppercase, number_pr, "predicates")


def vocab_letters(logic, number_pl=None, number_pr=None, number_vr=None):
    # the letters of the vocabulary of a model (see build_vocab)
    if logic == "pl":
        return pl_letters(number_pl)
    return fol_predicates(number_pr) + fol_variables(number_vr)
