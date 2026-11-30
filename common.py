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
    # computed by `model` at `epoch` (rep_type: "mean" or "cls"); each file is named after a set of formulas
    # (e.g. "dev_t", or "dev_t_0" for alternative world 0)
    return REPS_DIR / model / str(epoch) / rep_type / dataset_folder


# Fields of a model's params.pkl (written by training.py). params.pkl is a dict with these keys (plus "args",
# all the command-line arguments of training.py); older versions stored a tuple of these values, in this order.
MODEL_PARAM_KEYS = ("dataset_folder", "cls", "batch_size", "epochs", "hidden", "heads", "layers", "r_bias",
                    "tokenization", "logic")


def normalize_model_params(params):
    # Returns the parameters of a model as a dict, whether `params` is a dict or a legacy tuple.
    if isinstance(params, dict):
        return params
    params = tuple(params)
    # legacy tuples: 10 fields; 9 fields before `logic` was added (PL only); 8 before `tokenization` (bigram only)
    assert len(params) in (8, 9, 10), f"unexpected model params.pkl content: {params}"
    d = dict(zip(MODEL_PARAM_KEYS, params))
    d.setdefault("tokenization", "bigram")
    d.setdefault("logic", "pl")
    return d


def load_model_params(model_folder):
    # Returns the parameters of the model saved in `model_folder` (see MODEL_PARAM_KEYS) as a dict.
    with open(Path(model_folder) / "params.pkl", "rb") as f:
        return normalize_model_params(pickle.load(f))


# ---------------------------------------------------------------- vocabulary and tokenization
CLS_TOKEN, PAD_TOKEN, MASK_TOKEN = "[CLS]", "[PAD]", "[MASK]"
# Non-letter characters of the formulas; they must match the __str__ methods of classes.py and classes_fol.py.
PL_SYMBOLS = ["∧", "¬", "(", ")"]
FOL_SYMBOLS = ["∃", "∧", "¬", "(", ")", ","]
BIGRAM2_FILLER = "_"  # placeholder second char for the odd trailing character, bigram2 only
TOKENIZATIONS = ("char", "bigram", "bigram2")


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


def build_vocab(logic, use_cls, tokenization, letters):
    # Returns the vocabulary (list of tokens; a token's id is its index) of a model.
    # letters: the predicate/variable or propositional letters of the formulas
    symbols = PL_SYMBOLS if logic == "pl" else FOL_SYMBOLS
    alphabet = symbols + list(letters)
    vocab = ([CLS_TOKEN] if use_cls else []) + [PAD_TOKEN, MASK_TOKEN]
    if tokenization == "char":
        return vocab + alphabet
    vocab += [c1 + c2 for c1 in alphabet for c2 in alphabet]
    if tokenization == "bigram2":
        vocab += [c + BIGRAM2_FILLER for c in alphabet]  # padded tokens for odd trailing chars
    elif tokenization != "bigram":
        raise ValueError(f"unknown tokenization: {tokenization!r}")
    return vocab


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
