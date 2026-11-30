# Conventions shared by several scripts (file formats, ...), defined once so that they cannot diverge.
import pickle
from pathlib import Path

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
