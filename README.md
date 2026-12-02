# LM world learning

Can a language model recover the structure of a world when it is trained only on sentences that are true in that
world? Worlds are models of propositional logic (PL) or of first-order logic (FOL). Small transformer language models
are trained on true sentences, and their representations are then analysed (probing, embedding geometry).

## Contents

- [Setup](#setup)
- [Pipeline](#pipeline)
- [Worlds and formulas](#worlds-and-formulas)
- [Models](#models)
- [Analyses](#analyses)
- [Tests](#tests)

## Setup

The scripts need Python 3 with `torch`, `numpy`, `scipy`, `scikit-learn` and `matplotlib`. They are run from the
repository root, e.g. `python tf_generation_fol.py ...`. All the outputs (datasets, models, representations, results,
plots) are written to folders next to the scripts, which git ignores (see [Output folders](#output-folders)).

## Pipeline

| Step | PL | FOL |
|---|---|---|
| 1. Generate worlds and formulas | `tf_generation.py` | `tf_generation_fol.py` |
| 2. Train a language model | `training.py` | `training.py --logic fol` |
| 3. Analyse it | `reps.py`, `probe.py`, `alt_truths.py`, `plot.py`, `plot_letters.py` | `reps.py`, `probe.py`, `plot_preds_fol.py`, `filter_uw_fol.py` / `filter_uw_fol2.py` + `plot_convar_fol.py`, `unary_worlds.py`, `minimal_pairs.py`, `individuals_from_embeddings.py` |

Shared conventions (folders, file formats, vocabularies, tokenizations, alphabets) are defined once in `common.py`.

Example (FOL):

```bash
python tf_generation_fol.py --number_id 6 --number_vr 2 --number_pr 16 --min_arity 1 --max_arity 1 \
    --min_depth 3 --max_depth 6 --corpus_size 20000 --n_worlds 4 --folder_name u0
python training.py --logic fol --dataset_folder u0 --epochs 30
python individuals_from_embeddings.py --models 128bs_30e_128hl_4h_2l_polish_fol_seed0_u0
```

## Worlds and formulas

### Language

- **PL:** propositional letters `a`, `b`, … (`--number_pl`, at most 26); formulas are letters, `(¬φ)` and `(φ∧ψ)`.
- **FOL:**
  - predicates `A`, `B`, … (`--number_pr`, at most 26), each with a random arity between `--min_arity` (default 1)
    and `--max_arity`;
  - variables `a`, `b`, … (`--number_vr`, at most 26);
  - formulas are atoms `A(x,y)`, `(¬φ)`, `(∃xφ)` and `(φ∧ψ)`;
  - there are no constants and no equality;
  - only closed formulas are generated: an atom only uses variables bound by an enclosing quantifier, and a quantifier
    can bind a fresh variable or rebind (shadow) one that is already bound.
- **Strings:** the language models see formulas in one of two notations (`training.py --notation`):
  - `polish` (default): prefix notation, without brackets or commas, e.g. `∃a∧Aa¬Bab`. It is unambiguous because the
    arity of each predicate is fixed and all names are one character long. Strings are about half as long.
  - `infix`: fully bracketed, as produced by the `__str__` methods of `classes.py` (PL) and `classes_fol.py` (FOL),
    e.g. `(∃a(A(a)∧(¬B(a,b))))`. Models trained before `--notation` existed use this notation.

  The notation only matters for the language models: datasets store formulas as indices (below), so the same dataset
  can be used with either notation, and the analyses that compute positions in formulas (the unique-witness filters)
  use the infix string, converted when needed (`common.position_map`).
- **Depth:** an atom (or a letter) has depth 1; `¬φ` and `∃xφ` have depth 1 + depth(φ); `φ∧ψ` has depth
  1 + max(depth φ, depth ψ).

### Worlds

- **PL:** a world is a valuation that makes exactly `int(prop_tf × number_pl)` letters true (`--prop_tf`, default 0.5).
  All the worlds have the same number of true letters.
- **FOL:**
  - the domain is the set of individuals `0`, …, `number_id − 1` (`--number_id`), shared by all the worlds;
  - a world gives each predicate an extension: a random set of exactly `int(prop_tf × number_id^arity)` tuples, or,
    with `--prop_spread`, a random number of tuples between 2 and that number, drawn for each predicate.
- `--n_worlds` distinct worlds are generated. The first one is the **actual world**, which decides which sentences are
  true; the others are the **alternative worlds**, used for controls and for reporting bias (see `probs.pkl` below).
- **FOL, reusing worlds:** `--worlds_from <dataset> --world k` reuses the domain, the predicates and the worlds of an
  existing dataset, with its world k as the actual world (0: its actual world, i: its alternative world i − 1) and the
  others as alternative worlds. Datasets generated this way from the same dataset differ only by their actual world,
  so the models trained on them can be compared.
- **FOL, reference worlds:** with `--n_ref_worlds N`, the informativeness of the training formulas (`probs.pkl`) is
  estimated in N random worlds drawn from the same distribution as the worlds of the dataset (with `--worlds_from`,
  the distribution of the source dataset), instead of the few alternative worlds. They are drawn with their own
  seed (`--ref_seed`, default 0), so the datasets of an experiment get the same reference worlds. In a 4-world
  experiment, the alternative worlds are the very worlds the models are compared against: a bias computed from them
  would favor exactly the sentences that tell them apart.

### Enumeration and sampling

Formulas are never stored as strings: each formula is identified by an **index**. Tables count the formulas of each
depth, which gives a bijection between integers and formulas, and the strings are rebuilt from the indices when
needed (`true_le` / `false_le` in `tf_generation.py`, `form_le` in `tf_generation_fol.py`).

- **PL:** true and false formulas are enumerated separately. Since all the worlds have the same number of true letters,
  the tables, and so the indices, are the same in every world: decoding an index in another world gives a formula true
  (or false) in that world (used by `reps.py --alt_world`).
  - `2 × corpus_size` distinct true-formula indices are drawn uniformly among the true formulas of depth `min_depth`
    to `max_depth`; the first half is `train`, the second half is `dev_t`.
  - `corpus_size` distinct false-formula indices are drawn the same way for `dev_f`.
- **FOL:** all closed formulas are enumerated, independently of any world.
  - Distinct indices are drawn among the closed formulas of depth `min_depth` to `max_depth`, and each formula is
    evaluated in the actual world.
  - True formulas fill `train` (`corpus_size` formulas), then `dev_t`; false ones fill `dev_f`.
  - `--depth_sampling formulas` (default): every formula is equally likely. The number of formulas grows extremely
    fast with the depth (e.g. about 10¹³ closed formulas of depth 5 and 10²⁶ of depth 6 with 16 unary predicates and
    2 variables), so in practice **almost all the sampled formulas have the maximum depth**, and `--min_depth` has no
    visible effect.
  - `--depth_sampling uniform`: each draw first picks a depth uniformly in [`min_depth`, `max_depth`], then a formula
    of that depth. A depth whose formulas have all been drawn (e.g. the 32 formulas `(∃xA(x))` of depth 2 with 16
    unary predicates and 2 variables) is no longer picked. The depths of the true and false formulas still differ,
    because deeper formulas are more often false. The script prints the depth distribution of each set.

### Dataset files

A dataset is saved in `dataset/<folder_name>/`:

| File | Content |
|---|---|
| `train.pkl` | indices of the training formulas (true in the actual world) |
| `dev_t.pkl` | indices of other true formulas (dev set of the language model; probing) |
| `dev_f.pkl` | indices of false formulas (probing only, never used for training) |
| `probs.pkl` | for each training formula, the fraction of the alternative worlds (or of the reference worlds) in which it is false (reporting bias, below) |
| `act_world.pkl`, `alt_worlds.pkl` | the actual world and the list of the alternative worlds |
| `ref_worlds.pkl` | FOL, with `--n_ref_worlds`: the reference worlds |
| `params.pkl` | the generation parameters (PL: a tuple; FOL: a dict, including all the command-line arguments) |

Some analyses add files: `alt_truths.pkl` (PL, `alt_truths.py`: truth values of `dev_t` and `dev_f` in each
alternative world) and `dev_data.pkl` (FOL, `filter_uw_fol.py` / `filter_uw_fol2.py`).

## Models

`training.py` trains a small transformer language model on the `train` formulas of a dataset.

- **Input:**
  - the indices are turned back into strings in the notation `--notation` (`polish` by default, or `infix`), which
    are split into tokens by `--tokenization`: `char` (default, one token per character), `bigram` (overlapping
    character pairs) or `bigram2` (non-overlapping pairs; an odd last character is padded with `_`);
  - the vocabulary contains the special tokens, then the logical symbols and the letters of the language (or all their
    pairs); it is saved with the model (`vocab.pkl`).
- **Architectures** (`--arch`):
  - `bert` (default): bidirectional attention, masked-language-model objective; each token is masked with probability
    `--mlm_prob` (default 0.15) and predicted. `--cls` adds a `[CLS]` token at the beginning of each formula.
  - `gpt`: causal attention, next-token objective; each formula is framed by `[BOS]` and `[EOS]`.
  - `electra`: replaced-token detection (Clark et al., 2020), bidirectional attention.
    - A generator, a smaller masked LM (hidden size `--gen_hidden`, default `--hidden` / 2; same layers and heads),
      predicts the masked tokens (`--mlm_prob`). Each masked token is replaced by a token sampled from its
      prediction (never a special token).
    - The model itself, the discriminator, predicts for every token of the formula whether it was replaced. A sampled
      token identical to the original one counts as original. Its output layer has a single output (the logit of
      "replaced").
    - Loss: generator loss + `--disc_weight` (default 50) × discriminator loss; both networks are trained together.
      They don't share their embeddings, so the discriminator's embeddings only come from its own objective.
- **Network:**
  - learned token and position embeddings, then a `torch.nn.TransformerEncoder` with `--layers` layers (default 2),
    hidden size `--hidden` (default 128), `--heads` attention heads (default 4) and feed-forward size 4 × hidden;
  - a linear output layer, not tied to the input embeddings (`electra`: one output per position);
  - the maximum length is the length of the longest formula of the dataset.
- **Training data per epoch:** `len(train)` formulas drawn with replacement, uniformly, or, with `--r_bias`
  (**reporting bias**), with probabilities proportional to `probs ^ --bias_power`: sentences true in every world have
  weight 0, and the more alternative (or reference) worlds a sentence is false in (the more informative it is), the
  more often it is drawn.
- **Optimization:** AdamW, learning rate `--lr` (default 3e-3), batch size `--batch_size` (default 128), seed `--seed`
  (initialization and sampling).
- **Early stopping:**
  - after each epoch, the loss is computed on `dev_t`, with masks drawn once for all the epochs (`electra`: the
    combined loss, with the replacements sampled with the same seed at each epoch);
  - each epoch without improvement halves the learning rate;
  - training stops after `--patience` (default 5) such epochs, or after `--epochs` epochs (default 10).
- **Output:** `model/<name>/`, where the name encodes the main hyperparameters, e.g.
  `128bs_30e_128hl_4h_2l_polish_fol_seed0_u0` (`_gpt` and `_electra` mark the architecture; Polish-notation models are marked `_polish`, so that they cannot
  overwrite the infix models trained before Polish notation became the default). It contains:
  - `epoch_<k>.pt`: a checkpoint per epoch (`electra`: of the discriminator; the generator's are in
    `generator_epoch_<k>.pt`);
  - `history.pkl`: the losses and the best epoch (`--epoch best` in the analysis scripts);
  - `params.pkl`: the model parameters and all the command-line arguments;
  - `vocab.pkl`, `loss_plot.png`.

## Analyses

### Representations and probing

- `reps.py` computes the representation of each formula of a set (`--dataset_name`, e.g. `dev_t`, `dev_f`): the mean
  of the hidden states of its tokens (`mean`), the `[CLS]` hidden state (`--cls`), or the hidden state of the last
  position, `[EOS]` (`--last`, GPT-style models). They are saved in `reps/<model>/<epoch>/<type>/<dataset>/`. With
  `--alt_world k` (PL only), the same indices are decoded in the alternative world k.
- `probe.py` trains an MLP probe to classify the representations as true or false: in the actual world (`--task 1`)
  or in an alternative world (`--task 2`, PL). It reports the accuracy and the online (MDL) code length of the labels,
  in `probe_results/`.
- `plot.py`: t-SNE of the true and false representations.

### Embeddings

- `plot_letters.py` (PL, bigram models): t-SNE of the embeddings of the letters.
- `plot_preds_fol.py` (FOL): t-SNE of the embeddings of the predicates, and the overlap of the extensions of pairs of
  predicates vs. the similarity of their embeddings, per arity.

### Unique witnesses (FOL)

- `filter_uw_fol.py` keeps the `dev_t` formulas that have an existential quantifier with a unique witness (removing
  the quantifier leaves a formula satisfied by exactly one individual), and records the character positions of the
  bound variable. `filter_uw_fol2.py` works per variable occurrence instead: it keeps the occurrences such that
  exactly one individual keeps the formula true when it replaces this occurrence only. Both write
  `dataset/<name>/dev_data.pkl`.
- `plot_convar_fol.py`: t-SNE of the hidden states at these positions, colored by the witness (char tokenization;
  the positions are converted to the model's notation). For GPT-style models, the hidden state at a variable only
  depends on what precedes it.

### Do the models know their world? Minimal pairs (FOL)

`minimal_pairs.py --models <model> [<model> ...]` scores the models on pairs φ / ¬φ: exactly one of them is true in
any world, and a model that knows its world should give the true one the higher probability.
- **Score of a model for φ:** Δ = log p(φ) − log p(¬φ): the log-probability for GPT-style models, the
  pseudo-log-likelihood (each token masked in turn) for BERT-style models, and for ELECTRA-style models the
  log-probability, according to the discriminator, that no token was replaced (Σ log(1 − P(replaced))).
- **Measure:** the AUC of Δ as a predictor of the truth of φ in a world. AUC is insensitive to a constant offset, so
  the fact that ¬φ is longer than φ doesn't matter. 0.5 means no knowledge of that world.
- **Grid:** models trained on datasets generated with `--worlds_from` share their language, so they are scored on the
  same formulas against each world. The diagonal (each model against its own world) should beat the rest; the
  own-world advantage is the AUC against the own world minus the mean AUC against the others.
- **Formulas:** depths uniform in `[--min_depth, --max_depth]` (by default up to the maximum depth of the datasets
  minus 1, so that ¬φ is in the training distribution). A φ is excluded if φ or ¬φ is in a training set, and, unless
  `--all_formulas`, if it has the same truth value in all the worlds.
- **Significance:** a permutation test over the assignments of the worlds to the models (with 4 models, 24
  assignments, so p ≥ 1/24). This accounts for the differences between models, which a resampling of the formulas
  (also reported) ignores.
- **Control:** `--untrained` scores the untrained models.
- **Output:** `probe_results/minimal_pairs_<model>.json`.

### Individuals in the predicate encodings (FOL)

Do the individuals of the world show up in the static encodings of the unary predicates?

- `unary_worlds.py --folder_name <dataset>` shows the extension matrix of the actual world: one row per unary
  predicate, one column per individual. Individuals that satisfy the same unary predicates cannot be told apart and
  are merged.
  - For worlds with only unary predicates, it also shows which possible individuals the true sentences cannot rule
    out, as a function of the number of predicates applied to the same variable, and with the sets of predicates
    actually applied together in the training sentences.
- `individuals_from_embeddings.py --models <model> [<model> ...]` tests whether the input embedding (or output vector)
  of each unary predicate is close to the sum of one vector per individual of its extension (E ≈ b + M W). It needs
  a token per predicate: char tokenization (or bigram in infix notation, with the token `A(`).
  - **Check first** that the models know their world: on the true sentences of each dataset, the model trained on it
    should predict the predicates better than models trained on other worlds.
  - **Score:** leave-one-predicate-out R² of the regression of the vectors on the extensions.
  - **Controls:** the other worlds (models trained on datasets generated with `--worlds_from` share the predicates and
    the worlds), shuffled extensions (permutation test), extension sizes only, untrained models.
  - **Also:** the PCA spectrum of the vectors against the expected dimension.
  - ELECTRA-style models: only the input embeddings (the discriminator has no output vectors), and no masked-predicate
    check (use `minimal_pairs.py`).
  - **Output:** the results in `probe_results/individuals_<model>.json`, the plots (spectra, biplots, one panel per
    individual) in `plots/individuals/<model>/`.

## Output folders

`dataset/`, `model/`, `reps/`, `probe_results/` and `plots/` are created next to the scripts. Git ignores them,
together with all `.pkl`, `.pt` and `.png` files: they can all be regenerated from the code, the command-line
arguments and the seeds.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests check, among other things:
- that the enumerations are bijections, by comparison with a brute-force enumeration;
- the semantics of the formulas;
- the unique-witness filters;
- the vocabularies, notations and tokenizations (including that Polish strings parse back to the formulas);
- the training objectives of the three architectures;
- the analyses of `unary_worlds.py` and `individuals_from_embeddings.py`, on synthetic data;
- the log-probabilities and pseudo-log-likelihoods of `minimal_pairs.py`, against a naive computation.
