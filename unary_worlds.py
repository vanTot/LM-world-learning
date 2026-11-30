# The individuals of a FOL world as seen through its unary predicates, and what true sentences can reveal about them.
#
# The extension matrix M of a world has one row per unary predicate and one column per individual (M[A, d] = 1 iff
# A(d) is true). The column of an individual is its "cell": the unary predicates it satisfies. There are no
# constants and no equality, so individuals with the same cell cannot be told apart and are merged into one column.
#
# In a world with only unary predicates (monadic logic), the truth value of a sentence only depends on the
# projections of the set of cells of the world on the sets of predicates applied to the same quantified variable
# (each formula is equivalent to a Boolean combination of sentences ∃x ψ(x), with ψ quantifier-free, applying the
# same predicates to x). A depth bound limits the size of these sets: with depth(atom) = 1, the body of ∃x has depth
# at most max_depth - 1, hence at most 2 ** (max_depth - 2) atoms. The functions below compute which cells (i.e.
# possible individuals) are consistent with such projections: if some cells that are not the cell of any individual
# are consistent, the true sentences of the fragment cannot rule out the existence of such individuals, and nothing
# can force a language model to recover exactly the individuals of the world.
import argparse
import itertools
import pickle
from collections import Counter

import numpy as np

from classes_fol import P, PredApp, Neg, Ex, Conj
from common import DATASET_DIR


def unary_predicates(predicates):
    # the unary predicates (P objects) among `predicates`, sorted by name
    return sorted((pr for pr in predicates if pr.arity == 1), key=lambda pr: pr._name)


def extension_matrix(world, preds, domain):
    # boolean matrix (len(preds) x len(domain)): M[i, j] = True iff preds[i](domain[j]) is true in `world`
    # world: iterable of (P, set of tuples), as saved by tf_generation_fol.py
    ext = {pred: set(tuples) for pred, tuples in world}
    return np.array([[(d,) in ext.get(pr, set()) for d in domain] for pr in preds], dtype=bool).reshape(len(preds),
                                                                                                         len(domain))


def merge_indistinguishable(M, domain):
    # Merges the identical columns of M (individuals satisfying the same unary predicates).
    # Returns (M_merged, groups): the distinct columns, in order of first occurrence, and for each of them the list
    # of the individuals of `domain` that have this column.
    columns, groups = {}, []
    for j, d in enumerate(domain):
        key = M[:, j].tobytes()
        if key not in columns:
            columns[key] = len(groups)
            groups.append([])
        groups[columns[key]].append(d)
    first = [list(domain).index(g[0]) for g in groups]
    return M[:, first], groups


def cells(M):
    # the cells (tuples of 0/1, one per predicate) of the individuals (columns) of M
    return {tuple(int(b) for b in M[:, j]) for j in range(M.shape[1])}


def depth_bound_subsets(n_preds, max_depth):
    # the sets (tuples of predicate indices) of size k = min(n_preds, 2 ** (max_depth - 2)): the predicates applied
    # to the same variable in a sentence of depth <= max_depth are a subset of one of them
    k = min(n_preds, 2 ** max(max_depth - 2, 0))
    return list(itertools.combinations(range(n_preds), k))


def consistent_cells(M, subsets):
    # The cells c (tuples of 0/1 of length M.shape[0]) whose projection on each set of predicates in `subsets` is
    # the projection of the cell of some individual of M: the largest set of cells whose projections on `subsets`
    # are those of the individuals of M. (Depth-first search, predicate by predicate; a partial cell is pruned as
    # soon as its projection on a set whose predicates are all assigned is not realized.)
    n = M.shape[0]
    allowed = {}
    for s in {tuple(sorted(s)) for s in subsets}:
        if s:
            allowed[s] = {tuple(int(b) for b in M[list(s), j]) for j in range(M.shape[1])}
    by_last = {}  # the sets to check when their last predicate gets assigned
    for s in allowed:
        by_last.setdefault(s[-1], []).append(s)
    result = []

    def dfs(prefix):
        j = len(prefix)
        if j == n:
            result.append(tuple(prefix))
            return
        for b in (0, 1):
            prefix.append(b)
            if all(tuple(prefix[i] for i in s) in allowed[s] for s in by_last.get(j, [])):
                dfs(prefix)
            prefix.pop()

    if M.shape[1] > 0:
        dfs([])
    return set(result)


def redundant_individuals(M, subsets):
    # indices of the columns of M whose projection on each set of `subsets` is also the projection of another
    # column: removing such an individual changes no projection (hence, in a monadic world, no truth value)
    redundant = []
    for j in range(M.shape[1]):
        others = [i for i in range(M.shape[1]) if i != j]
        if all(any((M[list(s), j] == M[list(s), i]).all() for i in others) for s in subsets if s):
            redundant.append(j)
    return redundant


def scope_predicate_sets(formula):
    # For each existential quantifier of a closed formula, the set of the names of the predicates applied to the
    # variable occurrences it binds (taking shadowing into account). Only meaningful with unary predicates.
    sets = {}

    def visit(f, env):  # env: variable name -> the Ex node binding it
        if isinstance(f, PredApp):
            for arg in f._args:
                if arg._name in env:
                    sets[id(env[arg._name])].add(f._pred._name)
        elif isinstance(f, Neg):
            visit(f._phi, env)
        elif isinstance(f, Ex):
            sets[id(f)] = set()
            visit(f._phi, {**env, f._v._name: f})
        elif isinstance(f, Conj):
            visit(f._phi, env)
            visit(f._psi, env)
        else:
            raise TypeError(f"Unhandled formula type: {type(f)}")

    visit(formula, {})
    return [frozenset(s) for s in sets.values()]


def maximal_sets(sets):
    # the sets of `sets` that are not strictly included in another one
    sets = set(sets)
    return [s for s in sets if not any(s < t for t in sets)]


def load_dataset_worlds(folder):
    # Returns (params, worlds) of a FOL dataset; worlds[0] is its actual world, worlds[i] its alternative world i-1.
    with open(folder / "params.pkl", "rb") as f:
        params = pickle.load(f)
    with open(folder / "act_world.pkl", "rb") as f:
        worlds = [pickle.load(f)]
    with open(folder / "alt_worlds.pkl", "rb") as f:
        worlds += list(pickle.load(f))
    return params, worlds


def format_matrix(M, preds, groups):
    header = "    " + " ".join(f"{','.join(map(str, g)):>4}" for g in groups)
    rows = [f"{pr._name:>3} " + " ".join(f"{int(b):>4}" for b in M[i]) for i, pr in enumerate(preds)]
    return "\n".join([header] + rows)


def main():
    parser = argparse.ArgumentParser(description="The individuals of the actual world of a FOL dataset, as seen "
                                                 "through its unary predicates, and whether the true sentences of "
                                                 "the dataset's fragment determine them.")
    parser.add_argument("--folder_name", required=True, help="name of the folder of the dataset")
    parser.add_argument("--world", type=int, default=0,
                        help="world of the dataset to analyse (0: actual world, i: alternative world i-1)")
    args = parser.parse_args()

    folder = DATASET_DIR / args.folder_name
    params, worlds = load_dataset_worlds(folder)
    domain = params['domain']
    predicates = [P(name, arity) for name, arity in params['predicates']]
    preds = unary_predicates(predicates)
    M, groups = merge_indistinguishable(extension_matrix(worlds[args.world], preds, domain), domain)

    print(f"{len(domain)} individuals, {len(preds)} unary predicates "
          f"(out of {len(predicates)} predicates), {len(groups)} distinguishable by the unary predicates:")
    print(format_matrix(M, preds, groups))

    if len(preds) < len(predicates):
        print("\nThe world has non-unary predicates: individuals merged above may be distinguishable by them, and "
              "the analysis of what sentences determine (monadic logic only) is skipped.")
        return
    actual = cells(M)

    print(f"\nWhat the true sentences of depth <= max_depth = {params['max_depth']} can determine:")
    k_max = len(depth_bound_subsets(len(preds), params['max_depth'])[0])
    print(f"{'k':>3} {'consistent cells not of an individual':>38} {'redundant individuals':>22}")
    for k in range(1, k_max + 1):
        subsets = list(itertools.combinations(range(len(preds)), k))
        n_spurious = len(consistent_cells(M, subsets) - actual)
        n_redundant = len(redundant_individuals(M, subsets))
        print(f"{k:>3} {n_spurious:>38} {n_redundant:>22}")
        if n_spurious == n_redundant == 0:  # (both can only decrease when k increases)
            if k < k_max:
                print(f"{'...':>3} {0:>38} {0:>22}")
            break
    print(f"(k: number of predicates applied to the same variable; at most {k_max} with this depth bound)")

    from tf_generation_fol import setup, form_le
    setup(domain, params['variables'], predicates, params['min_arity'], params['max_arity'],
          params['min_depth'], params['max_depth'], worlds[0], worlds[1:])
    with open(folder / "train.pkl", "rb") as f:
        train = pickle.load(f)
    scope_sets = [s for i in train for s in scope_predicate_sets(form_le(i, 0, []))]
    sizes = Counter(len(s) for s in scope_sets)
    print(f"\nTraining sentences: {len(train)}, quantifiers: {len(scope_sets)}; number of predicates applied to "
          f"the variable of a quantifier: " + ", ".join(f"{k}: {sizes[k]}" for k in sorted(sizes)))
    index = {pr._name: i for i, pr in enumerate(preds)}
    observed = [tuple(sorted(index[n] for n in s)) for s in maximal_sets(scope_sets)]
    spurious = consistent_cells(M, observed) - actual
    print(f"With only the sets of predicates applied together in the training sentences: "
          f"{len(spurious)} consistent cells not of an individual, "
          f"{len(redundant_individuals(M, observed))} redundant individuals "
          f"(an upper bound on what the training sentences determine).")


if __name__ == "__main__":
    main()
