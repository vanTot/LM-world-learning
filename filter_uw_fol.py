import pickle
from pathlib import Path
import numpy as np
from classes_fol import PredApp, Neg, Ex, Conj, V, P, InterpretationFunc, Model, VarAssignment
from tf_generation_fol import form_le, setup
import argparse

def bound_positions(formula):
    # Returns {Ex node: sorted list of character positions in str(formula)} where each list contains
    # the position of the quantified variable right after "∃" and the positions of all the variable
    # occurrences bound by *that* quantifier (and not by another quantifier using the same name,
    # e.g. in a sibling conjunct or in a shadowing quantifier).
    # Ex nodes have no __eq__, so the dict is keyed by object identity.
    result = {}

    def visit(f, env, offset):
        # env: variable name -> Ex node currently binding it; offset: position of str(f) in the full string
        if isinstance(f, PredApp):
            pos = offset + len(str(f._pred)) + 1  # after "P("
            for arg in f._args:
                if isinstance(arg, V) and arg._name in env:
                    result[env[arg._name]].append(pos)
                pos += len(str(arg)) + 1  # + ',' or ')'
            return str(f)
        elif isinstance(f, Neg):
            sub = visit(f._phi, env, offset + 2)  # '(¬'
            return f'(¬{sub})'
        elif isinstance(f, Ex):
            result[f] = [offset + 2]  # '(∃' then the variable
            prefix = f'(∃{f._v}'
            sub = visit(f._phi, {**env, f._v._name: f}, offset + len(prefix))
            return prefix + sub + ')'
        elif isinstance(f, Conj):
            left = visit(f._phi, env, offset + 1)
            right = visit(f._psi, env, offset + 1 + len(left) + 1)
            return f'({left}∧{right})'
        else:
            raise TypeError(f"Unhandled formula type: {type(f)}")

    s = visit(formula, {}, 0)
    assert s == str(formula)
    return {node: sorted(positions) for node, positions in result.items()}

WITNESS_VAR = V("__witness__")  # not in the variable alphabet, so it can never be captured by a quantifier

def substitute_free(formula, x, y):
    # Returns `formula` with the free occurrences of variable `x` replaced by variable `y`
    # (`y` must not be quantified in `formula`, which holds for WITNESS_VAR).
    if isinstance(formula, PredApp):
        return PredApp(formula._pred, [y if a == x else a for a in formula._args])
    elif isinstance(formula, Neg):
        return Neg(substitute_free(formula._phi, x, y))
    elif isinstance(formula, Conj):
        return Conj(substitute_free(formula._phi, x, y), substitute_free(formula._psi, x, y))
    elif isinstance(formula, Ex):
        if formula._v == x:  # x is rebound here: its occurrences below are not free
            return formula
        return Ex(formula._v, substitute_free(formula._phi, x, y))
    else:
        raise TypeError(f"Unhandled formula type: {type(formula)}")

def remove_one_ex_variants(formula):
    # Returns the list of (variant, Ex node) where `variant` is `formula` in which the Ex node is removed and
    # the occurrences of the variable it bound are replaced by WITNESS_VAR (the only free variable of `variant`).
    # Using a dedicated variable is equivalent to alpha-renaming shadowing quantifiers then removing the
    # quantifier, but cannot run out of fresh names.
    if isinstance(formula, PredApp):
        return []
    elif isinstance(formula, Neg):
        return [(Neg(v), node) for v, node in remove_one_ex_variants(formula._phi)]
    elif isinstance(formula, Ex):
        variants = [(substitute_free(formula._phi, formula._v, WITNESS_VAR), formula)]
        variants += [(Ex(formula._v, v), node) for v, node in remove_one_ex_variants(formula._phi)]
        return variants
    elif isinstance(formula, Conj):
        variants = [(Conj(v, formula._psi), node) for v, node in remove_one_ex_variants(formula._phi)]
        variants += [(Conj(formula._phi, v), node) for v, node in remove_one_ex_variants(formula._psi)]
        return variants
    else:
        raise TypeError(f"Unhandled formula type: {type(formula)}")

def unique_witness_positions(formula, model):
    # For a closed formula, returns the list of (char_idx, witness) such that removing one existential
    # quantifier leaves a formula satisfied by exactly one domain element (the witness); the witness is
    # attributed to the quantified variable (right after "∃") and to all the occurrences it binds
    # (character positions in str(formula)).
    positions = bound_positions(formula)
    results = []
    for variant, removed_node in remove_one_ex_variants(formula):
        true_count = 0
        witness = None
        for i in sorted(model.domain):
            if variant.check(model, VarAssignment({WITNESS_VAR: i})):
                true_count += 1
                witness = i
                if true_count > 1:
                    break
        if true_count == 1:
            for char_idx in positions[removed_node]:
                results.append((char_idx, witness))
    return results

def main():
    print("starting")
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder_name", type=str, required=True, help="name of the folder of the dataset")
    parser.add_argument("--target_count", type=int, default=1500, help="number of formulas to keep after filtering")
    args = parser.parse_args()

    folder_name = args.folder_name
    target_count = args.target_count

    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "dataset" / folder_name

    with open(data_dir / "params.pkl", "rb") as f:
        params = pickle.load(f)

    domain = params['domain']
    variables = params['variables']
    predicates_info = params['predicates']

    # Reconstruct predicate objects
    predicates = [P(name, arity) for name, arity in predicates_info]

    # Load the actual world
    with open(data_dir / "act_world.pkl", "rb") as f:
        act_world = pickle.load(f)  # list of (pred, frozenset of tuples)

    # Build the interpretation function
    p_dict = {pred: set(tuples) for pred, tuples in act_world}
    i_func = InterpretationFunc({}, p_dict)  # no constants
    model = Model(set(domain), i_func)

    with open(data_dir / "dev_t.pkl", "rb") as f:
        dev_true_indices = pickle.load(f)

    setup(domain, variables, predicates,
          params['min_arity'], params['max_arity'],
          params['min_depth'], params['max_depth'],
          act_world, [])

    print("variables from params:", variables)

    import time

    print("len(dev_true_indices):", len(dev_true_indices))
    print("len(set(dev_true_indices)):", len(set(dev_true_indices)))  # check for dupes in the source itself

    filtered_dev = []
    total_processed = 0
    t0 = time.time()

    # single deterministic sweep: idx -> formula -> model -> qualifies is a pure
    # function of idx, so repeated passes over dev_true_indices can never change
    # the outcome.
    for idx in dev_true_indices:
        total_processed += 1

        unique_witness_results = unique_witness_positions(form_le(idx, 0, []), model)

        if unique_witness_results:
            filtered_dev.append((idx, unique_witness_results))
            if len(filtered_dev) >= target_count:
                break

        if total_processed % 500 == 0:
            print(f"processed = {total_processed}, filtered_dev so far = {len(filtered_dev)}, "
                  f"elapsed = {time.time()-t0:.1f}s")

    print(f"TOTAL: {total_processed} idx processed, "
        f"{len(filtered_dev)} kept, {time.time()-t0:.1f}s elapsed")

    # save filtered data
    with open(data_dir / "dev_data.pkl", "wb") as f:
        pickle.dump(filtered_dev, f)

    print(f"Filtered dev_t: {len(filtered_dev)} formulas kept (out of {len(dev_true_indices)})")
    print(f"Saved to {data_dir / 'dev_data.pkl'}")

if __name__ == "__main__":
    main()