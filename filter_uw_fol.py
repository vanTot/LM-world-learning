# assumes that there are more variables in the system than the maximum possible amount of Ex in the max_depth (otherwise can't substitute for unseen var)

import pickle
from pathlib import Path
import numpy as np
from classes_fol import PredApp, Neg, Ex, Conj, V, P, InterpretationFunc, Model, VarAssignment
from tf_generation_fol import form_le, setup
import argparse

def collect_var_names(formula):
    names = set()
    def visit(f):
        if isinstance(f, PredApp):
            names.update(a._name for a in f._args if isinstance(a, V))
        elif isinstance(f, Neg):
            visit(f._phi)
        elif isinstance(f, Ex):
            names.add(f._v._name)
            visit(f._phi)
        elif isinstance(f, Conj):
            visit(f._phi); visit(f._psi)
    visit(formula)
    return names

def make_fresh_name_getter(used_names, all_variable_names):
    # only draws from the generator's own alphabet (params['variables']),
    # so every fresh name is assigned a value when checking variants
    pool = iter(all_variable_names)
    def get_fresh():
        for name in pool:
            if name not in used_names:
                used_names.add(name)
                return name
        raise RuntimeError(
            "Ran out of spare variable names for deduplication; "
            "increase number_vr relative to max_depth."
        )
    return get_fresh

def deduplicate_quantifiers(formula, all_variable_names):
    # alpha-renames shadowed existentials so no bound variable name is reused
    # within the scope of another quantifier binding the same name
    used_names = collect_var_names(formula)
    get_fresh = make_fresh_name_getter(used_names, all_variable_names)

    def visit(f, active):
        if isinstance(f, PredApp):
            new_args = [active.get(a._name, a) if isinstance(a, V) else a
                        for a in f._args]
            return PredApp(f._pred, new_args)
        elif isinstance(f, Neg):
            return Neg(visit(f._phi, active))
        elif isinstance(f, Conj):
            return Conj(visit(f._phi, active), visit(f._psi, active))
        elif isinstance(f, Ex):
            vname = f._v._name
            if vname in active:
                new_v = V(get_fresh())
                new_active = {**active, vname: new_v}
                return Ex(new_v, visit(f._phi, new_active))
            else:
                new_active = {**active, vname: f._v}
                return Ex(f._v, visit(f._phi, new_active))
        else:
            raise TypeError(f"Unhandled formula type: {type(f)}")

    return visit(formula, {})

def remove_one_ex_tagged(formula):
    if isinstance(formula, PredApp):
        return [], str(formula), []

    elif isinstance(formula, Neg):
        sub_variants, sub_str, sub_binders = remove_one_ex_tagged(formula._phi)
        prefix = '(¬'
        offset = len(prefix)
        s = prefix + sub_str + ')'
        variants = [(Neg(v), removed) for v, removed in sub_variants]
        binders = [(node, idx + offset) for node, idx in sub_binders]
        return variants, s, binders

    elif isinstance(formula, Ex):
        sub_variants, sub_str, sub_binders = remove_one_ex_tagged(formula._phi)
        prefix = f'(∃{formula._v}'
        offset = len(prefix)
        bound_idx = offset - len(str(formula._v))
        s = prefix + sub_str + ')'

        variants = [(formula._phi, formula)]  # option 1: remove this quantifier
        variants += [(Ex(formula._v, sub), removed) for sub, removed in sub_variants]  # option 2: recurse

        binders = [(formula, bound_idx)] + [(node, idx + offset) for node, idx in sub_binders]
        return variants, s, binders

    elif isinstance(formula, Conj):
        left_variants, left_str, left_binders = remove_one_ex_tagged(formula._phi)
        right_variants, right_str, right_binders = remove_one_ex_tagged(formula._psi)

        left_offset = 1  # '('
        right_offset = left_offset + len(left_str) + 1  # + '∧'
        s = f'({left_str}∧{right_str})'

        variants = [(Conj(lv, formula._psi), removed) for lv, removed in left_variants]
        variants += [(Conj(formula._phi, rv), removed) for rv, removed in right_variants]

        binders = [(node, idx + left_offset) for node, idx in left_binders]
        binders += [(node, idx + right_offset) for node, idx in right_binders]
        return variants, s, binders

    else:
        raise TypeError(f"Unhandled formula type: {type(formula)}")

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

def unique_witness_positions(formula, model, variables):
    # For a closed formula, returns the list of (char_idx, witness) such that removing one existential
    # quantifier leaves a formula satisfied by exactly one domain element (the witness); the witness is
    # attributed to the quantified variable (right after "∃") and to all the occurrences it binds.
    # Character positions refer to str(formula) (the deduplicated formula has the same length since
    # renaming only uses names from `variables`, which must all have the same length).
    assert len({len(name) for name in variables}) <= 1, "variable names must all have the same length"
    f = deduplicate_quantifiers(formula, variables)  # alpha-rename shadowing quantifiers (needed to remove one Ex safely)
    variants, _, _ = remove_one_ex_tagged(f)
    positions = bound_positions(f)

    v_objs = [V(name) for name in variables]
    results = []
    for variant, removed_node in variants:
        true_count = 0
        witness = None
        for i in sorted(model.domain):
            # Only the removed variable is free in `variant`, so assigning every variable to i is enough.
            if variant.check(model, VarAssignment({var: i for var in v_objs})):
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
    # the outcome. dedup runs once per idx, right before filtering.
    for idx in dev_true_indices:
        total_processed += 1

        unique_witness_results = unique_witness_positions(form_le(idx, 0, []), model, variables)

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