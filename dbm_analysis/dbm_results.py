import os

import pandas as pd


GUESSING_MODELS = ["nll_rand_guess", "nll_bias_guess"]
GCC_MODELS = ["nll_gcc_eq_0", "nll_gcc_eq_1", "nll_gcc_eq_2", "nll_gcc_eq_3"]
GROUP_COLS = ["context", "subject", "session", "phase", "block", "probe_condition"]


def classify_model(
    model,
    procedural_definition="glc",
    procedural_models=None,
    rule_based_models=None,
):
    """Assign a DBM to guessing, procedural, or rule-based families."""
    if model in GUESSING_MODELS:
        return "guessing"
    if procedural_models is not None and model in procedural_models:
        return "procedural"
    if rule_based_models is not None and model in rule_based_models:
        return "rule-based"
    if procedural_models is not None and rule_based_models is not None:
        raise ValueError(f"Model has no class assignment: {model}")
    if model.startswith("nll_unix") or model.startswith("nll_uniy"):
        return "rule-based"
    if model.startswith("nll_gcc_eq"):
        return "procedural" if procedural_definition == "glc_gcc" else "rule-based"
    if model.startswith("nll_glc"):
        return "procedural"
    raise ValueError(f"Unknown DBM model: {model}")


def load_best_dbm_fits(
    path=None,
    context="lab",
    model_set="with_gcc",
    procedural_definition="glc",
    include_models=None,
    exclude_models=None,
    procedural_models=None,
    rule_based_models=None,
):
    """Load the lowest-BIC DBM for every participant/session/block group.

    No participant/session groups are excluded based on their winning model.
    """
    if model_set not in {"with_gcc", "no_gcc"}:
        raise ValueError("model_set must be 'with_gcc' or 'no_gcc'")
    if procedural_definition not in {"glc", "glc_gcc"}:
        raise ValueError("procedural_definition must be 'glc' or 'glc_gcc'")
    if include_models is not None and exclude_models is not None:
        overlap = sorted(set(include_models) & set(exclude_models))
        if overlap:
            raise ValueError(f"Models cannot be both included and excluded: {overlap}")
    if procedural_models is not None and rule_based_models is not None:
        overlap = sorted(set(procedural_models) & set(rule_based_models))
        if overlap:
            raise ValueError(
                f"Models cannot be both procedural and rule-based: {overlap}"
            )
    if context not in {"lab", "home"}:
        raise ValueError("context must be 'lab' or 'home'")
    path = path or f"dbm_fits/dbm_results_{context}_blocks.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(f"DBM results file not found: {path}")

    dbm = pd.read_csv(path)
    if "context" not in dbm.columns:
        dbm["context"] = context
    required = set(GROUP_COLS + ["model", "bic", "n_trials"])
    missing = required - set(dbm.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    dbm["subject"] = dbm["subject"].astype(int)
    dbm["session"] = dbm["session"].astype(int)
    dbm["probe_condition"] = dbm["probe_condition"].astype(str)
    dbm["bic"] = dbm["bic"].astype(float)

    available_models = set(dbm["model"].unique())
    for label, models in [
        ("included", include_models),
        ("excluded", exclude_models),
        ("procedural", procedural_models),
        ("rule-based", rule_based_models),
    ]:
        if models is not None:
            unknown = sorted(set(models) - available_models)
            if unknown:
                raise ValueError(f"Unknown {label} models: {unknown}")

    if include_models is not None:
        dbm = dbm.loc[dbm["model"].isin(include_models)].copy()
    if exclude_models is not None:
        dbm = dbm.loc[~dbm["model"].isin(exclude_models)].copy()
    if model_set == "no_gcc":
        dbm = dbm.loc[~dbm["model"].isin(GCC_MODELS)].copy()
    if dbm.empty:
        raise ValueError("No models remain after applying model filters.")

    bic_by_model = dbm.groupby(GROUP_COLS + ["model"], as_index=False)["bic"].min()
    minimum = bic_by_model.groupby(GROUP_COLS)["bic"].transform("min")
    tied = bic_by_model.loc[bic_by_model["bic"].eq(minimum)].copy()
    tie_info = tied.groupby(GROUP_COLS, as_index=False).agg(
        bic_tied_models=("model", lambda x: " | ".join(sorted(x))),
        bic_tie=("model", lambda x: len(x) > 1),
    )
    best = (tied.sort_values(GROUP_COLS + ["model"])
            .groupby(GROUP_COLS, as_index=False).first()
            .rename(columns={"model": "best_model", "bic": "best_bic"})
            .merge(tie_info, on=GROUP_COLS, how="left"))
    best["best_model_class"] = best["best_model"].apply(
        classify_model,
        procedural_definition=procedural_definition,
        procedural_models=procedural_models,
        rule_based_models=rule_based_models,
    )
    best["is_guessing"] = best["best_model_class"] == "guessing"
    best["is_rule_based"] = best["best_model_class"] == "rule-based"
    best["is_procedural"] = best["best_model_class"] == "procedural"
    best["is_glc"] = best["best_model"].str.startswith("nll_glc")
    best["is_gcc"] = best["best_model"].str.startswith("nll_gcc_eq")

    best["best_model_class"] = best["best_model_class"].astype("category")
    best["phase"] = best["phase"].astype("category")
    best["block"] = best["block"].astype("category")
    return best.reset_index(drop=True)
