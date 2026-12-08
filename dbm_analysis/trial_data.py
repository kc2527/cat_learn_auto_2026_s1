from pathlib import Path

import pandas as pd


# Interrupted run: retain neither its 10 training trials nor its incomplete
# 50-trial probe. Part 2 supplies the other 540 training trials and the
# complete 100-trial probe.
DROP_FILENAMES = {
    "sub_875_sess_001_part_001_date_2026_04_03_data (1).csv",
    "sub_875_sess_004_part_001_date_2026_04_24_data (1).csv",
}
HOME_EXCLUDED_SESSIONS = {17}
HOME_DROP_FILENAMES = {
    # Exact behavioural duplicate of 943/session 2; only timestamps differ.
    "sub_943_sess_006_part_001_date_2026_04_29_data.csv",
}

# Corrections to session metadata documented during data collection.
METADATA_CORRECTIONS = {
    "sub_444_sess_001_part_001_date_2026_05_24_data.csv": {
        "subject_id": 594,
        "session_num": 4,
    },
    "sub_594_sess_003_part_001_date_2026_05_29_data.csv": {
        "session_num": 5,
    },
}


def load_trial_data(data_dir="behavioural_data"):
    """Load lab data and construct DBM blocks for fitting.

    Training has eleven 50-trial blocks and the probe has two 50-trial
    blocks. The excluded 875/session-1 file contained trials 0--9,
    therefore this participant's first training block has 40 trials.
    """
    paths = sorted(Path(data_dir).rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")

    records = []
    required = {
        "subject_id", "session_num", "session_part", "trial", "phase",
        "cat", "resp", "x", "y", "probe_condition",
    }
    for path in paths:
        if path.name in DROP_FILENAMES:
            print(f"Excluding interrupted file: {path.name}")
            continue
        tmp = pd.read_csv(path)
        missing = required - set(tmp.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for column, value in METADATA_CORRECTIONS.get(path.name, {}).items():
            tmp[column] = value
        tmp["source_file"] = path.name
        records.append(tmp)

    d = pd.concat(records, ignore_index=True)
    d = d.rename(columns={"subject_id": "subject", "session_num": "session"})
    d = d.sort_values(["subject", "session", "session_part", "trial"]).copy()

    value_map = {"A": 0, "B": 1, "0": 0, "1": 1, 0: 0, 1: 1}
    d["cat"] = d["cat"].replace(value_map)
    d["resp"] = d["resp"].replace(value_map)
    valid = d["cat"].isin([0, 1]) & d["resp"].isin([0, 1])
    if (~valid).any():
        print(f"Dropping {(~valid).sum()} rows with unmapped cat/resp values.")
    d = d.loc[valid].copy()
    d["cat"] = d["cat"].astype(int)
    d["resp"] = d["resp"].astype(int)
    d["acc"] = d["cat"] == d["resp"]

    d["phase"] = d["phase"].replace({"test": "probe"})
    unexpected = sorted(set(d["phase"]) - {"train", "probe"})
    if unexpected:
        raise ValueError(f"Unexpected phase values: {unexpected}")

    d["phase_trial"] = d.groupby(["subject", "session", "phase"]).cumcount()

    # Part 2 restarted its trial numbering. Its first training observation is
    # planned trial 10, after the 10 discarded observations in part 1.
    resumed_train = (
        (d["subject"] == 875)
        & (d["session"] == 1)
        & (d["phase"] == "train")
    )
    d.loc[resumed_train, "phase_trial"] += 10

    d["block"] = pd.NA
    for number, start in enumerate(range(0, 550, 50), start=1):
        label = f"train_{number:02d}"
        d.loc[
            (d["phase"] == "train")
            & d["phase_trial"].between(start, start + 49),
            "block",
        ] = label
    for number, start in enumerate(range(0, 100, 50), start=1):
        label = f"probe_{number:02d}"
        d.loc[
            (d["phase"] == "probe")
            & d["phase_trial"].between(start, start + 49),
            "block",
        ] = label
    d = d.dropna(subset=["block"]).reset_index(drop=True)
    d["context"] = "lab"
    return d


def load_home_trial_data(data_dir="at_home_data"):
    """Load complete normal at-home sessions as six 50-trial blocks.

    CP-task files and session 17 (the dual-task session) are excluded. File
    parts are combined only when the resulting valid session has 300 trials.
    """
    paths = sorted(Path(data_dir).rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")
    required = {"subject_id", "session_num", "session_part", "trial", "phase", "cat", "resp", "x", "y", "probe_condition"}
    records, skipped = [], []
    value_map = {"A": 0, "B": 1, "0": 0, "1": 1, 0: 0, 1: 1}
    for path in paths:
        if "task_cp" in path.name:
            skipped.append((path.name, "CP task"))
            continue
        if path.name in HOME_DROP_FILENAMES:
            skipped.append((path.name, "timestamp-shifted duplicate of session 2"))
            continue
        raw = pd.read_csv(path)
        missing = required - set(raw.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        if raw["subject_id"].nunique() != 1 or raw["session_num"].nunique() != 1:
            raise ValueError(f"{path} contains multiple subjects or sessions")
        if int(raw["session_num"].iloc[0]) in HOME_EXCLUDED_SESSIONS:
            skipped.append((path.name, "dual-task session"))
            continue
        raw["source_file"] = path.name
        raw["source_row"] = range(len(raw))
        raw["cat"] = raw["cat"].replace(value_map)
        raw["resp"] = raw["resp"].replace(value_map)
        valid = raw["cat"].isin([0, 1]) & raw["resp"].isin([0, 1])
        if not valid.all():
            skipped.append((path.name, f"dropped {(~valid).sum()} invalid rows"))
        records.append(raw.loc[valid].copy())
    if not records:
        raise ValueError("No at-home files remained after task filtering")
    d = pd.concat(records, ignore_index=True).rename(
        columns={"subject_id": "subject", "session_num": "session"}
    )
    d["subject"] = d["subject"].astype(int)
    d["session"] = d["session"].astype(int)
    d = d.sort_values(["subject", "session", "session_part", "trial", "source_file", "source_row"]).copy()
    d["phase_trial"] = d.groupby(["subject", "session"]).cumcount()
    sizes = d.groupby(["subject", "session"]).size()
    complete = sizes[sizes.eq(300)].index
    incomplete = sizes[~sizes.eq(300)]
    if not incomplete.empty:
        print("Excluding incomplete at-home sessions:", incomplete.to_dict())
    d = d.set_index(["subject", "session"]).loc[complete].reset_index()
    d["cat"] = d["cat"].astype(int)
    d["resp"] = d["resp"].astype(int)
    d["acc"] = d["cat"] == d["resp"]
    d["phase"] = "train"
    d["block"] = "train_" + (d["phase_trial"] // 50 + 1).astype(str).str.zfill(2)
    condition_counts = d.groupby(["subject", "session"])["probe_condition"].nunique()
    if not condition_counts.eq(1).all():
        raise ValueError("At-home sessions must have exactly one probe-condition assignment")
    d["probe_condition"] = d["probe_condition"].astype(str)
    d["context"] = "home"
    print(f"Loaded {d.groupby(['subject', 'session']).ngroups} complete at-home sessions; skipped {len(skipped)} files.")
    return d.reset_index(drop=True)
