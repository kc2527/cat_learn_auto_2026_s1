"""Recreate the 2026 behavioural accuracy/RT thesis figure.

Location
--------
Keep this script in ``masters_thesis/figures/figure_scripts``. It reads the
raw behavioural CSV files from the sibling project directory and writes
``2026_acc_rt.png`` to the parent ``figures`` directory.

To rerun
--------
From the ``figure_scripts`` directory, run:

    MPLBACKEND=Agg .venv/bin/python 2026_acc_rt.py

Analysis details
----------------
This script reproduces the data loading, trial exclusions, participant
exclusions, RT filter (200–5,000 ms), and participant-session aggregation in
``code/behavioural_results.py``. It then retains training trials only. It
includes participant 594 and excludes the pre-specified non-learners 2, 189,
and 639.
"""

from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_FIGURES_DIR = SCRIPT_DIR.parent
UNIVERSITY_DIR = SCRIPT_DIR.parents[3]
PROJECT_ROOT = UNIVERSITY_DIR / 'projects' / 'cat_learn_auto_2026_s1'
HOME_DATA_DIR = PROJECT_ROOT / 'at_home_data'
LAB_DATA_DIR = PROJECT_ROOT / 'behavioural_data'
OUTPUT_PATH = THESIS_FIGURES_DIR / '2026_acc_rt.png'


def load_lab_data():
    records = []
    excluded_file = 'sub_875_sess_004_part_001_date_2026_04_24_data (1).csv'
    for participant_dir in LAB_DATA_DIR.iterdir():
        if not participant_dir.is_dir():
            continue
        for data_path in participant_dir.glob('*.csv'):
            if data_path.name == excluded_file:
                continue
            data = pd.read_csv(data_path)
            if data_path.name == 'sub_444_sess_001_part_001_date_2026_05_24_data.csv':
                data['subject_id'] = 594
                data['session_num'] = 4
            if data_path.name == 'sub_594_sess_003_part_001_date_2026_05_29_data.csv':
                data['session_num'] = 5
            data['f_name'] = data_path.name
            records.append(data)
    return pd.concat(records, ignore_index=True)


def load_home_data():
    training_records = []
    for participant_dir in HOME_DATA_DIR.iterdir():
        if not participant_dir.is_dir():
            continue
        for data_path in participant_dir.glob('*.csv'):
            if 'task_cp_' in data_path.name:
                continue
            # Participant 943's relabelled duplicate session is excluded.
            if data_path.name == 'sub_943_sess_006_part_001_date_2026_04_29_data.csv':
                continue
            data = pd.read_csv(data_path)
            if int(data['session_num'].iloc[0]) != 17:
                data['f_name'] = data_path.name
                training_records.append(data)
    return pd.concat(training_records, ignore_index=True)


def prepare_training_data():
    lab_data = load_lab_data()
    home_data = load_home_data()
    block_size = 25

    # Recombine participant 875's interrupted first lab session.
    first_file = 'sub_875_sess_001_part_001_date_2026_04_03_data (1).csv'
    second_file = 'sub_875_sess_001_part_002_date_2026_04_03_data.csv'
    p875 = pd.concat([
        lab_data.loc[lab_data['f_name'].eq(first_file) & lab_data['phase'].eq('train')].head(10),
        lab_data.loc[lab_data['f_name'].eq(second_file)],
    ], ignore_index=True)
    lab_data = lab_data.loc[~lab_data['f_name'].isin([first_file, second_file])]
    lab_data = pd.concat([lab_data, p875], ignore_index=True)

    for data in (lab_data, home_data):
        data.sort_values(['subject_id', 'session_num', 'session_part', 'trial'], inplace=True)
        data.reset_index(drop=True, inplace=True)
        data['acc'] = data['cat'].eq(data['resp']).astype(int)
        data['trial'] = data.groupby(['subject_id', 'session_num']).cumcount()
        data['n_trials'] = data.groupby(['subject_id', 'session_num'])['trial'].transform('count')
        data['block'] = data.groupby(['subject_id', 'session_num'])['trial'].transform(
            lambda trials: trials // block_size
        )

    lab_data['session_num'] = lab_data['session_num'].map({1: 0.5, 2: 4.5, 3: 8.5, 4: 12.5, 5: 21})
    lab_data['session_type'] = 'In-Lab Session'
    home_data['session_type'] = 'At-Home Session'

    data = pd.concat([home_data, lab_data], ignore_index=True, sort=False)
    data['session_num'] = data.groupby('subject_id')['session_num'].rank(method='dense').astype(int)
    data.loc[data['subject_id'].eq(943) & data['session_num'].ge(8), 'session_num'] += 1
    data = data.loc[~data['subject_id'].isin([2, 189, 639])].copy()
    data = data.loc[~(
        data['session_num'].eq(1)
        & data['phase'].eq('test')
        & data['probe_condition'].eq(90)
        & ~data['subject_id'].isin([77, 303])
    )].copy()
    data = data.loc[data['rt'].between(200, 5000)].copy()
    data = data.loc[data['phase'].eq('train')].copy()

    return data.groupby(['subject_id', 'session_num', 'session_type'], as_index=False)[['acc', 'rt']].mean()


def add_panel(ax, data, measure, y_label, title, legend_location):
    palette = sns.color_palette('rocket', 6)
    session_order = ['In-Lab Session', 'At-Home Session']
    session_palette = {'In-Lab Session': palette[1], 'At-Home Session': palette[2]}
    sns.pointplot(data=data, x='session_num', y=measure, hue='session_type',
                  hue_order=session_order, errorbar='se', markers=['s', 'o'],
                  palette=session_palette, ax=ax)
    ax.set_title(title, fontsize=17, pad=10)
    ax.set_xlabel('Session Number', fontsize=15)
    ax.set_ylabel(y_label, fontsize=15, labelpad=12)
    if measure == 'acc':
        ax.set_ylim(0.74, 0.97)
        ax.yaxis.set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda value, _: f'{value * 100:.0f}')
        )
    else:
        ax.set_ylim(600, 1150)
    ax.tick_params(axis='both', labelsize=11)
    ax.legend(loc=legend_location, fontsize=10, title=None)


if __name__ == '__main__':
    training_means = prepare_training_data()
    figure, axes = plt.subplots(1, 2, figsize=(16, 8))
    add_panel(axes[0], training_means, 'acc', 'Mean Accuracy (%)',
              'Mean Accuracy Across Days per Session Type', 'upper left')
    add_panel(axes[1], training_means, 'rt', 'Mean Reaction Time (ms)',
              'Mean Reaction Times Across Days per Session Type', 'upper right')
    figure.subplots_adjust(left=0.07, right=0.985, bottom=0.13, top=0.90, wspace=0.34)
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
    plt.close(figure)
