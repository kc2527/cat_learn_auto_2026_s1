"""Recreate the 2025 behavioural accuracy/RT thesis figure.

Location
--------
Keep this script in ``masters_thesis/figures/figure_scripts``. It loads the
2025 raw behavioural CSV files and writes ``2025_acc_rt.png`` to the parent
``figures`` directory.

To rerun
--------
From the ``figure_scripts`` directory, run:

    MPLBACKEND=Agg .venv/bin/python 2025_acc_rt.py

Analysis details
----------------
This script reproduces the loading corrections, day exclusions, participant
exclusions (1, 14, and 18), RT filter (200–5,000 ms), and
participant-session aggregation in ``code/inspect_results_all.py``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_FIGURES_DIR = SCRIPT_DIR.parent
UNIVERSITY_DIR = SCRIPT_DIR.parents[3]
PROJECT_ROOT = UNIVERSITY_DIR / 'projects' / 'cat_learn_auto_2025_s2'
HOME_DATA_DIR = PROJECT_ROOT / 'data_home_behave'
LAB_DATA_DIR = PROJECT_ROOT / 'data_lab_behave'
OUTPUT_PATH = THESIS_FIGURES_DIR / '2025_acc_rt.png'
BLOCK_SIZE = 25

DAY_EXCLUSION_LIST = {
    'subj_002/sub_001_day_22_data.csv',
    'subj_002/sub_002_day_23_data.csv',
    'subj_008/sub_008_day_16_data.csv',
    'subj_008/sub_008_day_17_data.csv',
    'subj_008/sub_008_day_18_data.csv',
    'subj_008/sub_008_day_19_data.csv',
    'subj_008/sub_008_day_20_data.csv',
    'subj_008/sub_008_day_21_data.csv',
    'subj_019/sub_019_day_13_data.csv',
    'subj_019/sub_019_day_18_data.csv',
}


def load_home_data():
    """Load and apply the original at-home day and subject corrections."""
    training_records = []
    for subject_dir in sorted(HOME_DATA_DIR.iterdir()):
        if not subject_dir.is_dir():
            continue
        for file_path in sorted(subject_dir.iterdir()):
            relative_name = f'{subject_dir.name}/{file_path.name}'
            if not file_path.is_file() or relative_name in DAY_EXCLUSION_LIST:
                continue

            data = pd.read_csv(file_path)
            filename = file_path.name
            data['f_name'] = filename

            if filename == 'sub_003_day_19_data.csv':
                data['day'] = 19
            elif filename == 'sub_003_day_20_data.csv':
                data['day'] = 20
            elif filename in {
                'sub_006_day_22_data.csv',
                'sub_006_day_23_data.csv',
                'sub_006_day_24_data.csv',
            }:
                data['subject'] = 6
            elif filename == 'sub_015_day_01_data.csv':
                data['subject'] = 15
            elif filename == 'sub_016_day_22_data.csv':
                data['subject'] = 16
            elif filename == 'sub_017_day_17_data.csv':
                data['subject'] = 17
            elif filename == 'sub_019_day_01_data.csv':
                data['subject'] = 19
            elif filename == 'sub_019_day_24_data.csv':
                data['day'] = 24

            day_values = data['day'].unique()
            if len(day_values) != 1:
                raise ValueError(f'Expected one day in {file_path}; found {day_values}.')
            day = day_values[0]

            # Match the original script: keep this corrected day-22 file as
            # training, but omit the other dual-task/baseline recordings.
            if filename == 'sub_002_day_22_data.csv':
                training_records.append(data)
            elif day in (22, 23, 24):
                continue
            else:
                training_records.append(data)
    return pd.concat(training_records, ignore_index=True)


def load_lab_data():
    """Load and apply the original lab day corrections."""
    records = []
    for file_path in sorted(LAB_DATA_DIR.iterdir()):
        if not file_path.is_file() or file_path.name == '.DS_Store':
            continue
        data = pd.read_csv(file_path)
        if file_path.name == 'sub_003_day_401_data.csv':
            data['day'] = 403
        elif file_path.name == 'sub_015_day_15_data.csv':
            data['day'] = 215
        records.append(data)
    return pd.concat(records, ignore_index=True)


def prepare_participant_session_means():
    """Reproduce ``inspect_results_all.py`` through its ``dd_all`` table."""
    home = load_home_data().sort_values(['subject', 'day', 'trial'])
    home['acc'] = home['cat'].eq(home['resp']).astype(int)
    home['day'] = home.groupby('subject')['day'].rank(method='dense').astype(int)
    home['trial'] = home.groupby('subject').cumcount()
    home['n_trials'] = home.groupby(['subject', 'day'])['trial'].transform('count')
    home['block'] = home.groupby(['subject', 'day'])['trial'].transform(
        lambda trials: trials // BLOCK_SIZE
    )
    home['session_type'] = 'At-Home Session'
    home['plot_day'] = home['day'] + 1 + ((home['day'] - 1) // 4)

    lab = load_lab_data()
    lab['acc'] = lab['cat'].eq(lab['resp']).astype(int)
    lab['day'] = lab.groupby('subject')['day'].rank(method='dense').astype(int).map(
        {1: 0.5, 2: 4.5, 3: 8.5, 4: 12.5, 5: 21}
    )
    lab['trial'] = lab.groupby('subject').cumcount()
    lab['n_trials'] = lab.groupby(['subject', 'day'])['trial'].transform('count')
    lab['block'] = lab.groupby(['subject', 'day'])['trial'].transform(
        lambda trials: trials // BLOCK_SIZE
    )
    lab['session_type'] = 'In-Lab Session'
    lab['plot_day'] = lab['day'].map({0.5: 1, 4.5: 6, 8.5: 11, 12.5: 16, 21: 21})

    data = pd.concat([home, lab], ignore_index=True, sort=False)
    data = data.loc[~data['subject'].isin([1, 14, 18])].copy()
    data = data.loc[data['rt'].between(200, 5000)].copy()
    return data.groupby(['subject', 'day', 'plot_day', 'session_type'], as_index=False).agg(
        acc=('acc', 'mean'), rt=('rt', 'mean')
    )


def add_panel(ax, data, measure, y_label, title, legend_location):
    """Add a presentation-formatted mean ± SEM panel."""
    palette = sns.color_palette('rocket', 6)
    session_order = ['In-Lab Session', 'At-Home Session']
    session_palette = {'In-Lab Session': palette[1], 'At-Home Session': palette[2]}
    sns.pointplot(data=data, x='plot_day', y=measure, hue='session_type',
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
    means = prepare_participant_session_means()
    figure, axes = plt.subplots(1, 2, figsize=(16, 8))
    add_panel(axes[0], means, 'acc', 'Mean Accuracy (%)',
              'Mean Accuracy Across Days per Session Type', 'upper left')
    add_panel(axes[1], means, 'rt', 'Mean Reaction Time (ms)',
              'Mean Reaction Times Across Days per Session Type', 'upper right')
    figure.subplots_adjust(left=0.07, right=0.985, bottom=0.13, top=0.90, wspace=0.34)
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
    plt.close(figure)
