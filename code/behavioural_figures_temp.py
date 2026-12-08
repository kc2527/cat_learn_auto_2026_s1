"""Temporary script for presentation-ready, training-only behavioural figures.

This script reuses the data-loading and cleaning steps from
``behavioural_results.py`` without changing that analysis file.  It excludes
probe/test trials before calculating participant-session means.
"""

from pathlib import Path
import os


SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)

# Execute only the setup and cleaning section of the main behavioural analysis.
# Keeping the shared preparation code here avoids maintaining a second copy.
source_path = SCRIPT_DIR / 'behavioural_results.py'
source = source_path.read_text()
setup_marker = '# NOTE: Figure --- accuracy across all session types'
setup_source, marker, _ = source.partition(setup_marker)
if not marker:
    raise RuntimeError(f'Could not find setup marker in {source_path.name}.')
exec(compile(setup_source, str(source_path), 'exec'))


# Exclude probes/test trials and participant 594 before participant-session
# means are calculated.
d_train = d_all.loc[d_all['phase'].eq('train') & d_all['subject_id'].ne(594)].copy()
dd_train = (d_train.groupby(['subject_id', 'session_num', 'session_type'],
                            as_index=False)[['acc', 'rt']].mean())
n_participants = d_train['subject_id'].nunique()

palette = sns.color_palette('rocket', 6)
session_order = ['In-Lab Session', 'At-Home Session']
session_palette = {
    'In-Lab Session': palette[1],
    'At-Home Session': palette[2],
}
figures_dir = SCRIPT_DIR.parent / 'figures'


def plot_across_days(measure, y_label, title, filename, legend_location):
    """Save a training-only session summary with mean and SEM error bars."""
    # Keep the square presentation format used by the original behavioural plots.
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.pointplot(data=dd_train,
                  x='session_num',
                  y=measure,
                  hue='session_type',
                  hue_order=session_order,
                  errorbar='se',
                  markers=['s', 'o'],
                  palette=session_palette,
                  ax=ax)

    ax.set_xlabel('Session Number', fontsize=16)
    ax.set_ylabel(y_label, fontsize=16)
    if measure == 'acc':
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=1,
                                                                              decimals=0))
    ax.tick_params(axis='both', labelsize=12)
    ax.legend(loc=legend_location, fontsize=11, title=None)
    # Centre the heading over the axes (rather than over the full canvas).
    plot_center = (0.14 + 0.97) / 2
    fig.suptitle(title, fontsize=18, x=plot_center, y=0.975)
    fig.text(plot_center, 0.91, f'n = {n_participants} · mean ± SEM',
             ha='center', va='center', fontsize=14)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.13, top=0.89)
    fig.savefig(figures_dir / filename, dpi=300, bbox_inches='tight')
    plt.close(fig)


plot_across_days('acc',
                 'Accuracy (% Correct)',
                 'Mean Accuracy Across Days per Session Type',
                 'accuracy_across_days.png',
                 'upper left')

plot_across_days('rt',
                 'Reaction Time (ms)',
                 'Mean Reaction Times Across Days per Session Type',
                 'rts_across_days.png',
                 'upper right')
