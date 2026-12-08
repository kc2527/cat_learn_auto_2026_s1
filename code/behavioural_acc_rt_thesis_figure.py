"""Create the two-panel behavioural accuracy and reaction-time thesis figure."""

from pathlib import Path
import os


SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_FIGURES_DIR = Path('/Users/kayla/Desktop/KC/university/writing/masters_thesis/figures')
OUTPUT_PATH = THESIS_FIGURES_DIR / '2026_acc_rt.png'
os.chdir(SCRIPT_DIR)

# Reuse the main script's shared loading and cleaning steps without changing it.
source_path = SCRIPT_DIR / 'behavioural_results.py'
source = source_path.read_text()
setup_marker = '# NOTE: Figure --- accuracy across all session types'
setup_source, marker, _ = source.partition(setup_marker)
if not marker:
    raise RuntimeError(f'Could not find setup marker in {source_path.name}.')
exec(compile(setup_source, str(source_path), 'exec'))


# Training trials only.
d_train = d_all.loc[d_all['phase'].eq('train')].copy()
dd_train = (d_train.groupby(['subject_id', 'session_num', 'session_type'],
                            as_index=False)[['acc', 'rt']].mean())

palette = sns.color_palette('rocket', 6)
session_order = ['In-Lab Session', 'At-Home Session']
session_palette = {
    'In-Lab Session': palette[1],
    'At-Home Session': palette[2],
}


def add_panel(ax, measure, y_label, title, legend_location):
    """Add a training-only mean ± SEM panel to an existing axis."""
    sns.pointplot(data=dd_train,
                  x='session_num',
                  y=measure,
                  hue='session_type',
                  hue_order=session_order,
                  errorbar='se',
                  markers=['s', 'o'],
                  palette=session_palette,
                  ax=ax)
    ax.set_title(title, fontsize=17, pad=10)
    ax.set_xlabel('Session Number', fontsize=15)
    ax.set_ylabel(y_label, fontsize=15, labelpad=12)
    if measure == 'acc':
        # Show percentage values while retaining clean numeric tick labels.
        ax.yaxis.set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda value, _: f'{value * 100:.0f}')
        )
    ax.tick_params(axis='both', labelsize=11)
    ax.legend(loc=legend_location, fontsize=10, title=None)


# Two near-square panels, retaining the visual style of the single-panel plots.
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
add_panel(axes[0],
          'acc',
          'Mean Accuracy (%)',
          'Mean Accuracy Across Days per Session Type',
          'upper left')
add_panel(axes[1],
          'rt',
          'Mean Reaction Time (ms)',
          'Mean Reaction Times Across Days per Session Type',
          'upper right')

fig.subplots_adjust(left=0.07, right=0.985, bottom=0.13, top=0.90, wspace=0.34)
THESIS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
plt.close(fig)
