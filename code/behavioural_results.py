import numpy as np
import scipy
import pingouin as pg
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from util_func_dbm import *

dir_data = '../at_home_data'
dir_data_lab = '../behavioural_data'

df_lab_rec = []
df_train_rec = []
df_dt_rec = []

sns.set_palette('rocket')

for fd in os.listdir(dir_data_lab):
    dir_data_lab_fd = os.path.join(dir_data_lab, fd)
    if os.path.isdir(dir_data_lab_fd):
        for fs in os.listdir(dir_data_lab_fd):
            f_full_path = os.path.join(dir_data_lab_fd, fs)
            if os.path.isfile(f_full_path) and fs.endswith('.csv'):

                # Exclude participant 875's interrupted runs from sessions 1 and 4.
                if fs not in ['sub_875_sess_001_part_001_date_2026_04_03_data (1).csv',
                              'sub_875_sess_004_part_001_date_2026_04_24_data (1).csv']:

                    df = pd.read_csv(f_full_path)

                    # subject 594 missed lab day 4 due to illness, made up
                    # session at home under id 444, changing id to 594 and
                    # session_num to 4
                    if fs == 'sub_444_sess_001_part_001_date_2026_05_24_data.csv':
                        df['subject_id'] = 594
                        df['session_num'] = 4

                    # subject 594 completed sessions across 2 lab computers
                    # throughout the experiment so relabelling 'session 3' as
                    # 'session 5'
                    if fs == 'sub_594_sess_003_part_001_date_2026_05_29_data.csv':
                        df['session_num'] = 5

                    df['f_name'] = fs
                    df_lab_rec.append(df)

# not reading in cp task
for fd in os.listdir(dir_data):
    dir_data_fd = os.path.join(dir_data, fd)
    if os.path.isdir(dir_data_fd):
        for fs in os.listdir(dir_data_fd):
            f_full_path = os.path.join(dir_data_fd, fs)
            if os.path.isfile(f_full_path) and 'task_cp_' not in fs:
                
                df = pd.read_csv(f_full_path)
                df['f_name'] = fs

                # subject 943: made an exact copy of session 2 and relabelled it
                # to session 6 -- session excluded
                if fs == 'sub_943_sess_006_part_001_date_2026_04_29_data.csv':
                    continue

                session = df['session_num'].unique()

                # training days
                if ~np.isin(session, 17):
                    df_train_rec.append(df)

                # dual task day
                if session == 17:
                    df_dt_rec.append(df)

d_lab = pd.concat(df_lab_rec, ignore_index=True)
d_home = pd.concat(df_train_rec, ignore_index=True)
d_dt = pd.concat(df_dt_rec, ignore_index=True)
  
# NOTE: create dfs
block_size = 25

d_lab = d_lab.sort_values(['subject_id', 'session_num', 'session_part',
                             'trial']).reset_index(drop=True)
d_lab['acc'] = (d_lab['cat'] == d_lab['resp']).astype(int)
d_lab['trial'] = d_lab.groupby(['subject_id', 'session_num']).cumcount()
d_lab['n_trials'] = d_lab.groupby(['subject_id', 'session_num'])['trial'].transform('count')
d_lab['block'] = d_lab.groupby(['subject_id', 'session_num'])['trial'].transform(lambda x: x // block_size)
d_lab['session_num'] = d_lab['session_num'].map({1: 0.5, 2:4.5, 3:8.5, 4:12.5, 5:21})
d_lab['session_type'] = 'In-Lab Session'

d_home = d_home.sort_values(['subject_id', 'session_num', 'session_part',
                               'trial']).reset_index(drop=True)
d_home['acc'] = (d_home['cat'] == d_home['resp']).astype(int)
d_home['trial'] = d_home.groupby(['subject_id', 'session_num']).cumcount()
d_home['n_trials'] = d_home.groupby(['subject_id', 'session_num'])['trial'].transform('count')
d_home['block'] = d_home.groupby(['subject_id', 'session_num'])['trial'].transform(lambda x: x // block_size)
d_home['session_type'] = 'At-Home Session'

# merge all dataframes inserting np.nan into columns that don't exist in a particular dataframe
d_all = pd.concat([d_home, d_lab], ignore_index=True, sort=False)
d_all['session_num'] = d_all.groupby('subject_id')['session_num'].rank(method='dense').astype(int)

# session 6 was excluded for 943, so this keeps future days in line by adding 1
d_all.loc[d_all['subject_id'].eq(943) & d_all['session_num'].ge(8), 'session_num'] += 1

# excluding known non-learners
d_all = d_all.loc[~d_all['subject_id'].isin([2, 189, 639])].copy()

# removing first session probes for 134, 213, 268, 358, 492
d_all = d_all.loc[~(d_all['session_num'].eq(1)
                  & d_all['phase'].eq('test')
                  & d_all['probe_condition'].eq(90)
                  & ~d_all['subject_id'].isin([77, 303]))].copy()

# # plotting % of trials kept at different rts
# fig, ax = plt.subplots(figsize=(8, 5))
# 
# sns.ecdfplot(data=d_all, x="rt", ax=ax)
# ax.set_xscale("log")
# ax.set_xlabel("Reaction time (ms; log scale)")
# ax.set_ylabel("Cumulative proportion of trials")
# 
# for cutoff in [150, 200, 300, 3000, 5000, 10000]:
#     ax.axvline(cutoff, linestyle="--", color="black", alpha=0.6)
# 
# plt.show()

# cut off at 5000 retains 99% of the data
# no. of trials before cut off 
before_cutoff = len(d_all)
train_before = d_all.loc[d_all['phase'].eq('train')].groupby('subject_id').size()

# aggregate data for upcoming figures
d_all = d_all.loc[(d_all["rt"] >= 200) & (d_all["rt"] <= 5000)].copy()
dd_all = (d_all.groupby(['subject_id', 'session_num', 'session_type', 'phase', 'probe_condition'],
          as_index=False)[['acc', 'rt']].mean())

# no. trials removed 
after_cutoff = len(d_all)
trials_lost = before_cutoff - after_cutoff

# % of trials dropped after rt exclusion
dropped = (trials_lost / before_cutoff) * 100

# training trials excluded by the RT cut off, per participant
train_after = d_all.loc[d_all['phase'].eq('train')].groupby('subject_id').size()
rt_exclusions = pd.DataFrame({'before': train_before,
                              'retained': train_after.reindex(train_before.index, fill_value=0)})
rt_exclusions['excluded'] = rt_exclusions['before'] - rt_exclusions['retained']
rt_exclusions['excluded_pct'] = 100 * rt_exclusions['excluded'] / rt_exclusions['before']

print('Training trials excluded by RT cut off (200–5,000 ms):')
print(rt_exclusions[['before', 'excluded', 'excluded_pct']].to_string(
    formatters={'excluded_pct': '{:.2f}%'.format}))
print('Median excluded count:', rt_exclusions['excluded'].median())
print('Excluded count range:', rt_exclusions['excluded'].min(), 'to',
      rt_exclusions['excluded'].max())
print('Median excluded percentage: {:.2f}%'.format(rt_exclusions['excluded_pct'].median()))
print('Excluded percentage range: {:.2f}% to {:.2f}%'.format(
    rt_exclusions['excluded_pct'].min(), rt_exclusions['excluded_pct'].max()))
print('Training trial totals: {:,} retained out of {:,}'.format(
    rt_exclusions['retained'].sum(), rt_exclusions['before'].sum()))
if (len(rt_exclusions) != 15 or 594 not in rt_exclusions.index or
        rt_exclusions['before'].sum() != 112940 or
        rt_exclusions['retained'].sum() != 112043):
    print('WARNING: Participant count or training trial totals differ from the reported values.')

# NOTE: Analyses --- accuracy regression
dd_regression = dd_all[dd_all['phase']=='train'].copy()
subjects = [ 77, 134, 213, 268, 303, 358, 482, 527, 594, 662, 707, 729, 875, 943, 998]

dd_regression['log_session'] = np.log(dd_regression['session_num'])

fits = []

for subject in subjects:
    participant = dd_regression.loc[dd_regression['subject_id']==subject]

    fit_accuracy = pg.linear_regression(participant['log_session'], participant['acc'])

    fit_rt = pg.linear_regression(participant['log_session'], participant['rt'])

    fit_accuracy['subject_id'] = subject
    fit_accuracy['outcome'] = 'accuracy'
    fit_accuracy['n_sessions'] = len(participant)

    fit_rt['subject_id'] = subject
    fit_rt['outcome'] = 'rt'
    fit_rt['n_sessions'] = len(participant)

    fits.append(fit_accuracy)
    fits.append(fit_rt)

fits = pd.concat(fits, ignore_index=True)

# plot individual accuracy and fitted curves
fig, axes = plt.subplots(4, 4, sharex=True, sharey=True, figsize=(16, 8))

session_markers = {'At-Home Session': 'o', 'In-Lab Session': '^'}

for ax, subject in zip(axes.flat, subjects):
    participant = (dd_regression.loc[dd_regression['subject_id']==subject].
                   sort_values('session_num').copy())

    accuracy_fit = fits.loc[(fits['subject_id'] == subject) & (fits['outcome'] == 'accuracy')]
    coefs = accuracy_fit.set_index('names')['coef']

    participant['fitted_acc'] = (coefs['Intercept'] + coefs['log_session'] *
                                 participant['log_session'])

    sns.scatterplot(
        data=participant,
        x='session_num',
        y='acc',
        style='session_type',
        markers=session_markers,
        s=45,
        legend=False,
        ax=ax
    )
    ax.plot(
        participant['session_num'],
        participant['fitted_acc'],
        color='black'
    )
    ax.set_title(f'Subject {subject}')
    ax.set_xticks([1, 6, 11, 16, 21])

fig.supxlabel('Day')
fig.supylabel('Proportion correct')
fig.tight_layout()
plt.show()

# %% NOTE: testing coefficients/slopes against 0
acc_slopes = fits.loc[(fits['outcome'] == 'accuracy') & (fits['names'] == 'log_session'), 'coef']
acc_test = pg.ttest(acc_slopes, 0)

# NOTE: Analyses --- rt regression
# plot individual rt and fitted curves
fig, axes = plt.subplots(4, 4, sharex=True, sharey=True, figsize=(16, 8))

session_markers = {'At-Home Session': 'o', 'In-Lab Session': '^'}

for ax, subject in zip(axes.flat, subjects):
    participant = (dd_regression.loc[dd_regression['subject_id']==subject].
                   sort_values('session_num').copy())

    rt_fit = fits.loc[(fits['subject_id'] == subject) & (fits['outcome'] == 'rt')]
    coefs = rt_fit.set_index('names')['coef']

    participant['fitted_rt'] = (coefs['Intercept'] + coefs['log_session'] *
                                 participant['log_session'])

    sns.scatterplot(
        data=participant,
        x='session_num',
        y='rt',
        style='session_type',
        markers=session_markers,
        s=45,
        legend=False,
        ax=ax
    )
    ax.plot(
        participant['session_num'],
        participant['fitted_rt'],
        color='black'
    )
    ax.set_title(f'Subject {subject}')
    ax.set_xticks([1, 6, 11, 16, 21])

fig.supxlabel('Day')
fig.supylabel('Response time (ms)')
fig.tight_layout()
plt.show()

# %% NOTE: testing coefficients/slopes against 0
rt_slopes = fits.loc[(fits['outcome'] == 'rt') & (fits['names'] == 'log_session'), 'coef']
rt_test = pg.ttest(rt_slopes, 0)

# NOTE: aggregate data for upcoming figures 
pal = sns.color_palette('rocket', 6)
mid3 = pal[1:4]
back2 = pal[4:6]

# NOTE: Figure --- accuracy across all session types
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(8, 8))

sns.pointplot(data=dd_all[dd_all['phase']=='train'], 
              x='session_num', 
              y='acc',
              hue='session_type', 
              errorbar=('se'), 
              palette=mid3,
              ax=ax[0, 0])

# sns.pointplot(data=dd_all[dd_all['phase']=='test'],
#               x='session_num',
#               y='acc',
#               hue='probe_condition',
#               errorbar=('se'),
#               dodge=0.25,
#               palette=back2,
#               ax=ax[0, 0])

[x.set_xticks(np.arange(0, dd_all['session_num'].max(), 1)) for x in ax.flatten()]
ax[0 ,0].set_title('Mean Accuracy Across Days per Session Type', fontsize=16)
ax[0, 0].set_xlabel('Session Number')
ax[0, 0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
ax[0, 0].set_ylabel('Accuracy (% Correct)')
ax[0, 0].legend(loc='upper left')
# plt.show()

plt.savefig('../figures/accuracy_across_days.png', dpi=300)
plt.close()

# %% plotting every participant's accuracy
dd_all['subject_id'] = dd_all['subject_id'].astype('category')

fig, ax = plt.subplots(figsize=(8, 5))

sns.pointplot(data=dd_all[dd_all['phase']=='train'],
              x='session_num',
              y='acc',
              hue='subject_id',
              palette='husl',
              errorbar=('se'),
              markersize=4,
              dodge=False,
              native_scale=True,
              zorder=1,
              ax=ax)

sns.scatterplot(data=dd_all[dd_all['phase']=='train'],
                x='session_num',
                y='acc',
                hue='subject_id',
                style='session_type',
                palette='husl',
                markers={'At-Home Session': 'o', 'In-Lab Session': '^'},
                s=120,
                legend=False,
                zorder=10,
                ax=ax)

ax.set_xticks(np.arange(1, dd_all['session_num'].max() + 1))
ax.set_xlabel('Day', fontsize=16)
ax.set_ylabel('Proportion correct', fontsize=16)
ax.legend(title='')
fig.tight_layout()
# plt.show()

plt.savefig('../figures/every_participant_acc.png', dpi=300)
plt.close()

# NOTE: Figure --- reaction time across all session types
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(8, 8))

sns.pointplot(data=dd_all[dd_all['phase']=='train'],
              x='session_num', 
              y='rt', 
              hue='session_type',
              errorbar=('se'), 
              palette=mid3, 
              ax=ax[0, 0])

# sns.pointplot(data=dd_all[dd_all['phase']=='test'], 
#               x='session_num', 
#               y='rt',
#               hue='probe_condition', 
#               errorbar=('se'), 
#               dodge=0.25,
#               palette=back2,
#               ax=ax[0, 0])

[x.set_xticks(np.arange(0, dd_all['session_num'].max(), 1)) for x in ax.flatten()]
ax[0 ,0].set_title('Mean Reaction Times Across Days per Session Type', fontsize=16)
ax[0, 0].set_xlabel('Session Number')
ax[0, 0].set_ylabel('Reaction Time (ms)')
ax[0, 0].legend(loc='upper right')
# plt.show()

plt.savefig('../figures/rts_across_days.png', dpi=300)
plt.close()

# NOTE: Figure -- calculating + plotting cost for accuracy and reaction time
# calibrated with block size of 25
test_start = (d_all['block'].where(d_all['phase'].eq('test'))
              .groupby([d_all['subject_id'], d_all['session_num']]).transform('min'))

keep = (d_all['phase'].eq('train') & d_all['block'].sub(test_start).isin([-4, -3, -2, -1]) |
        d_all['phase'].eq('test') & d_all['block'].sub(test_start).isin([0, 1, 2, 3]))

d_cost = d_all.loc[keep].copy()

dd = (d_cost.groupby(['subject_id', 'session_num', 'phase', 'probe_condition'])
      [['acc', 'rt']].mean().reset_index())

# accuracy
dd_wide_acc = (
  dd.pivot_table(
      index=['subject_id', 'session_num', 'probe_condition'],
      columns='phase',
      values='acc',
      aggfunc='mean'
  )
  .reset_index()
)

dd_wide_acc['diff_score'] = dd_wide_acc['train'] - dd_wide_acc['test']
dd_wide_acc['probe_condition'] = dd_wide_acc['probe_condition'].astype('category')
dd_wide_acc['subject_id'] = dd_wide_acc['subject_id'].astype('category')

# plot accuracy cost
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(6, 6))
sns.pointplot(data=dd_wide_acc,
              x='session_num',
              y='diff_score',
              hue='probe_condition',
              errorbar='se',
              linestyle='none',
              palette=mid3,
              dodge=True
)
plt.show()

# reaction times
dd_wide_rt = (
  dd.pivot_table(
      index=['subject_id', 'session_num', 'probe_condition'],
      columns='phase',
      values='rt',
      aggfunc='mean'
  )
  .reset_index()
)

# making it test - train to make +ve values
dd_wide_rt['diff_score'] = dd_wide_rt['test'] - dd_wide_rt['train']
dd_wide_rt['probe_condition'] = dd_wide_rt['probe_condition'].astype('category')
dd_wide_rt['subject_id'] = dd_wide_rt['subject_id'].astype('category')

# plot reaction time cost
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(6, 6))
sns.pointplot(data=dd_wide_rt,
              x='session_num',
              y='diff_score',
              hue='probe_condition',
              errorbar='se',
              linestyle='none',
              palette=mid3,
              dodge=True
)
plt.show()

# plot accuracy cost for each subject 
fig, ax = plt.subplots(1, 2, squeeze=False, figsize=(10, 5))
sns.lineplot(data=dd_wide_acc[dd_wide_acc['probe_condition'] == 90],
             x = 'session_num',
             y = 'diff_score',
             hue = 'subject_id',
             ax=ax[0, 0]
)
sns.lineplot(data=dd_wide_acc[dd_wide_acc['probe_condition'] == 180],
             x = 'session_num',
             y = 'diff_score',
             hue = 'subject_id',
             ax=ax[0, 1]
)
sns.move_legend(ax[0, 0], 'upper left', bbox_to_anchor=(1, 1))
sns.move_legend(ax[0, 1], 'upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.show()

# NOTE: Figure -- plot RT distributions for each lab day
lab_train = d_all.loc[(d_all['session_type'] == 'In-Lab Session') &
                      (d_all['phase'] == 'train')]
lab_days = [1, 6, 11, 16, 21]

fig, ax = plt.subplots(1, 5, sharex=True, sharey=True, figsize=(20, 4))
for i, day in enumerate(lab_days):
    sns.histplot(data=lab_train[lab_train['session_num'] == day],
                 x='rt', binwidth=100, binrange=(200, 5000), ax=ax[i])
    ax[i].axvline(800, color='black', linestyle='--')
    ax[i].set_title(f'Lab Day {i + 1}')
    ax[i].set_xlabel('')

ax[0].set_ylabel('Number of trials')
fig.supxlabel('Reaction Time (ms)')
plt.tight_layout()
plt.show()

# plt.savefig('../figures/rt_distributions_lab_days.png', dpi=300)
# plt.close()

# NOTE: Stats -- exact McNemar test for best whole-day lab models
# Lab fit session 5 is behavioural session 21.
dbm = pd.read_csv('../dbm_fits/dbm_results_lab_days.csv')
behavioural_subjects = sorted(d_all['subject_id'].unique())
dbm = dbm.loc[(dbm['context'] == 'lab') &
              (dbm['phase'] == 'train') &
              (dbm['block'] == 'day_train') &
              (dbm['session'].isin([1, 5])) &
              (dbm['subject'].isin(behavioural_subjects))].copy()

# Choose the model with the lowest BIC for each participant and session.
dbm = (dbm.sort_values(['subject', 'session', 'bic', 'model'])
       .drop_duplicates(['subject', 'session']))
dbm['glc'] = dbm['model'].str.startswith('nll_glc_')

session_1 = dbm.loc[dbm['session'] == 1].set_index('subject')['glc']
session_21 = dbm.loc[dbm['session'] == 5].set_index('subject')['glc']
print('Missing session 1 fits:', sorted(set(behavioural_subjects) - set(session_1.index)))
print('Missing session 21 fits:', sorted(set(behavioural_subjects) - set(session_21.index)))

paired = pd.DataFrame({'session_1': session_1, 'session_21': session_21})
paired = paired.reindex(behavioural_subjects).dropna().astype(bool)

glc_both = (paired['session_1'] & paired['session_21']).sum()
non_glc_both = (~paired['session_1'] & ~paired['session_21']).sum()
non_glc_to_glc = (~paired['session_1'] & paired['session_21']).sum()
glc_to_non_glc = (paired['session_1'] & ~paired['session_21']).sum()

print('Matched participants:', len(paired))
print('GLC in both sessions:', glc_both)
print('Non-GLC in both sessions:', non_glc_both)
print('Non-GLC in session 1, GLC in session 21:', non_glc_to_glc)
print('GLC in session 1, non-GLC in session 21:', glc_to_non_glc)

discordant = non_glc_to_glc + glc_to_non_glc
if discordant == 0:
    mcnemar_p = 1.0
else:
    mcnemar_p = scipy.stats.binomtest(non_glc_to_glc, discordant,
                                     p=0.5, alternative='two-sided').pvalue
print('Two-sided exact McNemar p value:', mcnemar_p)
