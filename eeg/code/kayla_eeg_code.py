import mne
import numpy as np
import os
import glob
import scipy
import matplotlib.pyplot as plt
import neurokit2 as nk 
import pandas as pd
import pingouin as pg
import scipy
from mne.stats import permutation_cluster_1samp_test
import mne_icalabel

ica_count = []
name_store = []
check = []
num_bad_ch = []

dir_data_eeg = '/Users/kayla/Desktop/KC/university/2026/projects/cat_learn_auto_2026_s1/eeg/eeg_data'
f = os.path.join(dir_data_eeg, 'P268_eeg_5.bdf')
montage = mne.channels.make_standard_montage('biosemi64')

raw_scalp_channels = [f"A{i}" for i in range(1, 33)] + [f"B{i}" for i in range(1, 33)]

#  mne tutorial -- artefact detection
raw = mne.io.read_raw_bdf(f, preload=True)
raw.crop(0, 900).load_data()

# BioSemi BDF can mark auxiliary sensors as EEG by default.
# Re-label these so plotting/processing only uses scalp EEG unless explicitly requested.
raw.set_channel_types({ch: "eeg" for ch in raw_scalp_channels}, on_unit_change="ignore")
aux_channel_types = {}
for channel_name in raw.ch_names:
    if channel_name != "Status" and channel_name not in raw_scalp_channels:
        aux_channel_types[channel_name] = "misc"
raw.set_channel_types(aux_channel_types, on_unit_change="ignore")
raw.set_channel_types({"EXG1": "eog", "EXG2": "eog"})

ssp_projectors = raw.info['projs']
raw.del_proj()

eeg_channels = mne.pick_types(raw.info, eeg=True)
if len(eeg_channels) == 0:
    raise RuntimeError(
        "No EEG channels found. Restart from a fresh raw object and run channel-typing before plotting."
    )
raw.plot(
    duration=30,
    order=eeg_channels,
    n_channels=min(len(eeg_channels), 32),
    scalings="auto",
    remove_dc=False,
    title="Scalp EEG sanity check (first 900 s)",
)

fig = raw.compute_psd(tmax=np.inf, fmax=250).plot(
    average=True, amplitude=False, picks="data", exclude="bads"
)
plt.show()


# %% from jordan's code
# import
#raw = mne.io.read_raw_bdf(f, preload=True)
raw.set_channel_types({'EXG1': 'eog', 'EXG2': 'eog', 'EXG3': 'bio', 'EXG4': 'bio'})

# get events and timing
events = mne.events_from_annotations(raw)[0]
raw.pick(picks = ['eeg', 'eog'])

# get channel names
ch_names = raw.ch_names
dictionary_name_change = dict(zip(ch_names[0:65], montage.ch_names))
raw.rename_channels(dictionary_name_change)
raw.set_montage('biosemi64', on_missing = 'ignore')
ch_names = raw.ch_names

# keep record of events and names
check.append(np.unique(events[:, 2]))
# name_store.append(name)

# find bad channels
bad_index = nk.eeg_badchannels(raw, bad_threshold=0.5, distance_threshold=0.99, show=False)
bad_idx = bad_index[0]
temp = raw.get_data()
temp = temp[0:62, :]
temp_SD = np.std(temp, 1) #sd of each channel
mean_SD = np.mean(temp_SD)# Find the mean of the sds
sd_SD = np.std(temp_SD) #find the sd of the sds
sd_idx = np.where(np.abs(temp_SD)>mean_SD+sd_SD*2)[0] #and find a cutoff
bad = [ch_names[i] for i in sd_idx]
bads = np.unique(np.concatenate((bad, bad_idx)))

# marking as bad
raw.info['bads'] = bads.tolist()

eeg_channels = mne.pick_types(raw.info, eeg=True)
if len(eeg_channels) == 0:
    raise RuntimeError("No EEG channels found to plot after preprocessing.")
raw.plot(
    duration=30,
    order=eeg_channels,
    n_channels=min(len(eeg_channels), 32),
    scalings="auto",
    remove_dc=False,
    title="Scalp EEG sanity check (first 900 s)",
)
# %%
