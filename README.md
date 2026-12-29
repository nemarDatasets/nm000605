[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000605-blue)](https://doi.org/10.82901/nemar.nm000605)

# SEEG_linear_phase_property: Preprocessed intracranial SEEG recordings of speech envelope tracking in Heschl's gyrus and superior temporal gyrus

The original source files are not part of this NEMAR copy: `sourcedata/` was removed on 2026-12-25. They remain available from the OSF project (https://osf.io/jaq8e/).

NEMAR BIDS release of OSF project osf.io/jaq8e (SEEG_linear_phase_property). The OSF project states the licence "CC-By Attribution 4.0 International" (CC-BY-4.0).


## Citation and contact

Data: Yaoyao Wang, Dengchang Wu, Nai Ding, Jiajie Zou, Yuhan Lu, Yuehui Ma, Xing Zhang, Wenyuan Yu, Kang Wang. "SEEG_linear_phase_property". OSF, https://osf.io/jaq8e/, doi:10.17605/OSF.IO/JAQ8E. Note: The OSF registry entry lists the single OSF registry creator "Wenyuan" (https://osf.io/kgv7t; co-author Wenyuan Yu); `dataset_description.json` `Authors` credits all nine authors of the associated *Cortex* 186:1–10 (2025) paper (`doi:10.1016/j.cortex.2025.02.015`).

Paper: "Linear phase property of speech envelope tracking response in Heschl's gyrus and superior temporal gyrus", Cortex 186:1-10 (2025), doi:10.1016/j.cortex.2025.02.015.

## Source
- OSF project "SEEG_linear_phase_property" (https://osf.io/jaq8e/): "data and code associated with the paper titled 'Linear
  phase property of speech envelope tracking response in Heschl's gyrus and superior temporal gyrus' (accepted in Cortex)".
  Licence on the OSF project: "CC-By Attribution 4.0 International". DOI: 10.17605/OSF.IO/JAQ8E. OSF projects carry no
  version number; `SourceDatasets` gives the project's last-modified date, 2025-03-11.
- Release README: "TMP-subj[i]_pre.mat: SEEG signal of contacts without epileptic spikes for subject i";
  "TMP-subj[i]_pre_cut.mat: SEEG signal of contacts with epileptic spikes for subject i. Note: Not all subjects have epileptic
  spikes"; "ENV_low_fullwave.mat: Concatenated envelope of 8 trials"; "H-ec_brain-new.mat: Information about all contacts".

## Contents
- 19 participants (`sub-NN` = release subject number; subjects 6, 12 and 15 are not in the release), one run each
  (`task-speech`), 25.1750 h in total. PREPROCESSED by the authors, not raw.
- Sampling rate: 128 Hz. The release does not state it for the SEEG arrays. Every array has exactly as many samples as the released
  speech envelope (`fs` = 128 in ENV_low-fullwave.mat), and the 8 trial durations in ENV_duration.mat sum to that length at
  128 Hz, so the runs are written at 128 Hz.
- Channels per run (`channels.tsv`, including the `ENV` channel): 72 to 177; 2,553 channel rows across the 19 runs (exact counts: 72, 75, 105, 112, 116, 119, 121, 125, 127, 133, 140, 146, 154, 155, 157, 168, 175, 176, 177 — matching `derivatives/neuralreport/summary.json`).
- Each run = the 8 speech trials concatenated by the authors (discontinuous at trial boundaries; `events.tsv` gives the trials).
  Channels: contacts of `_pre` (status good) followed by contacts of `_pre_cut` (status bad, "epileptic spikes"), then `ENV`
  (MISC) = the released speech envelope (same stimulus for every subject). Names and coordinates come from H-ec_brain-new.mat
  for all 19 subjects (its rows match the data rows for every subject). Coordinates are as released (space not stated).
- Values: float32 of the release float64 (relative error <= 6e-8, code/precision_report.json).
- Flat (constant) spans: some spans are flat on all contacts, as released.
- Missing values: 136 channels in 10 recordings contain missing values (NaN), in 0.3 % to 53 % of their samples: `sub-02` (40), `sub-08` (6), `sub-11` (5), `sub-16` (17), `sub-17` (13), `sub-18` (27), `sub-19` (2), `sub-20` (4), `sub-21` (3), `sub-22` (19). These are exactly the channels with status `bad`; no other channel has missing values. Replace or skip them before filtering.

## Not included

From the OSF project, the `PreprocessedSEEG` signals, speech envelope, trial durations and contact table were converted. The
release MAT files, the authors' `Analysis` and `Materials` folders (analysis code, figure data, stimulus-playing script) and
the two release README files are not included here; obtain them from the OSF project.

## Ethics

From *Cortex* 186:1–10 (2025), doi:10.1016/j.cortex.2025.02.015:

> "The written informed consent was provided by all participants. The study was approved by the Ethics Committee of the First Affiliated Hospital, School of Medicine, Zhejiang University (Reference Number: 2017-326)."

## Directory layout

```
LICENSE                          CC-BY-4.0 legal code
CHANGES                          version history
dataset_description.json         BIDS metadata
README                           this file
participants.tsv, participants.json
task-speech_events.json          column descriptions for events.tsv
.bidsignore, .gitignore, .gitattributes, .github/, .nemar/   repository and NEMAR platform files
code/                            conversion script, helpers and QC reports (see code/README.md)
sub-01 ... sub-22                one folder per participant (19 folders; subjects 6, 12 and 15 absent)
                                 sub-NN/ieeg/: _ieeg.eeg/.vhdr/.vmrk/.json, _channels.tsv, _events.tsv,
                                 _space-Other_electrodes.tsv/.json, _space-Other_coordsystem.json
derivatives/neuralreport/        NeuralReport QC summary (report.html, summary.json, README.md, dataset_description.json)
```

## Cohort and release history notes

- Shared participants: 18 of the 19 participants are also in NEMAR dataset nm000448, which holds raw recordings and MRI. This dataset holds the authors' processed version at 128 Hz. The participant labels differ between the two, so count these 18 people only once when you use both. This release keeps the participant numbering (`sub-01`..`sub-22`, 19 subjects) and structure of the OSF `jaq8e` project and gives no mapping between the labels.
- Release history: this repository has no Git tags or GitHub releases. Pre-curation commits remain only in git history (without rewriting repository history) and are excluded from the published dataset snapshot, which ships solely from the current `main` tree.

## At a glance

- 19 participant(s); task(s): speech (conversion preserves the release structure).
