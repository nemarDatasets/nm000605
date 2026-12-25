# Conversion code

- `convert_bids.py`: converts the OSF jaq8e release (SEEG speech-envelope tracking, preprocessed per-subject signals) to the BIDS iEEG tree in this dataset. Usage and inputs are in its docstring; paths are listed in `PATHS.md`.
- `bids_io_helpers.py`: BIDS file-writing helpers imported by `convert_bids.py`.
- `conversion_report.json`, `precision_report.json`, `summary.json`: per-run QC written by the converter (round-trip read-back, float32 error, channel and sample counts).

`README`, `CHANGES`, `LICENSE` and `dataset_description.json` are not written by the converter; they are maintained by hand in the dataset root.

Third-party Python packages imported (not shipped): `h5py`, `mne`, `numpy`, `scipy`. Every other import resolves to the Python standard library or to a file in this `code/` folder.

The converter also writes a `sourcedata/` folder with copies of the release files. That folder is not part of this NEMAR copy.
