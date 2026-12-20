# Paths used by `code/`

`code/convert_bids.py` has no absolute paths. Its inputs and outputs are command-line arguments or environment variables:

| name | what it is |
|---|---|
| `<osf_jaq8e_dir>` (first argument) | the downloaded OSF project folder containing `PreprocessedSEEG/` (replace `<PATH_TO_DATA>` with its location) |
| `<out_tree>` (second argument) | output BIDS directory |

`code/bids_io_helpers.py` takes all of its paths from its callers.
