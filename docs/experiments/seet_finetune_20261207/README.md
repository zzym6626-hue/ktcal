# Historical SEET experiment snapshots

These files preserve the original executed scripts and machine paths. Use the portable `python -m scripts.reproduce_seet` entry point described in `TRAINING.md` to run a new experiment.

The internal split uses training sequences 0-255 for gradients and 256-319 for selection. The official 40-sequence test set is evaluated after selection. No recording/subject IDs are present in these processed HDF5 files.
