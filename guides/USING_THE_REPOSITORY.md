# Repository guide

## Start with the presentations

The two PDFs in `docs/presentations/` are the easiest place to get the overall
story. Ashmitaa's presentation goes through the competition setup, preprocessing,
the six-stage pipeline, cross-entropy and MD-SigLIP retraining, reranking,
ensembles, and limits of the work. Krishna's presentation covers the wider set
of architectures and the team validation and holdout results.

The page exports and figures in `docs/` are there so you can find a slide and
then follow it to the relevant code or result.

## Source layout

- `src/baseline/` - d'Ascoli and neural-processing baseline packages.
- `experiments/02_inference_postprocessing/` - stitching, holdout generation,
  preprocessing, and inference scripts.
- `experiments/03_auxiliary_cross_entropy/` - auxiliary CE training scripts.
- `experiments/04_md_siglip/` - MD-SigLIP training and holdout scripts.
- `experiments/05_ensemble/` - rank ensemble, stacking, and calibration scripts.
- `experiments/06_architecture_exploration/` - additional architecture scripts
  and notebooks.
- `results/submissions/` - submission and other available output CSVs.
- `results/metadata/` - holdout metadata files.

## Running code

Several scripts have absolute paths that came from our workstations. Before
running a script:

1. Download or mount the LibriBrain data somewhere on your machine.
2. Change the dataset, cache, and checkpoint paths in the script.
3. Install the packages needed by the d'Ascoli/baseline code.
4. Check that the checkpoint architecture matches the script.
5. Run the preprocessing or holdout generation step first if the script expects
   prepared inputs.

The scripts use `PNPL_ROOT` and, where needed, `WORKSPACE_ROOT` instead of
machine-specific absolute paths:

```bash
export PNPL_ROOT=/path/to/your/pnpl-workspace
export WORKSPACE_ROOT=/path/to/your/workspace
export LIBRIBRAIN_DEEP_PATH=/path/to/libribrain_deep
export LIBRIBRAIN_BROAD_PATH=/path/to/libribrain_broad
```

Set only the variables needed by the script you run.

## Checkpoints

The files under `checkpoints/lfs/` are Git LFS pointers. The checkpoint names
and hashes are listed in `checkpoints/CHECKPOINT_MANIFEST.csv`. The pointers
do not contain the model weights.

Large checkpoint objects are not included in this GitHub repository. They need
to be downloaded or uploaded to another approved checkpoint host because some
individual files are several GB and may exceed GitHub repository/release
limits. Verify actual objects with `CHECKPOINT_MANIFEST.csv` and do not replace
a checkpoint silently.

## Results

Submission and metadata files are in `results/`. The presentation numbers and
the numbers in the README are presentation records. The CSV files here are
available run outputs, but they are not necessarily enough to reproduce every
reported result exactly.
