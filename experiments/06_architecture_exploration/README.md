# Additional architecture experiments

This folder has the additional MSNN, d'Ascoli 100 Hz, and Conformer work from
the project. Krishna's presentation covers the 50 Hz MSNN/d'Ascoli runs, 100 Hz
models, word specialists, dual-head MSNN, sentence d'Ascoli, and geometry/MHA
experiments.

The MSNN source included here has a spatial filter, dilated-residual temporal
stack, attention pooling, and dual embedding/class heads. Before using that
code for another run, check the training details and assumptions against the
presentation and the original experiment.

A few scripts and notebooks still have paths from the workstations we used.
Change those paths before trying to run anything.
