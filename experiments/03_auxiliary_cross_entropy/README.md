# Auxiliary cross-entropy experiments

These scripts add cross-entropy training over the 50-word vocabulary to the
d'Ascoli-style setup.

We tried several lambda values and saw strong validation gains in some runs.
The presentation has the peak validation and holdout numbers. Those runs did
not all transfer well to hidden holdout, so check both values and the inference
setup instead of reading validation alone.
