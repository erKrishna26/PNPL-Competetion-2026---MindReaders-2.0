# Inference and post-processing

We put the holdout stitching, preprocessing/generation, and inference scripts
in this folder. We needed these steps to make holdout processing closer to the
continuous and sentence-based signal we used during training.

The main ideas were to put word windows back in sentence order, process the
continuous stream, resample from 250 Hz to 50 Hz, scale using training
statistics, subtract the pre-stimulus baseline, clip extreme values, use
sentence context for scoring, and calibrate the final predictions.
