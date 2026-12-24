# MD-SigLIP experiments

This folder has our MD-SigLIP training and corrected holdout-inference scripts.

Our MD-SigLIP run used duplicate-aware positive clusters and a listwise margin
penalty. We found that the cosine scores were too compressed for the usual
checkpoint temperature, so we also tried fixed-scale and gamma calibration.
The presentation has the scores and plots from this work.
