# MindReaders 2.0 - PNPL 2026 Challenge

This is Team MindReaders 2.0's work for the 2026 PNPL / LibriBrain challenge,
where the task was to decode heard words from MEG signals. We started from the
d'Ascoli baseline and spent most of our time fixing the gap between validation
and holdout, trying retraining ideas, and checking whether ensembles helped.

Our best public-holdout BAcc@10 was 0.68210, from a 60:40 rank ensemble using
the baseline and MD-SigLIP models. We also got 0.2270 BAcc@1 (rank 40) and
1.1921 OVMI (rank 8).

This repo has the presentations, code, available result files, checkpoint
information, and a guide to moving through our experiments.

## Start here

- [Ashmitaa presentation](docs/presentations/Ashmitaa_Presentation_EE4191.pdf)
- [Krishna presentation](docs/presentations/Krishna_EE4191_Mini_Project_Decoding_words_from_MEG_Signals.pdf)
- [Repository guide](guides/USING_THE_REPOSITORY.md)
- [Results](results/)

The presentation page exports and selected presentation figures are in
[docs/presentations/](docs/presentations/) and [docs/figures/](docs/figures/).

## Repository layout

```text
docs/
  presentations/       source PDFs and numbered page exports
  figures/             presentation cutouts
experiments/
  02_inference_postprocessing/
  03_auxiliary_cross_entropy/
  04_md_siglip/
  05_ensemble/
  06_architecture_exploration/
src/
  baseline/            copied d'Ascoli / neural processing baseline packages
results/
  submissions/         available competition and experiment submissions
  metadata/            holdout and row metadata
checkpoints/
  lfs/                 Git LFS pointer placeholders
  CHECKPOINT_MANIFEST.csv
guides/
```

The experiment folders are numbered in the order we worked through them. Start
with the presentations, then move through the folders from the baseline onward.

## What the team worked on

We used the d'Ascoli model as our starting point. While checking holdout
inference, we noticed that cutting and processing each 3-second word window
separately was not the same as how the model saw continuous recordings and
whole sentences during training.

We tried to close that gap by stitching sentences back together, filtering
continuous streams, applying training-fitted scaling and baseline subtraction,
using sentence context, calibrating scores, and rescoring sentence predictions
with a language model. This six-stage pipeline took holdout BAcc@10 from about
0.45 to 0.67625 without changing model weights - a gain of about 22.6 points.

We also retrained d'Ascoli with auxiliary cross-entropy and tried MD-SigLIP.
Some retrained models looked much better on validation, but did not necessarily
hold up on holdout. We kept the failed and lower-performing runs too, because
they helped us understand what was and was not transferring.

## Baseline architecture

The baseline d'Ascoli-style model used:

| Component | Configuration |
| --- | --- |
| Input | 306 MEG channels × 150 samples (3 s at 50 Hz) |
| Spatial module | 306 → 270 features |
| Temporal CNN | 5 blocks, width 160, kernel 3, dilation period 5, skip connections, GLU; 1024-d output |
| Transformer | 16 layers, 16 heads, dimension 1024, attention dropout 0.1, rotary position embeddings |
| Targets | Frozen T5-large embeddings for the 50 vocabulary words |
| Optimiser | AdamW, learning rate 1e-4, cosine annealing to 1e-6 |
| Batch / precision | 256 per GPU, 512 total across 2 GPUs; bfloat16 where used |
| Epochs / stopping | Up to 20; patience 5 on validation BAcc@10 |

The presentation gives roughly 235 million parameters for the selected baseline
checkpoint.

Other architecture work included:

- MSNN branches with kernels 3, 9, and 25;
- 100 Hz d'Ascoli and word-specialist experiments;
- 250 Hz and 160-D dual-head MSNN models;
- sentence d'Ascoli and sentence d'Ascoli plus cross-entropy;
- isolated/shuffled centre-word d'Ascoli plus cross-entropy;
- Conformer and geometry/MHA experiments.

## Reported results

| Work | Reported result |
| --- | --- |
| Baseline, naive holdout inference | about 0.45 BAcc@10 |
| Baseline, six-stage pipeline | 0.67625 BAcc@10 |
| Auxiliary CE, lambda 0.5 | 75.83% peak validation BAcc@10; 0.63 holdout |
| Auxiliary CE, lambda 1.0 | 74.40% peak validation BAcc@10; 0.60 holdout |
| MD-SigLIP, corrected inference | 0.615 holdout |
| Baseline + MD-SigLIP rank ensemble, 60:40 | 0.68210 public holdout |

The 65:35 and 55:45 two-model ensembles were reported at 0.68113 and 0.66210.

We kept the presentation-reported numbers beside the source and available
files. They are not a claim that every old run can be reproduced exactly on
every machine.

## Presentation figures

### Six-stage inference pipeline

![Six-stage inference pipeline](docs/figures/ashmitaa_15_six_stage_inference.png)

### Pipeline gain

![Pipeline result](docs/figures/ashmitaa_17_pipeline_result.png)

### Auxiliary cross-entropy

![Auxiliary cross entropy experiment](docs/figures/ashmitaa_18_auxiliary_cross_entropy.png)

### MD-SigLIP

![MD-SigLIP experiment](docs/figures/ashmitaa_19_md_siglip.png)

### Rank ensemble

![Weighted rank ensemble](docs/figures/ashmitaa_21_rank_ensemble.png)

### Final Ashmitaa presentation results

![Final presentation results](docs/figures/ashmitaa_22_final_results.png)

### Krishna validation comparison

![Seven-model validation comparison](docs/figures/krishna_27_seven_model_validation.png)

### Team performance

![Team performance](docs/figures/krishna_28_team_performance.png)

## Data

The LibriBrain100 dataset is available from the
[LibriBrain page](https://libribrain.com/). Please use that page for dataset
access, terms, documentation, and the current download process. We did not put
the raw MEG recordings here; please follow the organiser and PNPL rules before
downloading or publishing data and model outputs.

We could not include all raw recordings or every large run artifact in this
public repository.

## Checkpoints

Some checkpoints are very large. Their names and hashes are recorded in
[checkpoints/CHECKPOINT_MANIFEST.csv](checkpoints/CHECKPOINT_MANIFEST.csv).
The files under [checkpoints/lfs/](checkpoints/lfs/) are only pointer
placeholders, not usable checkpoint downloads.

Five presentation/key checkpoints are available as split download chunks in the
[checkpoints-v1 release](https://github.com/erKrishna26/PNPL-Competetion-2026---MindReaders-2.0/releases/tag/checkpoints-v1).
Download every `*.part-*` file for the checkpoint you need, put them in one
directory, and run:

```bash
python checkpoints/assemble_checkpoints.py /path/to/downloaded/chunks /path/to/output
```

The script rejoins the chunks and verifies each reconstructed checkpoint
against [checkpoints/CHECKPOINT_MANIFEST.csv](checkpoints/CHECKPOINT_MANIFEST.csv).

## Using the repository

1. Read both presentations under [docs/presentations/](docs/presentations/).
2. Review [src/baseline/](src/baseline/) for the baseline framework.
3. Follow [experiments/02_inference_postprocessing/](experiments/02_inference_postprocessing/)
   for stitching, holdout generation, and inference.
4. Review [experiments/03_auxiliary_cross_entropy/](experiments/03_auxiliary_cross_entropy/)
   and [experiments/04_md_siglip/](experiments/04_md_siglip/) for retraining.
5. Review [experiments/05_ensemble/](experiments/05_ensemble/) for calibration
   and rank-combination experiments.
6. Inspect [results/submissions/](results/submissions/) and
   [results/metadata/](results/metadata/) for available outputs.

Some original scripts use workstation-specific absolute paths. Before running
them, update the data, cache, and checkpoint paths for your machine.

## Acknowledgement

We thank Prof. Sheetal Kalyani and the Department of Electrical Engineering,
IIT Madras, for her unwavering support and for giving us compute power. The
many hours of training and repeated experiments would not have been possible
without that support.

## License

The original MindReaders 2.0 project additions in this repository are licensed
under the Apache License 2.0. See [LICENSE](LICENSE).

The copied d'Ascoli/baseline code remains under its upstream
Attribution-NonCommercial 4.0 International license; see
[LICENSES/BASELINE_CC_BY_NC_4_0.txt](LICENSES/BASELINE_CC_BY_NC_4_0.txt).
Different license terms may apply to other copied or upstream components.
