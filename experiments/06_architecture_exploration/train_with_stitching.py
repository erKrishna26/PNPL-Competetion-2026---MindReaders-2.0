import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", str(Path(PNPL_ROOT).parent))
"""
train_with_stitching.py  —  Preprocessing-aligned training for LibriBrain 2026
==============================================================================

BACKGROUND (from direct code inspection of neuralset/features/neuro.py):
-------------------------------------------------------------------------
The training framework already processes MEG data on the FULL continuous raw
.fif file (not per-word-window). The preprocessing pipeline in Meg feature:

    _get_preprocessed_data():          ← operates on full raw signal
        raw = event.read()             # loads entire .fif run
        raw.filter(0.1, 40.0)          # bandpass on full continuous signal
        raw.resample(50)               # resample full signal 250→50 Hz
        raw = RobustScaler.fit()       # normalize full signal
        # → cached as preprocessed mne.io.Raw object

    _get(event, start, duration):      ← called per-word-window
        data = raw[:, word_start:word_end]  # slice per-word window
        data -= data[:, 0:25].mean()        # baseline subtract (0–0.5 s)
        data = clamp(data, -5, 5)
        return data                         # (306, 150)

So the training IS already doing continuous-signal preprocessing. The supervisor's
question "can you try stitching the training dataset too?" is effectively:
→ The framework already does continuous filtering and resampling at the run level!

ACTUAL DOMAIN MISMATCHES (training vs holdout inference 0.67 pipeline):
----------------------------------------------------------------------
1. FILTER TYPE:
   Training:  MNE default FIR (firwin, zero-phase, linear-phase)
   Holdout:   IIR 4th-order Butterworth (method='iir', iir_params={'order':4, 'ftype':'butter'})
   Impact:    Different phase and frequency response characteristics, especially at boundaries.

2. SCALER:
   Training:  sklearn.RobustScaler().fit_transform(full_run_data) — per-run fit
              Each .fif file is normalized independently using its own local median/IQR.
   Holdout:   Pre-computed global robust_scaler_stats.pt from training corpus
              Same fixed center and scale applied across all recordings.
   Impact:    Domain shift between training scale and inference scale.

HOW THIS SCRIPT FIXES IT:
--------------------------
- Defines IIRMeg(Meg): a subclass that overrides _get_preprocessed_data
  to use IIR Butterworth filter AND global RobustScaler.
- BaseFeature.__init_subclass__ automatically registers IIRMeg in _CLASSES.
- Calls update_config_feature() to rebuild the pydantic discriminated union.
- Updates neuro config: name='IIRMeg' and scaler=None (handled by global stats).
- Sets a new infra cache version ('iir_global_v1') to avoid colliding with old FIR cache.

USAGE:
    python train_with_stitching.py
    python train_with_stitching.py --no-iir-filter     # test scaler fix only
    python train_with_stitching.py --no-global-scaler  # test filter fix only
    python train_with_stitching.py --output-dir /path/to/pnpl/pnpl_ashmitaa/runs/stitching_aligned
"""

import os, sys, copy, logging, argparse
from pathlib import Path
import typing as tp
import numpy as np
import torch
import mne
import sklearn.preprocessing

# ── Python path ────────────────────────────────────────────────────────────────
REPO = str(PNPL_ROOT) + '/dascoli-word-decoding'
for p in [REPO, f'{REPO}/neuralset', f'{REPO}/neuraltrain']:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger('train_stitching')

SCALER_PATH = str(PNPL_ROOT) + '/pnpl_ashmitaa/robust_scaler_stats.pt'
if not os.path.exists(SCALER_PATH):
    SCALER_PATH = str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/my_work_on_dascoli/robust_scaler_stats.pt'

# Global scaler arrays (cached in memory)
_G_CENTER = None
_G_SCALE = None

def load_global_scaler(path=SCALER_PATH):
    global _G_CENTER, _G_SCALE
    if _G_CENTER is None and os.path.exists(path):
        stats = torch.load(path, map_location='cpu', weights_only=False)
        _G_CENTER = stats['center'].float().numpy()
        _G_SCALE = stats['scale'].float().numpy().copy()
        _G_SCALE[_G_SCALE == 0] = 1.0
        logger.info(f"Loaded global RobustScaler from {path} (shape: {_G_CENTER.shape})")
    return _G_CENTER, _G_SCALE

# ── Import neuralset base classes ─────────────────────────────────────────────
import neuralset as ns
from neuralset.features.neuro import Meg
from neuralset.features.base import BaseFeature
from neuralset.infra import MapInfra

# ── Define IIRMeg: subclass with IIR filter + global scaler ───────────────────
class IIRMeg(Meg):
    """
    Meg with IIR Butterworth filter and global RobustScaler.
    Matches the holdout inference pipeline (0.67 submission) exactly.
    """
    name: tp.Literal["IIRMeg"] = "IIRMeg"  # type: ignore[assignment]
    use_iir: bool = True
    use_global_scaler: bool = True

    # New cache version to avoid mixing with existing FIR-based cache
    infra: MapInfra = MapInfra(
        timeout_min=120,
        gpus_per_node=0,
        cpus_per_task=10,
        version="iir_global_v1",
    )

    @infra.apply(
        item_uid=lambda e: str(e.filepath),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_preprocessed_data(
        self, events: tp.List[ns.events.Meg]
    ) -> tp.Iterator[mne.io.Raw]:
        """
        Continuous preprocessing: IIR Butterworth filter + global RobustScaler on full run.
        """
        center, scale = load_global_scaler()

        for event in events:
            raw = event.read()
            raw = raw.pick(self.pick_types, verbose=False)

            if self.filter is not None:
                raw.load_data()
                if self.use_iir:
                    # IIR 4th-order Butterworth — exactly matching 0.67 inference pipeline
                    raw.filter(
                        self.filter[0], self.filter[1],
                        method='iir',
                        iir_params={'order': 4, 'ftype': 'butter'},
                        n_jobs=self.mne_cpus,
                        verbose=False
                    )
                else:
                    raw.filter(
                        self.filter[0], self.filter[1],
                        n_jobs=self.mne_cpus,
                        verbose=False
                    )

            if self.apply_hilbert:
                raw.load_data()
                raw = raw.apply_hilbert(envelope=True)

            freq = self._output_frequency(event)
            if freq != event.frequency:
                raw.load_data()
                raw = raw.resample(freq, n_jobs=self.mne_cpus, verbose=False)

            raw.load_data()
            n_ch = raw._data.shape[0]

            if self.use_global_scaler and center is not None and scale is not None:
                # Global RobustScaler: exactly matching 0.67 inference pipeline
                c = center[:n_ch].reshape(-1, 1)
                s = scale[:n_ch].reshape(-1, 1)
                raw._data = (raw._data - c) / s
            elif self.scaler is not None:
                # Fallback: per-run sklearn scaler
                scaler = getattr(sklearn.preprocessing, self.scaler)()
                raw._data = scaler.fit_transform(raw._data.T).T

            if self.apply_proj:
                raw.apply_proj()

            yield raw


# ── Register with neuralset's discriminated union ─────────────────────────────
import neuralset.features as nf
nf.update_config_feature()


def main():
    parser = argparse.ArgumentParser(description='Train with holdout-aligned preprocessing')
    parser.add_argument('--no-iir-filter', action='store_true', help='Keep default FIR filter')
    parser.add_argument('--no-global-scaler', action='store_true', help='Keep per-run sklearn scaler')
    parser.add_argument('--output-dir', default=str(PNPL_ROOT) + '/pnpl_ashmitaa/runs/stitching_aligned')
    parser.add_argument('--n-epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()

    use_iir = not args.no_iir_filter
    use_global = not args.no_global_scaler

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Training with stitching-aligned preprocessing")
    logger.info("  IIR Butterworth filter:  %s", 'ENABLED' if use_iir else 'DISABLED (FIR)')
    logger.info("  Global RobustScaler:     %s", 'ENABLED' if use_global else 'DISABLED (per-run)')
    logger.info("  Output directory:        %s", args.output_dir)
    logger.info("  Epochs / Batch size:     %d / %d", args.n_epochs, args.batch_size)
    logger.info("=" * 60)

    if use_global:
        load_global_scaler()

    # Configure IIRMeg behavior
    IIRMeg.use_iir = use_iir
    IIRMeg.use_global_scaler = use_global

    # Import framework
    from sentence_decoding import main as sentence_main
    from sentence_decoding.grids.libribrain100 import updated_config

    cfg = copy.deepcopy(updated_config)

    CACHE = Path(args.output_dir) / "cache"
    RUN = Path(args.output_dir)
    RUN.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "sentence_decoding").mkdir(parents=True, exist_ok=True)

    cfg["infra"].update(
        workdir=None,
        cluster=None,
        mode="force",
        folder=str(RUN),
        gpus_per_node=1,
    )
    cfg["use_wandb"] = False
    cfg["cache"] = str(CACHE)
    cfg.pop("reload_checkpoint", None)
    cfg["brain_model_config"]["n_subjects"] = 40

    cfg["retrieval_metrics"] = [
        metric
        for metric in cfg.get("retrieval_metrics", [])
        if "sentence" not in metric.get("log_name", "")
    ]

    cfg["data"].update(
        cache=str(CACHE),
        data_path=str(PNPL_ROOT) + '/libribrain_data/deep_track',
        query="subject == 'LibriBrain100/0'",
        batch_size=args.batch_size,
        batch_size_eval=args.batch_size,
        num_workers=8,
    )

    # Switch neuro feature to IIRMeg
    cfg['data']['neuro']['name'] = 'IIRMeg'
    cfg['data']['neuro']['infra']['folder'] = str(CACHE / "sentence_decoding")
    cfg['data']['feature']['infra']['folder'] = str(CACHE / "sentence_decoding")

    if use_global:
        cfg['data']['neuro']['scaler'] = None

    cfg.setdefault("trainer_config", {}).update(
        n_epochs=args.n_epochs,
        lr=1.5e-4,
        patience=args.n_epochs,
        monitor="val_retrieval_acc10_vocab=libribrain50_macro_0",
    )

    import pprint
    logger.info("Final neuro config:\n%s", pprint.pformat(cfg['data']['neuro']))
    logger.info("Final trainer config:\n%s", pprint.pformat(cfg.get('trainer_config', {})))

    logger.info("Starting Experiment run...")
    experiment = sentence_main.Experiment(**cfg)
    events = experiment.data.get_events()
    loaders = experiment.data.get_loaders(events)
    logger.info("Fitting model...")
    experiment.fit(loaders["train"], loaders["val"])
    logger.info("Training completed! Results saved to %s", args.output_dir)


if __name__ == '__main__':
    main()
