# Fine-tuning results

Results from the Whisper-small Javanese ASR fine-tuning experiments.

## Layout

```
results/finetuning/
├── README.md
├── fold1_experiments.csv     # one row per fold-1 configuration
├── cv_folds_2_3.csv          # validation and locked-test metrics for folds 2-3
├── figures/                  # loss and WER/CER comparison plots
└── runs/
    └── fold<k>/<run_name>/
        ├── config.yaml       # fully resolved run configuration
        ├── run_summary.json  # metrics, timings, peak VRAM, parameter counts
        └── log_history.csv   # training and evaluation history
```

Model weights, optimizer states, TensorBoard event files, and checkpoints are not
stored under `results/`; they live under the gitignored `checkpoints/finetuning/`
directory. Each `run_summary.json` records the corresponding `best_model_dir`.

The aggregate CSV is produced by:

```bash
python src/train/aggregate_results.py
```

Figures are produced by:

```bash
python src/train/plot_results.py
```
