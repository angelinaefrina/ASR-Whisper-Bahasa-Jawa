# Fine-tuning results

Results from the Whisper-small Javanese ASR fine-tuning experiments.

## Running

Requires segmented audio in `data/segments/K1/`.

Run the complete fold-1 study and folds 2–5 cross-validation:

```bash
bash scripts/run_finetuning.sh all
```

Run the stages separately:

```bash
bash scripts/run_finetuning.sh fold1-grid
bash scripts/run_finetuning.sh cv 2 3 4 5
bash scripts/run_finetuning.sh aggregate
bash scripts/run_finetuning.sh plot
```

Run one fold with the locked configuration:

```bash
bash scripts/run_finetuning.sh single-fold 4
```

## Layout

```
results/finetuning/
├── README.md
├── metrics/
│   ├── fold1_experiments.csv     # one row per fold-1 configuration
│   ├── cv_folds.csv              # validation and locked-test metrics per CV fold
│   ├── cv_summary.csv            # five-fold greedy/beam summary
│   ├── decoding_comparison.csv   # greedy vs beam-5 validation/test metrics
│   └── decoding/                 # per-checkpoint predictions and JSON summaries
├── figures/                      # loss and WER/CER comparison plots
└── runs/
    └── fold<k>/<run_name>/
        ├── config.yaml           # fully resolved run configuration
        ├── run_summary.json      # metrics, timings, peak VRAM, parameter counts
        └── log_history.csv       # training and evaluation history
```

Model weights, optimizer states, TensorBoard event files, and checkpoints are not
stored under `results/`; they live under the gitignored `checkpoints/finetuning/`
directory. Each `run_summary.json` records the corresponding `best_model_dir`.