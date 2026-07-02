# Reproducibility guide

## 1. Prepare the directory structure

```bash
mkdir -p data/zips data/csv cache/images runs figures
```

Place public SRRL/MIDC files into:

```text
data/zips/       # daily ASI ZIP files
data/csv/        # monthly GHI and ASI cloud metadata CSV files
```

## 2. Data preparation check

```bash
python code/espikex_deterministic_7months_colab_journal.py     --project_dir .     --variant v2     --prepare_only
```

## 3. Deterministic experiments

```bash
python code/espikex_deterministic_7months_colab_journal.py     --project_dir .     --variant v1     --mode all_journal     --seeds 0 1 2

python code/espikex_deterministic_7months_colab_journal.py     --project_dir .     --variant v2     --mode all_journal     --seeds 0 1 2
```

## 4. Probabilistic experiments

```bash
python code/espikex_probabilistic_7months_colab.py     --project_dir .     --variant v2     --mode all_prob     --seeds 0 1 2     --batch_size 128
```

## 5. Event-encoding figure

```bash
python code/generate_asi_event_example_colab.py     --project_dir .     --theta 0.08     --day 20260516
```

## Default months

```text
2025-08, 2025-09, 2025-11, 2026-01, 2026-02, 2026-04, 2026-05
```

## Default settings

- Train/validation/test split: chronological 70/15/15.
- Forecast horizons: 10, 20, 30, and 60 minutes.
- DVS-style event threshold: theta = 0.08.
- Spiking simulation steps: 4.
- Optimizer: AdamW.
- Early stopping patience: 10 epochs for main training.
- Seeds: 0, 1, and 2.
