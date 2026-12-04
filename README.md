# OWSM v4 Low-Resource ASR Adaptation

Course project for 11-751 / 18-781.

We study how to adapt OWSM v4 to low-resource languages using full fine-tuning, LoRA, and bottleneck adapters. We compare recognition accuracy, training cost, and performance changes on other languages after fine-tuning.

## Setup

- **Model:** `espnet/owsm_v4_base_102M`
- **Target languages:** Galician (`gl_es`) and Swahili (`sw_ke`)
- **Evaluation languages:** Spanish (`es_419`) and English (`en_us`)
- **Training data:** 1 hour and the full FLEURS training split
- **Metrics:** WER, CER, trainable parameters, training time, and GPU memory

We use the same test sets and decoding settings to compare the different methods.

## Current progress

- Prepared FLEURS data manifests and fixed 1-hour subsets for both target languages, plus English and Spanish test sets.
- Verified OWSM model loading and GPU inference on native Linux with an RTX 5090 (Python 3.11, PyTorch 2.8.0+cu128, ESPnet 202511).
- Implemented a shared evaluator with corpus WER/CER scoring, per-utterance predictions, saved run metadata and interrupted-run resumption.
- Archived Swahili, English and Spanish zero-shot summaries; the reported Galician baseline still needs its raw summary archived.

The core matrix is complete: **12 training runs** (two target languages × three methods × 1h/Full), each with a **10-epoch** budget, and **36 adapted-model evaluations**. Every best checkpoint has target-language, English and Spanish test results. Each method/language/data combination starts independently from the original Base checkpoint; Full-data runs do not continue 1h models.

| Adaptation language | Completed training runs | Target test | English test | Spanish test |
| --- | ---: | ---: | ---: | ---: |
| Swahili | 6 | 487 recordings × 6 | 647 recordings × 6 | 907 recordings × 6 |
| Galician | 6 | 927 recordings × 6 | 647 recordings × 6 | 907 recordings × 6 |

Swahili checkpoint state, parameter updates, frozen weights and loading checks passed for all six best models. The Spanish supplement adds six complete evaluations plus a matching zero-shot baseline; all 6,349 new predictions and their corpus scores were verified. See the [Swahili training report](reports/sw_ke_training_suite_20261119.md), [target/English evaluation report](reports/sw_ke_evaluation_suite_20261121.md), [Spanish supplement](reports/sw_ke_spanish_evaluation_suite_20261125.md), and Galician [training](reports/gl_es_training_suite_20261121.json)/[evaluation](reports/gl_es_evaluation_suite_20261121.json) records.

The earlier five-epoch Adapter artifacts are preserved; Swahili Adapter runs resumed into separate ten-epoch directories. The later [Galician training suite JSON](reports/gl_es_training_suite_20261121.json) records all six ten-epoch runs, and the [Galician evaluation suite JSON](reports/gl_es_evaluation_suite_20261121.json) records target-language, English and Spanish results for every best checkpoint. Historical details: [Swahili Adapter 1h](reports/sw_ke_adapter_1h_20261116.md), [Galician Adapter 1h](reports/gl_es_adapter_1h_20261116.md), [Adapter Full runs](reports/adapter_full_20261116.md), [Swahili LoRA 1h](reports/sw_ke_lora_1h_20261119.md) and [environment report](reports/linux_environment.md).

## Data preparation

Install the dependencies used by the scripts (ESPnet, PyTorch, Hugging Face Datasets, SoundFile, and `editdistance`) in the project environment.

Prepare the target-language datasets:

```bash
python scripts/prepare_fleurs.py --lang gl_es
python scripts/prepare_fleurs.py --lang sw_ke
```

Each command saves the train, validation, and test audio, along with a fixed 1-hour training subset (`seed=42`).

Prepare the test sets used to measure forgetting:

```bash
python scripts/prepare_retention.py --lang es_419
python scripts/prepare_retention.py --lang en_us
```

Audio files are stored under `data/fleurs/`. The JSONL manifests are stored under `configs/data/`.

For Spanish baseline and checkpoint evaluation, use **`configs/data/es_419/test_30s.jsonl`**. The raw test manifest has 908 recordings; the eligible manifest excludes ID 1937 (30.3 seconds) and contains 907. Its SHA-256 matches the Spanish manifest used in the Galician suite. The download command preserves the raw manifest and downloads all 908 audio files.

| Target language | Raw Full samples | Usable Full samples | Usable Full hours | 1h subset samples | 1h minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Galician | 2,175 | 2,174 | 6.675 | 320 | 59.945 |
| Swahili | 3,070 | 2,998 | 12.746 | 234 | 59.981 |

Training uses recordings of 0–30 seconds. The seed-42 1h subsets are selected **after** duration filtering; they were regenerated to avoid losing training time when long recordings are excluded. Raw Full/validation manifests are preserved, and `stats.json` records both raw and eligible data. This training subset regeneration does not change the target-language test manifests.

To regenerate the subsets/statistics from existing manifests without downloading audio:

```bash
python scripts/prepare_fleurs.py --lang gl_es --manifests-only
python scripts/prepare_fleurs.py --lang sw_ke --manifests-only
```

## Baseline evaluation

Run OWSM v4 without fine-tuning:

```bash
python -m src.evaluate \
  --manifest configs/data/gl_es/test.jsonl \
  --output-dir results/baseline/gl_es_full \
  --beam-size 5
```

Change the manifest and output directory for another language. Add `--limit 20` for a quick test, or `--resume` to continue an interrupted run.

Results are saved as `summary.json` and `predictions.jsonl` in the output directory.

To evaluate a Full FT, Adapter or LoRA checkpoint saved by the trainer, add `--checkpoint` and use a separate output directory:

```bash
python -m src.evaluate \
  --manifest configs/data/sw_ke/test.jsonl \
  --checkpoint results/train/sw_ke_full_ft_1h_20261119/best.pt \
  --output-dir results/full_ft/sw_ke_on_sw_ke
```

Change the manifest to evaluate the same checkpoint on another language, including English/Spanish for forgetting evaluation. Checkpoint SHA-256, training language, method and epoch are saved with the results and checked on `--resume`. Checkpoint evaluation supports Full FT, Adapter and LoRA, reconstructing Adapter/LoRA modules from the saved method configuration.

For example, evaluate Spanish after Swahili adaptation:

```bash
python -m src.evaluate \
  --manifest configs/data/es_419/test_30s.jsonl \
  --checkpoint results/train/sw_ke_full_ft_1h_20261119/best.pt \
  --output-dir results/full_ft/sw_ke_on_es_419 \
  --beam-size 5
```

The [evaluation protocol](reports/evaluation_protocol.md) defines the shared language prompts and text normalization. Both reference and hypothesis use the same normalization; WER/CER are computed from corpus-level edit counts, and CER excludes spaces.


## Training

Run a short Full FT check before formal experiments:

```bash
python -m src.train --method full_ft --lang sw_ke \
  --train-manifest configs/data/sw_ke/train_1h.jsonl \
  --valid-manifest configs/data/sw_ke/validation.jsonl \
  --output-dir results/train/sw_ke_full_ft_smoke \
  --epochs 1 --batch-size 1 --max-train-samples 2 --max-valid-samples 1
```

Audio is right-padded to 30 seconds, matching the inference window. The trainer records actual used samples/hours, manifest and effective-data hashes, hyperparameters, parameter counts, epoch losses, training/validation time and peak CUDA allocated/reserved memory. It saves `run.json`, `training_summary.json`, `best.pt` and `last.pt`.

Use a new output directory for each experiment. To resume, repeat the same arguments with `--resume` and increase `--epochs` to the desired **total** epoch count. Data, preprocessing and training settings are checked; model, optimizer, Python/NumPy/PyTorch/CUDA RNG and data-loader shuffle states are restored. Old checkpoints without this metadata remain evaluable but cannot use reproducible training resume. See the [training protocol and verification](reports/training_protocol.md).

The agreed training budget is **10 epochs** (also the trainer default). All twelve core experiments use this budget; the historical five-epoch artifacts are retained separately. The best checkpoint is selected by validation loss across all completed epochs.

Train LoRA on the fixed Swahili 1h subset:

```bash
python -m src.train \
  --config configs/lora.yaml --lang sw_ke \
  --train-manifest configs/data/sw_ke/train_1h.jsonl \
  --valid-manifest configs/data/sw_ke/validation.jsonl \
  --output-dir results/train/sw_ke_lora_1h_20261119 \
  --epochs 10 --batch-size 1 --lr 1e-4 --seed 42 --threads 4
```

LoRA defaults to attention query/value projections in both encoder and decoder, rank 8, alpha 16 and dropout 0. Use a fresh output directory when repeating this experiment.

### Adding Fine-tuning Methods

The trainer supports different fine-tuning methods through
`src/methods/`. Each method should be implemented in a
separate Python file and provide an `apply(model)` function.

Current structure:

```text
src/
├── train.py
├── evaluate.py
└── methods/
    ├── __init__.py
    ├── full_ft.py
    ├── lora.py
    └── adapter.py
```

Full FT, Bottleneck Adapter and LoRA are implemented.
Adapters use independent residual bottlenecks on the final FFN output of selected layers. The default is `both`, with bottleneck dimension 64; `encoder` and `decoder` remain available as optional placement settings. See the [Adapter implementation and checks](reports/adapter_implementation.md).

For example, a new method should follow this interface:

```python
def apply(model):
    # Freeze pretrained parameters
    for param in model.parameters():
        param.requires_grad = False

    # Insert adapter modules into the model
    # ...

    return model
```

The `apply(model)` function should:

1. Take the pretrained `ESPnetS2TModel` as input.
2. Modify the model in place or return the modified model.
3. Freeze the original parameters and leave only the new
   LoRA/Adapter parameters trainable.
4. Return a model compatible with the original
   `model(**batch)` forward call.

Method construction is shared between training and checkpoint evaluation through `src/methods/__init__.py`. Architecture-changing methods must also save their options and reconstruct the same structure before strict checkpoint loading.

The trainer handles data loading, loss calculation,
backpropagation, optimization, validation, and checkpoint
saving. New methods do not need their own training loops.

Run a short Adapter check with the shared trainer:

```bash
python -m src.train \
  --config configs/adapter.yaml \
  --lang sw_ke \
  --train-manifest configs/data/sw_ke/train_1h.jsonl \
  --valid-manifest configs/data/sw_ke/validation.jsonl \
  --output-dir results/train/sw_ke_adapter \
  --epochs 2 \
  --batch-size 1 \
  --lr 1e-4 \
  --max-train-samples 8 \
  --max-valid-samples 8
```

Before running full experiments, check that the model
can complete forward and backward passes, only the
intended parameters are trainable, and checkpoints can
be saved and loaded.

## Results

### Original-model baselines

| Language | Test samples | WER | CER |
| --- | ---: | ---: | ---: |
| Galician | 927 | 36.39% | 9.33% |
| Swahili | 487 | 33.87% | 10.82% |
| Spanish | 907 | 9.71% | 3.93% |
| English | 647 | 12.06% | 5.94% |

These are baseline results from the original OWSM v4 Base model (beam size 5). Swahili and English run summaries are available in the [baseline report](reports/zero_shot_baseline.md); the matching 907-record Spanish baseline is documented in the [Spanish supplement](reports/sw_ke_spanish_evaluation_suite_20261125.md). All three are archived in the [results JSON](reports/zero_shot_results.json). Spanish was rerun on November 25 in the Swahili evaluation environment. Its 9.71% WER / 3.93% CER replaces the earlier unarchived 8.82% / 2.80% for the Swahili comparisons; the cause of that difference cannot be established from retained artifacts. The Galician baseline summary remains to be archived.

Zero-shot means no fine-tuning within this project. FLEURS was used in OWSM pretraining, so pretraining overlap remains a limitation.

### Swahili adaptation and English/Spanish retention

All values below use the complete eligible test manifests and the same beam-size-5 protocol as the matched baselines. English and Spanish measure cross-language performance after Swahili adaptation. Lower is better.

| Method | Training data | Swahili WER | Swahili CER | English WER | English CER | Spanish WER | Spanish CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base, no adaptation | — | 33.87% | 10.82% | 12.06% | 5.94% | 9.71% | 3.93% |
| Full FT | 1h | 30.64% | 10.28% | 12.41% | 6.00% | 10.63% | 4.21% |
| Full FT | full | **22.39%** | **6.79%** | 105.46% | 59.34% | 78.74% | 40.28% |
| LoRA | 1h | 32.82% | 10.66% | **11.91%** | 5.85% | 9.88% | 4.05% |
| LoRA | full | 29.10% | 9.69% | 11.97% | **5.83%** | 10.08% | 4.17% |
| Adapter | 1h | 31.96% | 10.24% | 12.64% | 6.45% | 10.03% | 4.05% |
| Adapter | full | 25.50% | 7.76% | 13.85% | 7.31% | 11.48% | 4.68% |

Full FT on all Swahili data gives the best Swahili result but raises English WER by 93.40 percentage points and Spanish WER by 69.03 points. Both LoRA runs stay within 0.16 English WER points and 0.38 Spanish WER points of their baselines. Full-data Adapter gives a larger Swahili gain than LoRA, with English and Spanish WER increases of 1.79 and 1.77 points. Small baseline differences are descriptive, without significance claims. See the [evaluation report](reports/sw_ke_evaluation_suite_20261121.md), [Spanish supplement](reports/sw_ke_spanish_evaluation_suite_20261125.md) and their JSON summaries for unrounded scores, deltas and verification.

### Galician adaptation and English/Spanish evaluation

The [Galician evaluation records](reports/gl_es_evaluation_suite_20261121.json) contain six complete evaluations on each of Galician, English and Spanish. The table reports their absolute scores.

| Method | Training data | Galician WER | Galician CER | English WER | English CER | Spanish WER | Spanish CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full FT | 1h | 27.40% | 7.05% | 12.93% | 5.83% | 11.42% | 3.59% |
| Full FT | full | 21.38% | 5.97% | 45.00% | 24.45% | 25.10% | 7.62% |
| LoRA | 1h | 33.82% | 8.63% | 11.94% | 5.71% | 10.21% | 3.15% |
| LoRA | full | 28.06% | 7.41% | 12.04% | 5.45% | 12.15% | 3.66% |
| Adapter | 1h | 29.74% | 7.66% | 12.63% | 6.14% | 11.52% | 3.50% |
| Adapter | full | 22.54% | 6.10% | 12.99% | 5.89% | 15.26% | 4.48% |

Galician used RTX 5070 Laptop GPU, PyTorch 2.11.0+cu128 and ESPnet 202610.post2; Swahili used RTX 5090, PyTorch 2.8.0+cu128 and ESPnet 202511. The Spanish manifests match exactly, but the baseline above was rerun in the Swahili environment. Matched Galician-environment baseline summaries remain to be archived before reporting controlled cross-language deltas for that suite. Absolute training times across the two environments are also not a same-hardware comparison.

## Next steps

Consolidate the completed Swahili and Galician adaptation/retention matrices for the report, archive the Galician baseline summary, and compare training costs within each hardware/software environment. Swahili ran on RTX 5090 and Galician on RTX 5070 Laptop GPU; absolute cross-language training times are not a same-hardware comparison.

The completed core matrix contains 12 ten-epoch training runs (two languages × three methods × two data regimes). Each run starts independently from the original Base checkpoint.
