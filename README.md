**OWSM v4 Low-Resource ASR Adaptation**

Course project for 11-751 / 18-781.

We investigate adaptation of `espnet/owsm\_v4\_base\_102M` to Galician (`gl\_es`) and Swahili (`sw\_ke`), comparing full fine-tuning, LoRA, and bottleneck adapters under fixed 1-hour and full-data conditions. We report ASR accuracy (WER/CER), training cost, and retention on English (`en\_us`) and Spanish (`es\_419`). The results and analysis are presented in the separately submitted course paper.

Repository structure

`src/train.py`: shared training and validation loop, checkpoint management.
`src/methods/`: method dispatch and implementations of full fine-tuning, LoRA, and adapters.
`src/evaluate.py`: common decoding and corpus WER/CER evaluation.
`src/training\_data.py`, `src/training\_state.py`: training data handling and training state utilities.
`scripts/prepare\_fleurs.py`, `scripts/prepare\_retention.py`: prepare target and retention-language data.
`configs/`: model/method configuration files and FLEURS manifests.
`reports/`: official Swahili experiment suites and selected zero-shot summaries.
`results/`: selected Galician training/evaluation summaries and Galician baseline.

The same `src.train` entry point is used for all three adaptation methods. Each of the 12 runs starts independently from the pretrained Base model, rather than continuing from a different data-size condition.

Environment and data

A recorded Python/CUDA environment is provided in `requirements-linux-cu128.lock.txt`. ESPnet, PyTorch, Hugging Face Datasets, SoundFile, and `editdistance` are used by the project. Hardware/software configurations differed between the two experiment suites; the lock file is a record of one environment, not a guarantee of cross-platform reproduction.
From the repository root, prepare the datasets:

```bash
python scripts/prepare\_fleurs.py --lang gl\_es
python scripts/prepare\_fleurs.py --lang sw\_ke
python scripts/prepare\_retention.py --lang en\_us
python scripts/prepare\_retention.py --lang es\_419
```
Audio is downloaded/generated locally and is not included in this code ZIP. Manifest files are under `configs/data/`. Training uses recordings up to 30 seconds and fixed seed-42 1-hour subsets. For Spanish evaluation, use `configs/data/es\_419/test\_30s.jsonl` (907 eligible utterances, excluding one recording longer than 30 seconds).
Training
Training uses 10 epochs, batch size 1, and seed 42. The selected model checkpoint is `best.pt`, based on the minimum validation loss. Example commands for Galician 1-hour experiments:
Full fine-tuning
```bash
python -m src.train --method full\_ft --lang gl\_es \\
  --train-manifest configs/data/gl\_es/train\_1h.jsonl \\
  --valid-manifest configs/data/gl\_es/validation.jsonl \\
  --output-dir results/train/gl\_es\_full\_ft\_1h \\
  --epochs 10 --batch-size 1 --lr 1e-5 --seed 42
```
LoRA
```bash
python -m src.train --config configs/lora.yaml --lang gl\_es \\
  --train-manifest configs/data/gl\_es/train\_1h.jsonl \\
  --valid-manifest configs/data/gl\_es/validation.jsonl \\
  --output-dir results/train/gl\_es\_lora\_1h \\
  --epochs 10 --batch-size 1 --lr 1e-4 --seed 42
```
Bottleneck adapter
```bash
python -m src.train --config configs/adapter.yaml --lang gl\_es \\
  --train-manifest configs/data/gl\_es/train\_1h.jsonl \\
  --valid-manifest configs/data/gl\_es/validation.jsonl \\
  --output-dir results/train/gl\_es\_adapter\_1h \\
  --epochs 10 --batch-size 1 --lr 1e-4 --seed 42
```
To run the full-data condition, replace `train\_1h.jsonl` with `train\_full.jsonl` and choose a fresh output directory. To run Swahili, replace `gl\_es` with `sw\_ke` in the language, manifest and output-path arguments. LoRA uses rank 8, alpha 16, and query/value projections; adapters use bottleneck dimension 64 (see their YAML files and implementations).
Evaluation
Zero-shot evaluation (no fine-tuning within this project):
```bash
python -m src.evaluate \\
  --manifest configs/data/gl\_es/test.jsonl \\
  --output-dir results/baseline/gl\_es\_full --beam-size 5
```
Evaluate an adapted checkpoint with the same decoder and scoring:
```bash
python -m src.evaluate \\
  --manifest configs/data/gl\_es/test.jsonl \\
  --checkpoint results/train/gl\_es\_full\_ft\_1h/best.pt \\
  --output-dir results/eval/gl\_es\_full\_ft\_1h --beam-size 5
```

For English or Spanish retention, use `configs/data/en\_us/test.jsonl` or `configs/data/es\_419/test\_30s.jsonl` with the same trained checkpoint. The shared evaluator normalizes references and hypotheses consistently and reports corpus-level WER and CER. An evaluation rerun requires the trained checkpoint; large checkpoint and audio files are not part of this lightweight submission.

Results

The complete experimental comparisons, main tables, and interpretation are in the separately submitted course paper. This archive contains the machine-readable summaries, rather than duplicated tables or per-utterance predictions:
`reports/zero\_shot\_results.json`: Swahili, English, and Spanish zero-shot results. The paper's Spanish baseline is 9.71% WER.
`results/baseline/gl\_es\_full/summary.json`: Galician zero-shot baseline (36.39% WER).
`reports/sw\_ke\_training\_suite\_20261119.json`: six Swahili training runs.
`reports/sw\_ke\_evaluation\_suite\_20261121.json` and `reports/sw\_ke\_spanish\_evaluation\_suite\_20261125.json`: Swahili checkpoint evaluations on the target and retention languages.
`results/overnight\_galician\_10ep/train/\*/training\_summary.json`: six Galician training runs.
`results/overnight\_galician\_10ep/eval/\*/summary.json`: Galician checkpoint evaluation summaries.
The paper reports 12 training runs (2 target languages × 2 data conditions × 3 methods), with 36 checkpoint-language evaluations. The Galician and Swahili experiment environments differed, so absolute training-time comparisons across language suites should not be interpreted as same-hardware comparisons.
The ZIP omits large checkpoints, audio, development smoke tests, and per-utterance prediction records. It therefore provides source code and archived summary metrics, but is not a self-contained package for reproducing every saved score without re-running training and inference.
