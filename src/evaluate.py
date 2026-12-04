"""Reproducible, resumable OWSM evaluation over a single-language JSONL manifest."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = {"sw_ke": "swh", "en_us": "eng", "gl_es": "glg", "es_419": "spa"}
NORMALIZATION = "nfkc_casefold_punctuation_symbols_to_space_v1"
BASE_MODEL = "espnet/owsm_v4_base_102M"


def read_checkpoint(path):
    """Read a supported trainer checkpoint and identify its exact contents."""
    import torch
    with path.open("rb") as f:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
        digest = hasher.hexdigest()
        f.seek(0)
        checkpoint = torch.load(f, map_location="cpu", weights_only=True)
    required = {"model", "method", "language", "epoch"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("Expected a trainer checkpoint containing model, method, language and epoch")
    if checkpoint["method"] not in {"full_ft", "adapter", "lora"}:
        raise ValueError("Checkpoint evaluation currently supports full_ft, adapter and lora")
    if not isinstance(checkpoint["model"], dict):
        raise ValueError("Checkpoint model must be a state_dict")
    metadata = dict(sha256=digest, method=checkpoint["method"],
                    training_language=checkpoint["language"], epoch=checkpoint["epoch"])
    if checkpoint['method'] == 'adapter':
        from src.methods.adapter import configuration
        config = checkpoint.get('config', {})
        options = config.get('method_options')
        if not isinstance(options, dict) or set(options) != {'architecture', 'placement', 'bottleneck_dim'}:
            raise ValueError('Adapter checkpoint must contain its complete architecture configuration')
        if config.get('model_tag') != BASE_MODEL or config.get('method') != 'adapter':
            raise ValueError('Adapter checkpoint has inconsistent model/method metadata')
        metadata['method_options'] = configuration(**options)
    if checkpoint['method'] == 'lora':
        from src.methods.lora import configuration
        config = checkpoint.get('config', {})
        options = config.get('method_options')
        if not isinstance(options, dict) or set(options) != {'placement', 'rank', 'alpha', 'dropout'}:
            raise ValueError('LoRA checkpoint must contain its complete configuration')
        if config.get('model_tag') != BASE_MODEL or config.get('method') != 'lora':
            raise ValueError('LoRA checkpoint has inconsistent model/method metadata')
        metadata['method_options'] = configuration(**options)
    return checkpoint["model"], metadata


def load_checkpoint_weights(engine, state, metadata=None):
    if metadata and metadata['method'] in {'adapter', 'lora'}:
        from src.methods import apply_method
        apply_method(engine.s2t_model, metadata['method'], metadata['method_options'])
    # Update the existing model in place: beam-search scorers reference its modules.
    engine.s2t_model.load_state_dict(state, strict=True)
    engine.s2t_model.eval()


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def score(rows):
    import editdistance
    totals = dict(word_errors=0, reference_words=0, character_errors=0, reference_characters=0)
    for row in rows:
        ref, hyp = normalize(row["reference"]), normalize(row["hypothesis"])
        totals["word_errors"] += editdistance.eval(ref.split(), hyp.split())
        totals["reference_words"] += len(ref.split())
        ref, hyp = ref.replace(" ", ""), hyp.replace(" ", "")
        totals["character_errors"] += editdistance.eval(ref, hyp)
        totals["reference_characters"] += len(ref)
    if not totals["reference_words"] or not totals["reference_characters"]:
        raise ValueError("Cannot score an empty normalized reference corpus")
    return {**totals, "wer_percent": 100 * totals["word_errors"] / totals["reference_words"],
            "cer_percent": 100 * totals["character_errors"] / totals["reference_characters"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True, help="Separate directory per model/language/run")
    p.add_argument("--model-tag", default=BASE_MODEL)
    p.add_argument("--checkpoint", type=Path, help="Full FT/Adapter/LoRA best.pt or last.pt from src.train; omitted for zero-shot")
    p.add_argument("--lang", help="OWSM language code; defaults to the project's FLEURS mapping")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--limit", type=int, help="First N records for smoke checks; distinct from full-test results")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.beam_size < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        p.error("beam-size, threads and limit must be positive")
    manifest_bytes = args.manifest.read_bytes()
    records = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    if args.limit:
        records = records[:args.limit]
    if not records or len({r["language"] for r in records}) != 1:
        raise ValueError("Manifest must contain records for exactly one language")
    language = records[0]["language"]
    lang = args.lang or LANGUAGES.get(language)
    if not lang:
        raise ValueError("Unknown language; provide --lang explicitly")
    if len({r["audio"] for r in records}) != len(records):
        raise ValueError("Duplicate audio paths in manifest")
    import soundfile as sf
    for r in records:
        info = sf.info(ROOT / r["audio"])
        if not 0 < info.duration <= 30 or info.channels != 1 or info.samplerate != 16000:
            raise ValueError(f"Expected mono 16kHz audio of 0–30 seconds: {r['audio']}")
        if abs(info.duration - r["duration"]) > 1 / 16000:
            raise ValueError(f"Duration mismatch: {r['audio']}")
    versions = {n: importlib.metadata.version(n) for n in ["torch", "espnet", "numpy", "soundfile", "editdistance"]}
    config = dict(model_tag=args.model_tag, language=language, lang_sym=f"<{lang}>", task_sym="<asr>",
                  beam_size=args.beam_size, maxlenratio=1.0, dtype="float32", device=args.device,
                  normalization=NORMALIZATION, cer_spaces=False, limit=args.limit, seed=42,
                  threads=args.threads, manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), versions=versions)
    checkpoint_state = None
    if args.checkpoint is not None:
        if args.model_tag != BASE_MODEL:
            p.error("Trainer checkpoints currently require --model-tag " + BASE_MODEL)
        checkpoint_state, config["checkpoint"] = read_checkpoint(args.checkpoint)
    out = args.output_dir
    config_path, predictions_path = out / "run.json", out / "predictions.jsonl"
    predictions = []
    if args.resume:
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Run configuration changed; use a new output directory")
        # An interrupted final JSON line is discarded; complete lines are validated below.
        if predictions_path.exists():
            data = predictions_path.read_bytes()
            end = data.rfind(b"\n") + 1
            predictions = [json.loads(line) for line in data[:end].splitlines()]
            if end != len(data):
                with predictions_path.open("r+b") as f:
                    f.truncate(end)
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Output directory is not empty; use --resume or a new directory")
        out.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    if len(predictions) > len(records):
        raise ValueError("Too many cached predictions")
    for record, pred in zip(records, predictions):
        if any(pred[k] != record[k] for k in ["id", "audio", "language"] ) or pred["reference"] != record["text"]:
            raise ValueError("Cached prediction does not match manifest")
    if len(predictions) < len(records):
        import numpy as np
        import torch
        from espnet2.bin.s2t_inference import Speech2Text
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(args.threads)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        engine = Speech2Text.from_pretrained(model_tag=args.model_tag, device=args.device, lang_sym=f"<{lang}>",
                                            task_sym="<asr>", beam_size=args.beam_size, maxlenratio=1.0, dtype="float32")
        if checkpoint_state is not None:
            load_checkpoint_weights(engine, checkpoint_state, config["checkpoint"])
            del checkpoint_state
            print(f"Loaded {config['checkpoint']['method']} checkpoint: {args.checkpoint} (SHA-256 {config['checkpoint']['sha256']})", flush=True)
        if f"<{lang}>" not in engine.s2t_model.token_list:
            raise ValueError("Language symbol missing from model vocabulary")
        with predictions_path.open("a", encoding="utf-8") as f, torch.inference_mode():
            for i in range(len(predictions), len(records)):
                record = records[i]
                speech, _ = sf.read(ROOT / record["audio"], dtype="float32")
                start = time.perf_counter()
                hypothesis = engine(speech)[0][3]
                if not isinstance(hypothesis, str):
                    raise ValueError(f"No text output for {record['audio']}")
                pred = {k: record[k] for k in ["id", "audio", "language", "duration"]}
                pred.update(reference=record["text"], hypothesis=hypothesis,
                            reference_normalized=normalize(record["text"]), hypothesis_normalized=normalize(hypothesis),
                            decode_seconds=time.perf_counter() - start)
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()
                predictions.append(pred)
                if (i + 1) % 10 == 0 or i + 1 == len(records):
                    print(f"{language}: {i+1}/{len(records)}; decode seconds={sum(r['decode_seconds'] for r in predictions):.1f}", flush=True)
    summary = dict(config=config, samples=len(predictions), full_manifest=args.limit is None,
                   audio_hours=sum(r["duration"] for r in predictions) / 3600,
                   decode_seconds=sum(r["decode_seconds"] for r in predictions), **score(predictions))
    temp = out / "summary.json.tmp"
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(out / "summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
