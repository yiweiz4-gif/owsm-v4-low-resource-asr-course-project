import argparse
import hashlib
import importlib.metadata
import math
import time
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from espnet2.bin.s2t_inference import Speech2Text

from src.methods import apply_method
from src.training_data import MAX_SECONDS, SAMPLE_RATE, describe, eligible, records_sha256
from src.training_state import capture_rng, restore_rng, save_checkpoint, save_json, validate_resume


ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = {"gl_es": "glg", "sw_ke": "swh"}


class FleursDataset(Dataset):
    def __init__(self, manifest, tokenizer, converter, language, limit=None):
        with open(manifest, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        if any(record["language"] != language for record in records):
            raise ValueError(f"Language mismatch in {manifest}")

        if len({r["audio"] for r in records}) != len(records):
            raise ValueError(f"Duplicate audio paths in {manifest}")
        valid_records = eligible(records)
        skipped = len(records) - len(valid_records)
        self.records = valid_records[:limit] if limit is not None else valid_records
        self.summary = dict(manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
                            effective_sha256=records_sha256(self.records), raw=describe(records),
                            eligible=describe(valid_records), used=describe(self.records),
                            excluded_samples=skipped,
                            excluded_seconds=sum(r["duration"] for r in records) - sum(r["duration"] for r in valid_records))

        self.tokenizer = tokenizer
        self.converter = converter
        self.lang = LANGUAGES[language]

        print(f"Loaded {len(self.records)} samples ({self.summary['used']['hours']:.6f} hours) from {manifest}")
        if skipped:
            print(f"Skipped {skipped} samples longer than 30s or empty")

    def __len__(self):
        return len(self.records)

    def encode(self, text, remove_first=False):
        tokens = self.tokenizer.text2tokens(text)
        ids = self.converter.tokens2ids(tokens)
        if remove_first:
            ids = ids[1:]
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, index):
        record = self.records[index]
        speech, sr = sf.read(ROOT / record["audio"], dtype="float32")
        if sr != 16000 or speech.ndim != 1:
            raise ValueError(f"Invalid audio: {record['audio']}")
        if not 0 < len(speech) <= MAX_SECONDS * sr:
            raise ValueError(f"Audio must have 0–30 seconds: {record['audio']}")
        if abs(len(speech) / sr - record["duration"]) > 1 / sr:
            raise ValueError(f"Duration mismatch: {record['audio']}")
        # Match inference and official non-augmented preprocessing: right-pad to 30s.
        speech = np.pad(speech, (0, int(MAX_SECONDS * SAMPLE_RATE) - len(speech)))

        transcript = record["text"]
        text = f"<{self.lang}><asr><notimestamps>" + transcript
        return {
            "speech": torch.from_numpy(speech),
            "text": self.encode(text, remove_first=True),
            "text_prev": self.encode("<na>"),
            "text_ctc": self.encode(transcript),
        }


def collate_batch(samples):
    batch = {}
    for name in ["speech", "text", "text_prev", "text_ctc"]:
        sequences = [sample[name] for sample in samples]
        batch[name] = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=0 if name == "speech" else -1,
        )
        batch[name + "_lengths"] = torch.tensor(
            [len(sequence) for sequence in sequences], dtype=torch.long
        )
    return batch


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for step, batch in enumerate(loader, 1):
        batch = {name: value.to(device) for name, value in batch.items()}

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            loss, stats, weight = model(**batch)

        if not torch.isfinite(loss).all():
            raise ValueError("Loss is not finite")

        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0, error_if_nonfinite=True
            )
            optimizer.step()

        batch_size = batch["speech"].size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if training and step % 20 == 0:
            print(f"Step {step}/{len(loader)}, loss: {loss.item():.4f}", flush=True)

    return total_loss / total_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="gl_es", choices=LANGUAGES)
    parser.add_argument("--method", choices=["full_ft", "lora", "adapter"])
    parser.add_argument("--config", type=Path, help="Method YAML (method and method-specific options); CLI overrides YAML")
    parser.add_argument("--adapter-placement", choices=['encoder', 'decoder', 'both'])
    parser.add_argument("--adapter-bottleneck-dim", type=int)
    parser.add_argument("--lora-placement", choices=['encoder', 'decoder', 'both'])
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--lora-alpha", type=float)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--valid-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10, help="Total target epochs, including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-valid-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    settings = {}
    if args.config is not None:
        import yaml
        settings = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        if not isinstance(settings, dict) or set(settings) - {'method', 'adapter', 'lora'}:
            parser.error('Method config supports only method and adapter keys')
    args.method = args.method or settings.get('method', 'full_ft')
    if args.method not in {'full_ft', 'lora', 'adapter'}:
        parser.error('Unknown configured method')
    method_options = {}
    if args.method == 'adapter':
        from src.methods.adapter import configuration
        method_options = settings.get('adapter', {})
        if not isinstance(method_options, dict) or set(method_options) - {'placement', 'bottleneck_dim', 'architecture'}:
            parser.error('Unknown adapter configuration keys')
        method_options = dict(method_options)
        if args.adapter_placement is not None:
            method_options['placement'] = args.adapter_placement
        if args.adapter_bottleneck_dim is not None:
            method_options['bottleneck_dim'] = args.adapter_bottleneck_dim
        method_options = configuration(**method_options)
    elif args.method == 'lora':
        from src.methods.lora import configuration
        method_options = settings.get('lora', {})
        if not isinstance(method_options, dict) or set(method_options) - {'placement', 'rank', 'alpha', 'dropout'}:
            parser.error('Unknown LoRA configuration keys')
        method_options = dict(method_options)
        for name in ['placement', 'rank', 'alpha', 'dropout']:
            value = getattr(args, 'lora_' + name)
            if value is not None:
                method_options[name] = value
        method_options = configuration(**method_options)
    elif settings.get('adapter') is not None or args.adapter_placement is not None or args.adapter_bottleneck_dim is not None:
        parser.error('Adapter options require --method adapter')
    if args.method != 'lora' and (settings.get('lora') is not None or any(getattr(args, 'lora_' + name) is not None for name in ['placement', 'rank', 'alpha', 'dropout'])):
        parser.error('LoRA options require --method lora')
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0 or args.threads < 1:
        parser.error("Invalid training settings")
    for limit in [args.max_train_samples, args.max_valid_samples]:
        if limit is not None and limit < 1:
            parser.error("Sample limits must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}", flush=True)
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "last.pt"
    if not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; use --resume or a new directory")

    train_data = FleursDataset(args.train_manifest, None, None, args.lang, args.max_train_samples)
    valid_data = FleursDataset(args.valid_manifest, None, None, args.lang, args.max_valid_samples)
    if not train_data or not valid_data:
        raise ValueError("Training and validation datasets must not be empty")
    if {r['audio'] for r in train_data.records} & {r['audio'] for r in valid_data.records}:
        raise ValueError("Training and validation audio paths overlap")
    config = dict(model_tag="espnet/owsm_v4_base_102M", method=args.method, language=args.lang,
                  seed=args.seed, batch_size=args.batch_size, lr=args.lr, threads=args.threads,
                  max_train_samples=args.max_train_samples, max_valid_samples=args.max_valid_samples,
                  device=device, dtype="float32", optimizer="AdamW", weight_decay=0.01,
                  gradient_clip_norm=5.0, audio_policy="right_pad_30s_v1", max_seconds=MAX_SECONDS,
                  train=train_data.summary, validation=valid_data.summary,
                  versions={n: importlib.metadata.version(n) for n in ['torch', 'espnet', 'numpy', 'soundfile']})
    if args.method in {'adapter', 'lora'}:
        config['method_options'] = method_options
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_resume(checkpoint, config)
        if args.epochs <= checkpoint['epoch']:
            raise ValueError("--epochs must exceed the completed epoch count")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        # Same device/software can reproduce epoch-boundary resumes.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    engine = Speech2Text.from_pretrained(model_tag=config['model_tag'], device=device,
                                        lang_sym=f"<{LANGUAGES[args.lang]}>", task_sym="<asr>", beam_size=1)
    model = apply_method(engine.s2t_model, args.method, method_options).to(device)
    for dataset in [train_data, valid_data]:
        dataset.tokenizer, dataset.converter = engine.tokenizer, engine.converter
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_batch, num_workers=0, generator=generator)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_batch, num_workers=0, generator=generator)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters")
    parameter_counts = dict(total=sum(p.numel() for p in model.parameters()),
                            trainable=sum(p.numel() for p in trainable))
    print("Parameters:", parameter_counts, flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    start_epoch, best_loss, history = 0, float("inf"), []
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch, best_loss, history = checkpoint['epoch'], checkpoint['best_loss'], checkpoint['history']
        restore_rng(checkpoint['rng'], generator)
        del checkpoint
        print(f"Resuming after epoch {start_epoch}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = dict(gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                   cuda_build=torch.version.cuda)
    request = dict(target_epochs=args.epochs, resume=args.resume, train_manifest=str(Path(args.train_manifest).resolve()),
                   valid_manifest=str(Path(args.valid_manifest).resolve()))
    save_json(output_dir / 'run.json', dict(config=config, parameters=parameter_counts, runtime=runtime, request=request))

    for epoch in range(start_epoch, args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}", flush=True)
        if device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        train_loss = run_epoch(model, train_loader, device, optimizer)
        if device == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        peak_allocated = torch.cuda.max_memory_allocated() if device == 'cuda' else None
        peak_reserved = torch.cuda.max_memory_reserved() if device == 'cuda' else None
        start = time.perf_counter()
        valid_loss = run_epoch(model, valid_loader, device)
        if device == 'cuda':
            torch.cuda.synchronize()
        valid_seconds = time.perf_counter() - start
        metrics = dict(epoch=epoch + 1, train_loss=train_loss, valid_loss=valid_loss,
                       train_seconds=train_seconds, validation_seconds=valid_seconds,
                       gpu_peak_allocated_bytes=peak_allocated, gpu_peak_reserved_bytes=peak_reserved)
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        improved = valid_loss < best_loss
        best_loss = min(best_loss, valid_loss)
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                          epoch=epoch + 1, best_loss=best_loss, method=args.method, language=args.lang,
                          config=config, parameters=parameter_counts, runtime=runtime, request=request,
                          rng=capture_rng(generator), history=history)
        if improved:
            save_checkpoint(output_dir / 'best.pt', checkpoint)
        save_checkpoint(checkpoint_path, checkpoint)
        save_json(output_dir / 'training_summary.json',
                  dict(config=config, parameters=parameter_counts, runtime=runtime, request=request,
                       completed_epochs=epoch + 1, best_validation_loss=best_loss, history=history,
                       train_seconds=sum(h['train_seconds'] for h in history),
                       validation_seconds=sum(h['validation_seconds'] for h in history),
                       gpu_peak_allocated_bytes=max((h['gpu_peak_allocated_bytes'] or 0 for h in history)) if device == 'cuda' else None,
                       gpu_peak_reserved_bytes=max((h['gpu_peak_reserved_bytes'] or 0 for h in history)) if device == 'cuda' else None))
        print("Saved checkpoint and training summary", flush=True)
    print("Training finished")


if __name__ == "__main__":
    main()
