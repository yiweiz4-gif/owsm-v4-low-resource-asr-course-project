
import argparse
import json
from pathlib import Path

from datasets import load_dataset, Audio


parser = argparse.ArgumentParser()
parser.add_argument("--lang", type=str, default="es_419")
args = parser.parse_args()

lang = args.lang

project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "data" / "fleurs" / lang
manifest_dir = project_dir / "configs" / "data" / lang

audio_dir = data_dir / "audio" / "test"
audio_dir.mkdir(parents=True, exist_ok=True)
manifest_dir.mkdir(parents=True, exist_ok=True)

print(f"Preparing {lang} - test")

dataset = load_dataset(
    "google/fleurs",
    lang,
    split="test",
    streaming=True
)
dataset = dataset.cast_column("audio", Audio(decode=False))

records = []
total_seconds = 0

for i, sample in enumerate(dataset):
    filename = f"{i:05d}_{sample['id']}.wav"
    audio_path = audio_dir / filename

    if not audio_path.exists():
        audio_bytes = sample["audio"]["bytes"]
        if audio_bytes is None:
            raise RuntimeError(f"Missing audio: {filename}")

        with open(audio_path, "wb") as f:
            f.write(audio_bytes)

    duration = sample["num_samples"] / 16000
    total_seconds += duration

    record = {
        "id": sample["id"],
        "audio": str(audio_path.relative_to(project_dir)),
        "text": sample["transcription"],
        "duration": duration,
        "language": lang
    }
    records.append(record)

    if (i + 1) % 500 == 0:
        print(f"Processed {i + 1} samples")

with open(manifest_dir / "test.jsonl", "w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

stats = {
    "dataset": "google/fleurs",
    "language": lang,
    "split": "test",
    "samples": len(records),
    "hours": total_seconds / 3600
}

with open(manifest_dir / "stats.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print("\nData preparation complete!")
print(f"Samples: {len(records)}")
print(f"Duration: {total_seconds / 3600:.3f} hours")
print(f"Audio: {audio_dir}")
print(f"Manifest: {manifest_dir / 'test.jsonl'}")
