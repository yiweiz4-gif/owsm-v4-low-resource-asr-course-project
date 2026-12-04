import argparse
import json
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from src.training_data import MAX_SECONDS, describe, eligible, select_one_hour


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lang', default='gl_es')
    parser.add_argument('--manifests-only', action='store_true',
                        help='Rebuild 1h subset and statistics from existing manifests without downloading')
    args = parser.parse_args()
    seed = 42
    data_dir = PROJECT_DIR / 'data' / 'fleurs' / args.lang
    manifest_dir = PROJECT_DIR / 'configs' / 'data' / args.lang
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stats = dict(dataset='google/fleurs', language=args.lang, seed=seed, splits={},
                 duration_policy=dict(max_seconds=MAX_SECONDS, subset_filter_before_shuffle=True),
                 eligible_splits={})
    train_records = None
    for split in ['train', 'validation', 'test']:
        path = manifest_dir / ('train_full.jsonl' if split == 'train' else f'{split}.jsonl')
        if args.manifests_only:
            records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        else:
            from datasets import Audio, load_dataset
            print(f'Preparing {args.lang} - {split}', flush=True)
            dataset = load_dataset('google/fleurs', args.lang, split=split, streaming=True)
            dataset = dataset.cast_column('audio', Audio(decode=False))
            audio_dir = data_dir / 'audio' / split
            audio_dir.mkdir(parents=True, exist_ok=True)
            records = []
            for i, sample in enumerate(dataset):
                filename = f"{i:05d}_{sample['id']}.wav"
                audio_path = audio_dir / filename
                if not audio_path.exists():
                    audio_bytes = sample['audio']['bytes']
                    if audio_bytes is None:
                        raise RuntimeError(f'Missing audio bytes: {filename}')
                    audio_path.write_bytes(audio_bytes)
                records.append(dict(id=sample['id'], audio=str(audio_path.relative_to(PROJECT_DIR)),
                                    text=sample['transcription'], duration=sample['num_samples'] / 16000,
                                    language=args.lang))
                if (i + 1) % 500 == 0:
                    print(f'Processed {i + 1} samples', flush=True)
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
        stats['splits'][split] = describe(records)
        usable = eligible(records)
        stats['eligible_splits'][split] = dict(**describe(usable), excluded_samples=len(records) - len(usable),
                                              excluded_seconds=sum(r['duration'] for r in records) - sum(r['duration'] for r in usable))
        if split == 'train':
            train_records = records
        print(f"{split}: {len(records)} raw; {len(usable)} eligible", flush=True)
    selected = select_one_hour(train_records, seed)
    (manifest_dir / 'train_1h.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected), encoding='utf-8')
    stats['train_1h'] = describe(selected)
    (manifest_dir / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('1h subset:', stats['train_1h'])


if __name__ == '__main__':
    main()
