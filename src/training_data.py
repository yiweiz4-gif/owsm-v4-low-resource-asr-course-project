"""Shared duration policy and reproducible low-resource subset selection."""
import hashlib
import json
import random

MAX_SECONDS = 30.0
SAMPLE_RATE = 16000


def eligible(records):
    return [r for r in records if 0 < r['duration'] <= MAX_SECONDS]


def select_one_hour(records, seed=42):
    # Filter before shuffling: the subset must consist of usable training audio.
    pool = eligible(records)
    random.Random(seed).shuffle(pool)
    selected, seconds = [], 0.0
    for record in pool:
        if seconds + record['duration'] <= 3600:
            selected.append(record)
            seconds += record['duration']
    return selected


def describe(records):
    return dict(samples=len(records), seconds=sum(r['duration'] for r in records),
                hours=sum(r['duration'] for r in records) / 3600)


def records_sha256(records):
    data = json.dumps(records, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()
