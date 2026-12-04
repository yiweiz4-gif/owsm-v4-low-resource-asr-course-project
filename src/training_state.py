"""Serializable epoch-boundary RNG state and atomic training artifacts."""
import json
import random
from pathlib import Path

import numpy as np
import torch


def capture_rng(generator):
    state = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=dict(name=state[0], keys=state[1].tolist(), pos=state[2],
                           has_gauss=state[3], cached_gaussian=state[4]),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                loader=generator.get_state())


def restore_rng(state, generator):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n['name'], np.array(n['keys'], dtype=np.uint32),
                         n['pos'], n['has_gauss'], n['cached_gaussian']))
    torch.set_rng_state(state['torch'].cpu())
    generator.set_state(state['loader'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA device count differs from saved RNG state')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def validate_resume(checkpoint, config):
    if 'config' not in checkpoint or 'rng' not in checkpoint or 'history' not in checkpoint:
        raise ValueError('Legacy checkpoint lacks reproducible resume metadata; it can still be evaluated')
    if checkpoint['config'] != config:
        changed = [k for k in set(checkpoint['config']) | set(config)
                   if checkpoint['config'].get(k) != config.get(k)]
        raise ValueError('Resume configuration changed: ' + ', '.join(sorted(changed)))


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def save_checkpoint(path, checkpoint):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)
