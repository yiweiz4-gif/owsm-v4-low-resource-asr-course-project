"""LoRA on attention query and value projections of OWSM."""

from torch import nn
import torch


TARGETS = ('linear_q', 'linear_v')


def configuration(placement='both', rank=8, alpha=16.0, dropout=0.0):
    if placement not in {'encoder', 'decoder', 'both'}:
        raise ValueError('LoRA placement must be encoder, decoder or both')
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError('LoRA rank must be a positive integer')
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < float('inf'):
        raise ValueError('LoRA alpha must be positive and finite')
    if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not 0 <= dropout < 1:
        raise ValueError('LoRA dropout must be in [0, 1)')
    return dict(placement=placement, rank=rank, alpha=float(alpha), dropout=float(dropout))


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('LoRA requires a Linear layer')
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)
        self.down.to(device=base.weight.device, dtype=base.weight.dtype)
        self.up.to(device=base.weight.device, dtype=base.weight.dtype)
        self.train(base.training)

    def forward(self, x):
        return self.base(x) + self.up(self.down(self.dropout(x))) * self.scale


def apply(model, placement='both', rank=8, alpha=16.0, dropout=0.0):
    options = configuration(placement, rank, alpha, dropout)
    if any(isinstance(module, LoRALinear) for module in model.modules()):
        raise ValueError('LoRA has already been injected into this model')

    targets = []
    for side, stack_name in [('encoder', 'encoders'), ('decoder', 'decoders')]:
        if placement not in {side, 'both'}:
            continue
        stack = getattr(getattr(model, side, None), stack_name, None)
        if stack is None or len(stack) == 0:
            raise ValueError(f'Model has no supported {side} layers')
        count = 0
        for index, layer in enumerate(stack):
            for attn_name in ('attn', 'self_attn', 'src_attn'):
                attn = getattr(layer, attn_name, None)
                if attn is None:
                    continue
                for name in TARGETS:
                    linear = getattr(attn, name, None)
                    if linear is None:
                        continue
                    if not isinstance(linear, nn.Linear):
                        raise ValueError(f'Unsupported {side}.{index}.{attn_name}.{name}')
                    targets.append((attn, name, linear))
                    count += 1
        if count == 0:
            raise ValueError(f'No LoRA attention projections found in {side}')

    for param in model.parameters():
        param.requires_grad_(False)
    for parent, name, linear in targets:
        setattr(parent, name, LoRALinear(linear, **{k: options[k] for k in ('rank', 'alpha', 'dropout')}))
    model._lora_config = options
    return model
