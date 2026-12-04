"""Independent residual bottleneck adapters on each selected layer's final FFN."""
from torch import nn

ARCHITECTURE = 'ffn_output_residual_v1'


def configuration(placement='both', bottleneck_dim=64, architecture=ARCHITECTURE):
    if architecture != ARCHITECTURE:
        raise ValueError(f'Unsupported adapter architecture: {architecture}')
    if placement not in {'encoder', 'decoder', 'both'}:
        raise ValueError('Adapter placement must be encoder, decoder or both')
    if isinstance(bottleneck_dim, bool) or not isinstance(bottleneck_dim, int) or bottleneck_dim < 1:
        raise ValueError('Adapter bottleneck_dim must be a positive integer')
    return dict(architecture=architecture, placement=placement, bottleneck_dim=bottleneck_dim)


class BottleneckAdapter(nn.Module):
    def __init__(self, hidden_dim, bottleneck_dim):
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, hidden_dim)
        # Keep the original model's function at initialization. Down learns after Up moves.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        return hidden + self.up(self.activation(self.down(hidden)))


class AdaptedFeedForward(nn.Module):
    def __init__(self, base, hidden_dim, bottleneck_dim):
        super().__init__()
        self.base = base
        self.adapter = BottleneckAdapter(hidden_dim, bottleneck_dim)
        parameter = next(base.parameters())
        self.adapter.to(device=parameter.device, dtype=parameter.dtype)
        self.train(base.training)

    def forward(self, hidden):
        return self.adapter(self.base(hidden))


def apply(model, placement='both', bottleneck_dim=64, architecture=ARCHITECTURE):
    options = configuration(placement, bottleneck_dim, architecture)
    if any(isinstance(module, AdaptedFeedForward) for module in model.modules()):
        raise ValueError('Adapters have already been injected into this model')
    targets = []
    for side, name in [('encoder', 'encoders'), ('decoder', 'decoders')]:
        if placement not in {side, 'both'}:
            continue
        stack = getattr(getattr(model, side, None), name, None)
        if stack is None or len(stack) == 0:
            raise ValueError(f'Model has no supported {side} layers')
        for index, layer in enumerate(stack):
            ff = getattr(layer, 'feed_forward', None)
            if not isinstance(getattr(ff, 'w_2', None), nn.Linear):
                raise ValueError(f'Unsupported final FFN at {side}.{name}.{index}')
            dimension = ff.w_2.out_features
            if dimension != getattr(layer, 'size', None) or bottleneck_dim >= dimension:
                raise ValueError('Expected layer hidden size > adapter bottleneck_dim')
            targets.append((layer, dimension))
    # Validate all targets before changing the model. Original heads, norms and embeddings stay frozen.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for layer, dimension in targets:
        layer.feed_forward = AdaptedFeedForward(layer.feed_forward, dimension, bottleneck_dim)
    model._adapter_config = options
    return model
