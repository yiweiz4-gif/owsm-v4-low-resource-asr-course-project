"""Method construction shared by training and checkpoint evaluation."""


def apply_method(model, method, options=None):
    options = options or {}
    if method == 'full_ft':
        if options:
            raise ValueError('full_ft has no method-specific options')
        from . import full_ft
        return full_ft.apply(model)
    if method == 'adapter':
        from . import adapter
        return adapter.apply(model, **options)
    if method == 'lora':
        from . import lora
        return lora.apply(model, **options)
    raise ValueError(f'Unknown method: {method}')
