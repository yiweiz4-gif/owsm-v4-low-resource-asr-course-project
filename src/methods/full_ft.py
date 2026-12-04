def apply(model):
    for param in model.parameters():
        param.requires_grad = True

    return model
