"""Stand-in for peft, used by the smoke test only when peft is not installed: trains q_proj weights directly."""


class LoraConfig:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def get_peft_model(model, cfg):
    for n, p in model.named_parameters():
        p.requires_grad_("q_proj" in n)
    model.print_trainable_parameters = lambda: print("[stub peft] training q_proj")
    model.merge_and_unload = lambda: model
    return model
