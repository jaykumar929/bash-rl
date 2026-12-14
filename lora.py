import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        assert isinstance(base, nn.Linear) and r > 0
        self.base = base.requires_grad_(False)
        self.scale = alpha / r
        self.enabled = True
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        delta = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B)
        return y + (self.scale * delta).to(y.dtype)


def inject_lora(model, target_modules=("q_proj", "k_proj", "v_proj", "o_proj"), r=8, alpha=16):
    targets = set(target_modules)
    layers = [(name, layer) for name, layer in model.named_modules() if name.split(".")[-1] in targets]
    assert layers and r > 0
    assert all(isinstance(layer, nn.Linear) for _, layer in layers)
    model.requires_grad_(False)
    for name, layer in layers:
        parent, _, key = name.rpartition(".")
        setattr(model.get_submodule(parent), key, LoRALinear(layer, r, alpha))
    return model


def set_lora(model, enabled):
    for layer in model.modules():
        if isinstance(layer, LoRALinear):
            layer.enabled = enabled


def print_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable {trainable:,} ({trainable / total:.2%}) | frozen {total - trainable:,}")


if __name__ == "__main__":
    model = nn.ModuleDict({"q_proj": nn.Linear(8, 4)})
    x = torch.randn(2, 3, 8)
    original = model.q_proj(x).detach()
    inject_lora(model, r=2)
    print_params(model)
    assert torch.equal(model.q_proj(x), original)
    model.q_proj(x).sum().backward()
    assert model.q_proj.B.grad.abs().sum() > 0 and model.q_proj.base.weight.grad is None
    model.q_proj.B.detach().fill_(1)
    assert not torch.equal(model.q_proj(x), original)
    set_lora(model, False)
    assert torch.equal(model.q_proj(x), original)
