import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        lora = x @ self.lora_A.t()
        lora = self.dropout(lora)
        lora = lora @ self.lora_B.t()
        return self.base(x) + lora * self.scale


class LoRAConv2d1x1(nn.Module):
    def __init__(self, base: nn.Conv2d, r=8, alpha=16, dropout=0.0):
        super().__init__()
        assert base.kernel_size == (1, 1), "Only 1x1 conv supported in this wrapper"
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        in_ch = base.in_channels
        out_ch = base.out_channels
        self.lora_A = nn.Parameter(torch.zeros(r, in_ch, 1, 1))
        self.lora_B = nn.Parameter(torch.zeros(out_ch, r, 1, 1))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        nn.init.zeros_(self.lora_B)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        lora = F.conv2d(x, self.lora_A)
        lora = self.dropout(lora)
        lora = F.conv2d(lora, self.lora_B)
        return self.base(x) + lora * self.scale


def apply_lora(model, r=8, alpha=16, dropout=0.0, target_linear=True, target_conv1x1=True, device='cuda'):
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if target_linear and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout).to(device))
            elif target_conv1x1 and isinstance(child, nn.Conv2d) and child.kernel_size == (1, 1):
                setattr(module, child_name, LoRAConv2d1x1(child, r, alpha, dropout).to(device))
    return model


def lora_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]
