"""V5 inference placement for large local NF4 decoders."""

import sys
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .v4 import MIB, plan_placement


class MappedEmbedding(nn.Module):
    """Keep the CPU safetensors view alive. Transfer only the selected rows."""

    def __init__(self, table, device):
        super().__init__()
        if table.device.type != "cpu" or table.ndim != 2 or not table.is_floating_point():
            raise ValueError("Expected a floating-point CPU embedding matrix")
        self.weight = nn.Parameter(table, requires_grad=False)
        self.output_device = torch.device(device)

    def forward(self, ids):
        rows = F.embedding(ids.cpu(), self.weight)
        return rows.to(device=self.output_device, dtype=torch.bfloat16)


class Int8Head(nn.Module):
    """Optional weight-only output compression. No full-size CUDA temporary."""

    @staticmethod
    def storage_bytes(rows, width):
        return rows * (width + 4)  # int8 matrix and one FP32 scale per vocabulary row

    @torch.no_grad()
    def __init__(self, table, device):
        super().__init__()
        rows, width = table.shape
        # Bound one FP32 quantization tile to 64 MiB, including on wider models.
        self.tile = max(1, min(4096, (64 * MIB) // (width * 4)))
        self.register_buffer("packed", torch.empty(rows, width, dtype=torch.int8, device=device))
        self.register_buffer("scale", torch.empty(rows, dtype=torch.float32, device=device))
        for offset in range(0, rows, self.tile):
            part = slice(offset, offset + self.tile)
            tile = table[part].to(device=device, dtype=torch.float32, copy=True)
            lo, hi = torch.aminmax(tile, dim=1)
            scale = torch.maximum(-lo, hi).clamp_min_(1e-20).div_(127)
            self.scale[part].copy_(scale)
            self.packed[part].copy_(tile.div_(scale[:, None]).round_().clamp_(-127, 127))
            del tile

    def forward(self, x):
        # Apply each row scale after the dot product, so only the active tile
        # needs a BF16 conversion, and activations retain their original range.
        parts = [F.linear(x, chunk.to(x.dtype)) for chunk in self.packed.split(self.tile)]
        return (torch.cat(parts, dim=-1).float() * self.scale).to(x.dtype)


def projection_paths(model_type, mlps):
    """Order by actual forward calls, independent of checkpoint key ordering."""
    if model_type not in ("qwen2", "mistral", "llama"):
        raise ValueError("V5 requires a supported decoder with separate Q/K/V projections")
    paths = []
    for mlp in mlps:
        attention = mlp.rsplit(".", 1)[0] + ".self_attn"
        paths.extend(f"{attention}.{part}_proj" for part in ("q", "k", "v", "o"))
        paths.extend(f"{mlp}.{part}_proj" for part in ("gate", "up", "down"))
    return tuple(paths)


def plan_projections(names, sizes, fixed, budget):
    """Prefer small attention projections, then fill spare bytes with MLPs.

    Slots are sized to one projection. Every attention and MLP still executes.
    When the full attention stack fits, spread MLP transfers across depth.
    """
    attention = [i for i, name in enumerate(names) if ".self_attn." in name]
    mlps = [i for i, name in enumerate(names) if ".mlp." in name]
    if len(sizes) != len(names) or not attention or not mlps:
        raise ValueError("Expected attention and MLP projection sizes")
    order = sorted(attention, key=lambda i: sizes[i]) + mlps
    priority = [0] * len(names)
    for rank, idx in enumerate(order):
        priority[idx] = len(order) - rank
    plan = plan_placement(sizes, fixed, budget, priority=priority)
    if not plan.streamed:
        return plan
    # Identical sizes can be redistributed without changing the memory bound.
    streamed = set(plan.streamed)
    for group in (attention, mlps):
        for size in set(sizes[i] for i in group):
            indices = [i for i in group if sizes[i] == size]
            n = len(streamed.intersection(indices))
            streamed.difference_update(indices)
            streamed.update(indices[(j + 1) * len(indices) // n - 1] for j in range(n))
    return replace(plan, resident=tuple(i for i in range(len(names)) if i not in streamed),
                   streamed=tuple(sorted(streamed)))


def check_host_budget(transfer_bytes, pin_limit, available):
    # Allow for mapped weights, pinned duplicates, and desktop headroom.
    required = transfer_bytes + min(transfer_bytes, pin_limit) + 3072 * MIB
    if required > available:
        raise MemoryError(f"V5 needs {required / MIB:.0f} MiB available RAM including reserve")


def check_mapping_budget(mapping_bytes=0):
    """Windows can charge commit for an entire copy-on-write file mapping."""
    if sys.platform != "win32":
        return
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in ("physical", "available", "commit_limit",
                                                "commit_free", "virtual", "virtual_free", "extended")
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    if status.commit_free < mapping_bytes + 3072 * MIB:
        raise MemoryError("Insufficient Windows commit reserve for V5 mappings")


def load_v5(folder, **kwargs):
    """Dense projection paging. Optional int8_head=True changes the output weights."""
    from .nf4 import load_nf4
    return load_nf4(folder, v5=True, **kwargs)
