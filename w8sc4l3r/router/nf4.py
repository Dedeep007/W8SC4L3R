"""Bounded inference loader for local, prequantized bitsandbytes checkpoints."""

import json
import math
import mmap
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

from .v4 import MIB, WeightPager, ZeroResidual, kv_bytes, mlp_paths, plan_placement
from .v5 import (Int8Head, MappedEmbedding, check_host_budget, check_mapping_budget,
                 plan_projections, projection_paths)


class ResourceGuard:
    """Periodic stop checks for the single-GPU CLI and benchmark processes."""

    def __init__(self):
        self.last = self.peak = 0
        self.min_ram = self.min_vram = float("inf")

    def __call__(self):
        import psutil

        ram = psutil.virtual_memory().available
        free = torch.cuda.mem_get_info()[0]
        self.min_ram = min(self.min_ram, ram)
        self.min_vram = min(self.min_vram, free)
        if ram < 3072 * MIB:
            raise MemoryError("System RAM reserve reached")
        if free < 320 * MIB:
            raise MemoryError("GPU reserve reached")
        if time.monotonic() - self.last > 8:
            temp = int(subprocess.check_output([
                "nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"
            ], text=True, timeout=5).strip())
            if temp >= 82:
                raise RuntimeError("GPU temperature guard reached")
            self.peak = max(temp, self.peak)
            self.last = time.monotonic()


def available_budget(limit_mib, device):
    """Leave space for the desktop, CUDA driver and other GPU consumers."""
    import psutil

    if psutil.virtual_memory().available < 4 * 1024 * MIB:
        raise MemoryError("Less than 4 GiB of system RAM available")
    free, total = torch.cuda.mem_get_info(device)
    cap = min(int(limit_mib * MIB), free - 512 * MIB, total - 1024 * MIB)
    if cap < 512 * MIB:
        raise MemoryError("Insufficient free CUDA memory after safety reserve")
    return cap


def _files(folder):
    index = folder / "model.safetensors.index.json"
    if not index.exists():
        return [folder / "model.safetensors"]
    names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    if any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
        raise ValueError("Expected local safetensors shard names")
    return [folder / name for name in sorted(names)]


def _inventory(files):
    # Read validated slices without materializing any parameter tensors.
    sizes, owners = {}, {}
    widths = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1, "I32": 4, "I64": 8}
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in owners:
                    raise ValueError(f"Duplicate tensor {key}")
                view = f.get_slice(key)
                sizes[key] = math.prod(view.get_shape()) * widths[view.get_dtype()]
                owners[key] = file
    return sizes, owners


@contextmanager
def _weights(file, sizes, owners, per_tensor, immutable=()):
    """After safe_open validation, avoid retaining whole-shard COW mappings.

    Windows charges commit for the entire copy-on-write view. Give each
    retained tensor its own private mapping. torch.frombuffer owns a reference
    to the mapping, so its lifetime follows the last remaining tensor view.
    """
    if not per_tensor:
        with safe_open(file, framework="pt", device="cpu") as f:
            yield f.get_tensor
        return
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
              "U8": torch.uint8, "I8": torch.int8, "I32": torch.int32, "I64": torch.int64}
    with file.open("rb") as source:
        length = int.from_bytes(source.read(8), "little")
        if length > 100_000_000:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(source.read(length))

        def get(key):
            info = header[key]
            start, end = info["data_offsets"]
            dtype = dtypes[info["dtype"]]
            count = math.prod(info["shape"])
            if (owners[key] != file or start < 0 or end - start != sizes[key]
                    or count * dtype.itemsize != sizes[key] or not count):
                raise ValueError(f"Invalid tensor layout for {key}")
            offset = 8 + length + start
            padding = offset % mmap.ALLOCATIONGRANULARITY
            # Only unpinned pager sources are immutable. They are exclusively
            # read by copy_ and never installed as torch parameters.
            access = mmap.ACCESS_READ if key in immutable else mmap.ACCESS_COPY
            view = mmap.mmap(source.fileno(), padding + sizes[key], access=access,
                             offset=offset - padding)
            return torch.frombuffer(view, dtype=dtype, count=count, offset=padding).view(info["shape"])

        yield get


def load_nf4(folder, *, limit_mib=4800, max_tokens=256, skip=(), priority=None,
             max_pin_mib=512, device="cuda:0", spread=True, plan_only=False,
             v5=False, check=None, int8_head=False, stage_pageable=False, v6=False, v7=False,
             single_slot=False):
    """Build a dedicated evaluation model without a full-precision intermediate.

    The returned model is inference-only. Never move it, train it, save its
    state_dict or reuse its cache across different routes. Paged parameters
    share slot storage. For a new route reload from the original checkpoint.
    """
    import bitsandbytes as bnb
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    v5 = v5 or v6 or v7
    if single_slot and not v7:
        raise ValueError("Single-slot paging requires whole-layer replay")
    slots = 1 if single_slot else 2
    skip = tuple(skip)
    if v7 and (skip or v6):
        raise ValueError("V7 always verifies with all target layers")
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("NF4 loader requires CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if max_pin_mib < 0 or max_pin_mib > 1024:
        raise ValueError("Pinned memory cap must be between 0 and 1024 MiB")
    if int8_head and not v5:
        raise ValueError("Output compression requires V5")
    cap = available_budget(limit_mib, device)
    folder = Path(folder)
    config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    quant = getattr(config, "quantization_config", {})
    if (getattr(config, "auto_map", None) or quant.get("bnb_4bit_quant_type") != "nf4"
            or not quant.get("load_in_4bit") or quant.get("quant_method") != "bitsandbytes"):
        raise ValueError("Expected local bitsandbytes NF4 weights without remote code")
    if not 0 < max_tokens <= config.max_position_embeddings:
        raise ValueError("Invalid context budget")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    names = mlp_paths(model)
    mlps = names
    files = _files(folder)
    if v5:
        lengths = [file.stat().st_size for file in files]
        check_mapping_budget(max(lengths))
    sizes, owners = _inventory(files)
    packed = {k.split(".quant_state.")[0] for k in sizes if k.endswith(".quant_state.bitsandbytes__nf4")}
    workspace = (640 if v5 else 448) * MIB + kv_bytes(config, max_tokens)
    if workspace >= cap:
        raise MemoryError("Context cache and scratch space exceed the requested budget")
    if v5:
        import psutil

        if (skip and not v6) or priority is not None or not spread or config.tie_word_embeddings:
            raise ValueError("V5 requires untied embeddings and an unmodified dense route")
        if max_tokens > 256 or getattr(config, "pretraining_tp", 1) != 1:
            raise ValueError("V5 supports up to 256 tokens and unsharded projections")
        names = projection_paths(config.model_type, names)
        blocks = {name + ".weight": i for i, name in enumerate(names)}
        if set(blocks) != packed or "model.embed_tokens.weight" not in sizes:
            raise ValueError("Expected NF4 attention and MLP weights and a floating embedding")
        layer_sizes = [sizes[k] for k in blocks]
        fixed = sum(sizes.values()) - sum(layer_sizes) - sizes["model.embed_tokens.weight"]
        if int8_head:
            if "lm_head.weight" not in sizes or model.lm_head.bias is not None:
                raise ValueError("Expected a separate bias-free output matrix")
            fixed += Int8Head.storage_bytes(*model.lm_head.weight.shape) - sizes["lm_head.weight"]
        if v7:
            if config.model_type != "qwen2":
                raise ValueError("V7 single-token replay currently supports Qwen2")
            # Reuse each layer's projections for all proposed positions before
            # evicting them. Include Q/K/V/O so attention can also be paged.
            names = tuple(path.rsplit(".", 1)[0] for path in mlps)
            blocks = {key: index // 7 for key, index in blocks.items()}
            groups = [sum(layer_sizes[i:i + 7]) for i in range(0, len(layer_sizes), 7)]
            plan = plan_placement(groups, fixed, cap - workspace, slots=slots)
        elif v6:
            from .v6 import routed_plan
            plan = routed_plan(names, layer_sizes, fixed, cap - workspace, mlps, skip, sizes)
        else:
            plan = plan_projections(names, layer_sizes, fixed, cap - workspace)
        if not plan_only:
            check_host_budget(plan.transfer_bytes, max_pin_mib * MIB, psutil.virtual_memory().available)
            check_mapping_budget(plan.transfer_bytes + sizes["model.embed_tokens.weight"]
                                 + sizes["lm_head.weight"] + max_pin_mib * MIB)
            check = check or ResourceGuard()
    else:
        blocks = {key: i for i, name in enumerate(names) for key in packed if key.startswith(name + ".")}
        layer_sizes = [sum(sizes[k] for k, idx in blocks.items() if i == idx) for i in range(len(names))]
        fixed = sum(sizes.values()) - sum(layer_sizes)
        plan = plan_placement(layer_sizes, fixed, cap - workspace, skip=skip, priority=priority, spread=spread)
    if plan_only:
        return plan
    for i in (skip if v6 else plan.skipped):
        owner, _, attr = mlps[i].rpartition(".")
        setattr(model.get_submodule(owner), attr, ZeroResidual())
    pager = (WeightPager(plan, device, max_pin_mib * MIB, stage_pageable=stage_pageable, slots=slots)
             if plan.streamed else None)
    # The safetensors CPU views remain mapped for unpinned streamed weights.
    parameters = list(model.named_parameters())
    immutable = ({k for k in packed if blocks[k] in plan.streamed}
                 if v5 and not max_pin_mib else set())
    for file in files:
        with _weights(file, sizes, owners, per_tensor=v5, immutable=immutable) as get_tensor:
            for idx, (key, original) in enumerate(parameters):
                if owners.get(key) != file:
                    continue
                if check and idx % 32 == 0:
                    check()
                    if v5:
                        check_mapping_budget()
                path, _, attr = key.rpartition(".")
                module = model.get_submodule(path)
                data = get_tensor(key)
                if key in packed:
                    if not isinstance(module, nn.Linear) or attr != "weight" or data.dtype != torch.uint8:
                        raise ValueError(f"Unsupported packed projection {key}")
                    if blocks.get(key) in plan.streamed:
                        data = pager.bind(blocks[key], data)
                    linear = bnb.nn.Linear4bit(
                        module.in_features, module.out_features, bias=False, device="meta",
                        compute_dtype=torch.bfloat16, quant_type="nf4",
                    )
                    linear.bias = module.bias
                    stats = {k: get_tensor(k) for k in sizes if k.startswith(key + ".")}
                    linear.weight = bnb.nn.Params4bit.from_prequantized(
                        data, stats, device=device, module=linear
                    )
                    if tuple(linear.weight.quant_state.shape) != tuple(original.shape):
                        raise ValueError(f"Quantization metadata mismatch for {key}")
                    parent, _, name = path.rpartition(".")
                    setattr(model.get_submodule(parent), name, linear)
                else:
                    if data.shape != original.shape or not data.is_floating_point():
                        raise ValueError(f"Unexpected weight {key}")
                    if v5 and key == "model.embed_tokens.weight":
                        model.set_input_embeddings(MappedEmbedding(data, device))
                    elif int8_head and key == "lm_head.weight":
                        model.set_output_embeddings(Int8Head(data, device))
                    else:
                        setattr(module, attr, nn.Parameter(data.to(device, torch.bfloat16), requires_grad=False))
    if config.tie_word_embeddings:
        model.tie_weights()
    missing = [k for k, p in model.named_parameters() if p.is_meta]
    if missing:
        raise ValueError(f"Missing checkpoint tensors: {missing[:3]}")
    for module in model.modules():
        for name, tensor in module.named_buffers(recurse=False):
            setattr(module, name, tensor.to(device))
    if v7:
        from .v7 import install_replay
        install_replay(model)
    model.eval()
    if pager:
        pager.attach(model, names)
    if v5:
        model._v5_device = device
    model._v4_paged = pager is not None
    model._v4_max_tokens = max_tokens

    def guard(model, args, kwargs):
        if v5:
            check_mapping_budget()
        if check:
            check()
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.ndim != 2 or ids.size(0) != 1 or torch.is_grad_enabled():
            raise ValueError("NF4 expects batch-one input_ids under no_grad or inference_mode")
        past = kwargs.get("past_key_values")
        from transformers import StaticCache
        if isinstance(past, StaticCache):
            if past.get_max_cache_shape() > max_tokens or ids.size(1) > past.get_max_cache_shape():
                raise ValueError("Static cache exceeds NF4 context budget")
            return
        previous = 0
        if past is not None:
            previous = past.get_seq_length() if hasattr(past, "get_seq_length") else past[0][0].size(-2)
        if ids.size(1) + previous > max_tokens:
            raise ValueError("Requested sequence exceeds NF4 context budget")

    model.register_forward_pre_hook(guard, with_kwargs=True, prepend=True)
    return model, plan, pager
