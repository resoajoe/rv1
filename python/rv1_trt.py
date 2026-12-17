"""
Optional TensorRT FP16 Acceleration for Resoa-V1 (RV1) v1.7+ on NVIDIA Jetson AGX Orin / CUDA GPUs.

By default, compiles the entropy-safe reconstruction submodules (`motion.warp_refine`,
`motion.tcm_base_head`, `detail_predictor`) via ONNX + TensorRT Python API (`tensorrt`),
caching engines on disk by `(resolution, param_count, sha256_weights)` with automatic
PyTorch fallback for non-matching input shapes. Entropy-path modules (`hyper.h_s`,
`motion.ms_stage1`, `motion.ms_stage2`) are excluded by default because TensorRT FP16
rounding differs from PyTorch FP16 and desynchronizes rANS across heterogeneous
encoder/decoder peers; pass `include_entropy_path=True` only for matched TRT-to-TRT peers.
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn


def _has_torch_tensorrt() -> bool:
    try:
        import torch_tensorrt  # noqa: F401
        return True
    except Exception:
        return False


def _has_tensorrt_and_onnx() -> bool:
    try:
        import tensorrt  # noqa: F401
        return True
    except Exception:
        return False


class _TrtEngineModule(nn.Module):
    """Lightweight zero-copy CUDA TensorRT engine wrapper drop-in for any single-input nn.Module."""

    def __init__(self, engine_bytes: bytes, fallback: Optional[nn.Module] = None):
        super().__init__()
        # Engines are built for one static input shape. Keep the original PyTorch module (unregistered, so the
        # codec's state_dict keys do not change) and use it for any other resolution, e.g. 1080p after a 4K build.
        self._fallback = (fallback,)
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        self.context = self.engine.create_execution_context()
        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.static_in_shape = tuple(self.engine.get_tensor_shape(self.in_name))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape) != self.static_in_shape or x.dtype != torch.float16 or not x.is_cuda:
            if self._fallback[0] is None:
                raise RuntimeError(f"TensorRT engine built for {self.static_in_shape}, got {tuple(x.shape)}")
            return self._fallback[0](x)
        x_c = x.contiguous()
        self.context.set_input_shape(self.in_name, tuple(x_c.shape))
        out_shape = tuple(self.context.get_tensor_shape(self.out_name))
        out = torch.empty(out_shape, device=x_c.device, dtype=x_c.dtype)
        self.context.set_tensor_address(self.in_name, int(x_c.data_ptr()))
        self.context.set_tensor_address(self.out_name, int(out.data_ptr()))
        stream = torch.cuda.current_stream(x_c.device).cuda_stream
        self.context.execute_async_v3(stream)
        return out


def _weights_digest(mod: nn.Module) -> str:
    """SHA-256 over a module's weights, so a cached engine is never reused for a different checkpoint."""
    h = hashlib.sha256()
    for k, v in sorted(mod.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:12]


def _build_trt_fp16_engine(mod: nn.Module, sample_input: torch.Tensor, cache_path: Optional[str] = None) -> nn.Module:
    if cache_path and os.path.isfile(cache_path):
        return _TrtEngineModule(open(cache_path, "rb").read(), fallback=mod)

    import io
    import tensorrt as trt

    onnx_buf = io.BytesIO()
    torch.onnx.export(
        mod,
        sample_input,
        onnx_buf,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
    )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_buf.getvalue()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT ONNX parse failed:\n{errs}")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build_serialized_network returned None")
    plan_bytes = bytes(plan)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            f.write(plan_bytes)
    return _TrtEngineModule(plan_bytes, fallback=mod)


def accelerate_codec_tensorrt(
    codec: nn.Module,
    pad_hw: Tuple[int, int] = (2176, 3840),
    cache_dir: Optional[str] = None,
    include_entropy_path: bool = False,
) -> bool:
    """
    In-place accelerate the hottest FP16 CUDA submodules of `ResoaV1Codec` via TensorRT FP16
    for fixed-resolution 4K/1080p streaming on NVIDIA Jetson AGX Orin.
    Returns True if TensorRT engines were attached, False if TensorRT is unavailable.
    """
    param = next(codec.parameters())
    if param.device.type != "cuda" or param.dtype != torch.float16:
        return False
    if not _has_tensorrt_and_onnx():
        print("[RV1 TRT] tensorrt Python package not installed; using PyTorch FP16 CUDA.")
        return False

    H, W = pad_hw
    dev = param.device
    sig_h = hashlib.sha256(
        f"{H}x{W}:{sum(p.numel() for p in codec.parameters())}".encode()
    ).hexdigest()[:12]

    def _cpath(name: str, mod: nn.Module) -> Optional[str]:
        if not cache_dir:
            return None
        return os.path.join(cache_dir, f"rv1_v17_{name}_{H}x{W}_{sig_h}_{_weights_digest(mod)}.plan")

    # `hyper.h_s`, `motion.ms_stage1` and `motion.ms_stage2` feed the entropy model (hyperprior parameters, temporal
    # entropy context, and the flow that warps the TCM context). TensorRT FP16 rounds differently from PyTorch FP16,
    # so accelerating them desynchronizes rANS against any stream encoded without the very same engines
    # (measured on Orin: 34.15 dB -> 18.37 dB for a PyTorch-encoded 4K I-frame). They are therefore opt-in and only
    # valid when the encoder and decoder both run these exact engines.
    entropy_path = {"ms_stage1", "ms_stage2", "h_s"}
    targets = [
        (codec.motion, "ms_stage1", torch.zeros(1, codec.motion_ch, H // 32, W // 32, device=dev, dtype=torch.float16)),
        (codec.motion, "ms_stage2", torch.zeros(1, 64, H // 16, W // 16, device=dev, dtype=torch.float16)),
        (codec.motion, "warp_refine", torch.zeros(1, 24, H // 4, W // 4, device=dev, dtype=torch.float16)),
        (codec.motion, "tcm_base_head", torch.zeros(1, codec.motion.tcm_ch, H // 8, W // 8, device=dev, dtype=torch.float16)),
        (codec, "detail_predictor", torch.zeros(1, 12, H // 4, W // 4, device=dev, dtype=torch.float16)),
        (codec.hyper, "h_s", torch.zeros(1, codec.hyper_ch, H // 64, W // 64, device=dev, dtype=torch.float16)),
    ]

    if not include_entropy_path:
        targets = [t for t in targets if t[1] not in entropy_path]

    compiled = 0
    for parent, attr, sample in targets:
        try:
            orig_mod = getattr(parent, attr)
            trt_mod = _build_trt_fp16_engine(orig_mod, sample, _cpath(attr, orig_mod))
            setattr(parent, attr, trt_mod)
            compiled += 1
        except Exception as exc:
            print(f"[RV1 TRT] Skipped {attr} ({exc}); keeping PyTorch FP16.")

    print(f"[RV1 TRT] Attached {compiled}/{len(targets)} TensorRT FP16 engines for {W}x{H}.")
    return compiled > 0
