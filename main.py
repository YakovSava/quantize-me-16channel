import argparse
import sys
from pathlib import Path
from enum import Enum
from typing import Iterator

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
import gguf


SDXL_LATENT_CHANNELS = 16
MODELS_DIR = Path("models")


class QuantLevel(str, Enum):
    F32 = "f32"
    F16 = "f16"
    Q8_0 = "q8_0"
    Q5_0 = "q5_0"
    Q4_0 = "q4_0"
    Q3_K = "q3_k"
    Q2_K = "q2_k"


GGML_TYPE_MAP: dict[QuantLevel, gguf.GGMLQuantizationType] = {
    QuantLevel.F32: gguf.GGMLQuantizationType.F32,
    QuantLevel.F16: gguf.GGMLQuantizationType.F16,
    QuantLevel.Q8_0: gguf.GGMLQuantizationType.Q8_0,
    QuantLevel.Q5_0: gguf.GGMLQuantizationType.Q5_0,
    QuantLevel.Q4_0: gguf.GGMLQuantizationType.Q4_0,
    QuantLevel.Q3_K: gguf.GGMLQuantizationType.Q3_K, # WARN: NotImplementedError
    QuantLevel.Q2_K: gguf.GGMLQuantizationType.Q2_K, # WARN: NotImplementedError
}

QUANT_BLOCK_SIZES: dict[QuantLevel, int] = {
    QuantLevel.Q8_0: 32,
    QuantLevel.Q5_0: 32,
    QuantLevel.Q4_0: 32,
    QuantLevel.Q3_K: 256,
    QuantLevel.Q2_K: 256,
}


def resolve_effective_level(tensor: torch.Tensor, level: QuantLevel) -> QuantLevel:
    if level in (QuantLevel.F32, QuantLevel.F16):
        return level
    if tensor.ndim == 0 or tensor.numel() == 0:
        return QuantLevel.F16
    block_size = QUANT_BLOCK_SIZES.get(level, 32)
    if tensor.shape[-1] % block_size != 0:
        return QuantLevel.F16
    return level


def quantize_tensor(
    tensor: torch.Tensor,
    level: QuantLevel,
) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    effective = resolve_effective_level(tensor, level)
    if effective != level:
        block_size = QUANT_BLOCK_SIZES.get(level, 32)
        print(f"  [fallback F16] shape={list(tensor.shape)} not divisible by {block_size}")

    arr = tensor.float().numpy()
    quant_type = GGML_TYPE_MAP[effective]

    if effective == QuantLevel.F32:
        return arr.astype(np.float32), quant_type
    elif effective == QuantLevel.F16:
        return arr.astype(np.float16), quant_type
    else:
        return gguf.quants.quantize(arr, quant_type), quant_type


def iter_safetensors_tensors(
    path: Path,
) -> Iterator[tuple[str, torch.Tensor]]:
    state_dict: dict[str, torch.Tensor] = safetensors_load(path, device="cpu")
    for name, tensor in state_dict.items():
        if tensor.dtype in (torch.float32, torch.float16, torch.bfloat16):
            yield name, tensor


def quantize_checkpoint(checkpoint_path: Path, level: QuantLevel) -> Path:
    output_path = checkpoint_path.with_suffix(f".{level.value}.gguf")
    print(f"Loading: {checkpoint_path}")

    tensors: list[tuple[str, torch.Tensor]] = list(iter_safetensors_tensors(checkpoint_path))
    print(f"  Tensors found: {len(tensors)}")

    writer = gguf.GGUFWriter(str(output_path), arch="sdxl")
    writer.add_uint32("sdxl.latent_channels", SDXL_LATENT_CHANNELS)
    writer.add_string("sdxl.quantization_level", level.value)
    writer.add_string("general.name", checkpoint_path.stem)

    for i, (name, tensor) in enumerate(tensors):
        data, quant_type = quantize_tensor(tensor, level)
        writer.add_tensor(name, data, raw_dtype=quant_type)
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(tensors)} tensors...")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Saved: {output_path}")
    return output_path


def list_safetensors() -> list[Path]:
    return sorted(MODELS_DIR.glob("*.safetensors"))


def select_model(models: list[Path]) -> Path:
    print("\nAvailable models:")
    for i, path in enumerate(models):
        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"  [{i}] {path.name}  ({size_mb:.0f} MB)")
    idx = int(input("\nSelect model index: ").strip())
    return models[idx]


def select_quant_level() -> QuantLevel:
    levels = list(QuantLevel)
    descriptions: dict[QuantLevel, str] = {
        QuantLevel.F32: "no quantization, full precision (~4 bytes/param)",
        QuantLevel.F16: "half precision (~2 bytes/param)",
        QuantLevel.Q8_0: "8-bit quantization (~1 byte/param)  [recommended]",
        QuantLevel.Q5_0: "5-bit quantization (~0.6 bytes/param)",
        QuantLevel.Q4_0: "4-bit quantization (~0.5 bytes/param)",
        QuantLevel.Q3_K: "3-bit K-quantization (~0.4 bytes/param)  [lossy]",
        QuantLevel.Q2_K: "2-bit K-quantization (~0.3 bytes/param)  [very lossy]",
    }
    print("\nQuantization levels (higher = smaller file, more quality loss):")
    for i, lvl in enumerate(levels):
        print(f"  [{i}] {lvl.value:8s}  {descriptions[lvl]}")
    idx = int(input("\nSelect quantization level index: ").strip())
    return levels[idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize SDXL safetensors to GGUF")
    parser.add_argument("--model", type=str, help="Safetensors filename inside models/")
    parser.add_argument(
        "--level",
        type=str,
        choices=[lvl.value for lvl in QuantLevel],
        help="Quantization level",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not MODELS_DIR.exists():
        print("Error: models/ directory not found")
        sys.exit(1)

    models = list_safetensors()
    if not models:
        print("Error: no .safetensors files found in models/")
        sys.exit(1)

    if args.model:
        model_path = MODELS_DIR / args.model
        if not model_path.exists():
            print(f"Error: {model_path} not found")
            sys.exit(1)
    else:
        model_path = select_model(models)

    level = QuantLevel(args.level) if args.level else select_quant_level()

    quantize_checkpoint(model_path, level)


if __name__ == "__main__":
    main()