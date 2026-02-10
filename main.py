import argparse
import sys
from pathlib import Path
from enum import Enum
from typing import Iterator

import numpy as np
import torch


SDXL_LATENT_CHANNELS = 16
MODELS_DIR = Path("models")
Q8_BLOCK_SIZE = 32
Q4_BLOCK_SIZE = 32


class QuantLevel(str, Enum):
    F32 = "f32"
    F16 = "f16"
    Q8_0 = "q8_0"
    Q5_0 = "q5_0"
    Q4_0 = "q4_0"
    Q3_K = "q3_k"
    Q2_K = "q2_k"


GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11

GGML_TYPE_MAP: dict[QuantLevel, int] = {
    QuantLevel.F32: GGML_TYPE_F32,
    QuantLevel.F16: GGML_TYPE_F16,
    QuantLevel.Q4_0: GGML_TYPE_Q4_0,
    QuantLevel.Q5_0: GGML_TYPE_Q5_0,
    QuantLevel.Q8_0: GGML_TYPE_Q8_0,
    QuantLevel.Q2_K: GGML_TYPE_Q2_K,
    QuantLevel.Q3_K: GGML_TYPE_Q3_K,
}

GGUF_METADATA_VALUE_TYPE_UINT32 = 5
GGUF_METADATA_VALUE_TYPE_STRING = 8


def quantize_q8_0(tensor: np.ndarray) -> np.ndarray:
    flat = tensor.flatten().astype(np.float32)
    pad = (-len(flat)) % Q8_BLOCK_SIZE
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, Q8_BLOCK_SIZE)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 127.0
    scales = np.where(scales == 0, 1.0, scales)
    quantized = np.round(blocks / scales).astype(np.int8)
    scales_f16 = scales.flatten().astype(np.float16)
    result_bytes = bytearray()
    for i, (scale, row) in enumerate(zip(scales_f16, quantized)):
        result_bytes += scale.tobytes()
        result_bytes += row.tobytes()
    return np.frombuffer(bytes(result_bytes), dtype=np.uint8)


def quantize_q4_0(tensor: np.ndarray) -> np.ndarray:
    flat = tensor.flatten().astype(np.float32)
    pad = (-len(flat)) % Q4_BLOCK_SIZE
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, Q4_BLOCK_SIZE)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 7.0
    scales = np.where(scales == 0, 1.0, scales)
    quantized = np.clip(np.round(blocks / scales + 8), 0, 15).astype(np.uint8)
    scales_f16 = scales.flatten().astype(np.float16)
    result_bytes = bytearray()
    for scale, row in zip(scales_f16, quantized):
        result_bytes += scale.tobytes()
        packed = row[0::2] | (row[1::2] << 4)
        result_bytes += packed.tobytes()
    return np.frombuffer(bytes(result_bytes), dtype=np.uint8)


def quantize_q5_0(tensor: np.ndarray) -> np.ndarray:
    flat = tensor.flatten().astype(np.float32)
    pad = (-len(flat)) % Q8_BLOCK_SIZE
    if pad:
        flat = np.pad(flat, (0, pad))
    blocks = flat.reshape(-1, Q8_BLOCK_SIZE)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 15.0
    scales = np.where(scales == 0, 1.0, scales)
    quantized = np.clip(np.round(blocks / scales + 16), 0, 31).astype(np.uint8)
    scales_f16 = scales.flatten().astype(np.float16)
    result_bytes = bytearray()
    for scale, row in zip(scales_f16, quantized):
        result_bytes += scale.tobytes()
        low4 = (row & 0x0F) | ((row & 0x0F) << 4)
        high1 = np.packbits(((row >> 4) & 1).reshape(-1, 8)[:, ::-1].flatten())
        result_bytes += low4[:16].tobytes()
        result_bytes += high1.tobytes()
    return np.frombuffer(bytes(result_bytes), dtype=np.uint8)


def prepare_tensor_data(
    tensor: torch.Tensor,
    level: QuantLevel,
) -> tuple[np.ndarray, int]:
    arr = tensor.float().numpy()
    ggml_type = GGML_TYPE_MAP[level]

    if level == QuantLevel.F32:
        return arr.astype(np.float32).flatten(), ggml_type
    elif level == QuantLevel.F16:
        return arr.astype(np.float16).flatten(), ggml_type
    elif level == QuantLevel.Q8_0:
        return quantize_q8_0(arr), ggml_type
    elif level == QuantLevel.Q4_0:
        return quantize_q4_0(arr), ggml_type
    elif level == QuantLevel.Q5_0:
        return quantize_q5_0(arr), ggml_type
    elif level in (QuantLevel.Q2_K, QuantLevel.Q3_K):
        print(f"  [warn] {level.value} fallback to Q8_0 (K-quants require C extension)")
        return quantize_q8_0(arr), GGML_TYPE_Q8_0
    return arr.astype(np.float32).flatten(), GGML_TYPE_F32


def write_gguf_string(f, value: str) -> None:
    encoded = value.encode("utf-8")
    f.write(np.uint64(len(encoded)).tobytes())
    f.write(encoded)


def write_gguf_metadata_kv(f, key: str, value_type: int, value_bytes: bytes) -> None:
    write_gguf_string(f, key)
    f.write(np.uint32(value_type).tobytes())
    f.write(value_bytes)


def iter_checkpoint_tensors(
    path: Path,
) -> Iterator[tuple[str, torch.Tensor]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state_dict: dict[str, torch.Tensor] = (
        checkpoint.get("state_dict") or checkpoint.get("model") or checkpoint
    )
    for name, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor) and tensor.dtype in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            yield name, tensor


def align_offset(f) -> None:
    pos = f.tell()
    aligned = (pos + GGUF_DEFAULT_ALIGNMENT - 1) & ~(GGUF_DEFAULT_ALIGNMENT - 1)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))


def quantize_checkpoint(checkpoint_path: Path, level: QuantLevel) -> Path:
    output_path = checkpoint_path.with_suffix(f".{level.value}.gguf")
    print(f"Loading: {checkpoint_path}")

    tensors: list[tuple[str, torch.Tensor]] = list(iter_checkpoint_tensors(checkpoint_path))
    print(f"  Tensors found: {len(tensors)}")

    with open(output_path, "wb") as f:
        f.write(np.uint32(GGUF_MAGIC).tobytes())
        f.write(np.uint32(GGUF_VERSION).tobytes())
        f.write(np.uint64(len(tensors)).tobytes())

        metadata: list[tuple[str, int, bytes]] = [
            ("general.architecture", GGUF_METADATA_VALUE_TYPE_STRING, None),
            ("general.name", GGUF_METADATA_VALUE_TYPE_STRING, None),
            ("sdxl.latent_channels", GGUF_METADATA_VALUE_TYPE_UINT32, None),
            ("sdxl.quantization_level", GGUF_METADATA_VALUE_TYPE_STRING, None),
        ]
        metadata_count = len(metadata)
        f.seek(4 + 4 + 8)
        f.write(np.uint64(metadata_count).tobytes())

        arch_val = "sdxl"
        arch_enc = arch_val.encode("utf-8")
        write_gguf_metadata_kv(
            f, "general.architecture", GGUF_METADATA_VALUE_TYPE_STRING,
            np.uint64(len(arch_enc)).tobytes() + arch_enc,
        )
        name_val = checkpoint_path.stem
        name_enc = name_val.encode("utf-8")
        write_gguf_metadata_kv(
            f, "general.name", GGUF_METADATA_VALUE_TYPE_STRING,
            np.uint64(len(name_enc)).tobytes() + name_enc,
        )
        write_gguf_metadata_kv(
            f, "sdxl.latent_channels", GGUF_METADATA_VALUE_TYPE_UINT32,
            np.uint32(SDXL_LATENT_CHANNELS).tobytes(),
        )
        level_enc = level.value.encode("utf-8")
        write_gguf_metadata_kv(
            f, "sdxl.quantization_level", GGUF_METADATA_VALUE_TYPE_STRING,
            np.uint64(len(level_enc)).tobytes() + level_enc,
        )

        tensor_info_start = f.tell()
        tensor_info_placeholder: list[tuple[str, list[int], int, int]] = []

        for name, tensor in tensors:
            name_enc_t = name.encode("utf-8")
            f.write(np.uint64(len(name_enc_t)).tobytes())
            f.write(name_enc_t)
            dims = list(tensor.shape)
            f.write(np.uint32(len(dims)).tobytes())
            for d in dims:
                f.write(np.uint64(d).tobytes())
            _, ggml_type = prepare_tensor_data(tensor, level)
            f.write(np.uint32(ggml_type).tobytes())
            offset_placeholder_pos = f.tell()
            f.write(np.uint64(0).tobytes())
            tensor_info_placeholder.append((name, dims, ggml_type, offset_placeholder_pos))

        align_offset(f)
        data_start = f.tell()

        tensor_offsets: list[int] = []
        for i, (name, tensor) in enumerate(tensors):
            current_offset = f.tell() - data_start
            tensor_offsets.append(current_offset)
            data, _ = prepare_tensor_data(tensor, level)
            f.write(data.tobytes())
            align_offset(f)
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(tensors)} tensors...")

        for i, (_, _, _, placeholder_pos) in enumerate(tensor_info_placeholder):
            f.seek(placeholder_pos)
            f.write(np.uint64(tensor_offsets[i]).tobytes())

    print(f"Saved: {output_path}")
    return output_path


def list_checkpoints() -> list[Path]:
    return sorted(MODELS_DIR.glob("*.checkpoint"))


def select_checkpoint(checkpoints: list[Path]) -> Path:
    print("\nAvailable models:")
    for i, path in enumerate(checkpoints):
        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"  [{i}] {path.name}  ({size_mb:.0f} MB)")
    idx = int(input("\nSelect model index: ").strip())
    return checkpoints[idx]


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
    parser = argparse.ArgumentParser(description="Quantize SDXL checkpoints to GGUF")
    parser.add_argument("--model", type=str, help="Checkpoint filename inside models/")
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
        print(f"Error: models/ directory not found")
        sys.exit(1)

    checkpoints = list_checkpoints()
    if not checkpoints:
        print("Error: no .checkpoint files found in models/")
        sys.exit(1)

    if args.model:
        checkpoint_path = MODELS_DIR / args.model
        if not checkpoint_path.exists():
            print(f"Error: {checkpoint_path} not found")
            sys.exit(1)
    else:
        checkpoint_path = select_checkpoint(checkpoints)

    if args.level:
        level = QuantLevel(args.level)
    else:
        level = select_quant_level()

    quantize_checkpoint(checkpoint_path, level)


if __name__ == "__main__":
    main()