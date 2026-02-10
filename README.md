# SDXL GGUF Quantizer

Quantizes Stable Diffusion XL checkpoints (16-channel latent space) into GGUF format. Pure Python — no llama.cpp build required.

## Requirements

```
torch
numpy
```

## Usage

Place `.checkpoint` files into the `models/` directory.

**Interactive mode** — select model and quantization level from a menu:
```bash
python main.py
```

**CLI mode:**
```bash
python main.py --model my_model.checkpoint --level q8_0
```

Output is written to the same directory as the source file:
```
models/my_model.q8_0.gguf
```

## Quantization Levels

| Level  | ~Bytes/param | Notes                              |
|--------|--------------|------------------------------------|
| `f32`  | 4.0          | No quantization, full precision    |
| `f16`  | 2.0          | Half precision, no quality loss    |
| `q8_0` | 1.0          | **Recommended** — minimal loss     |
| `q5_0` | 0.6          | Good balance                       |
| `q4_0` | 0.5          | Noticeable loss on fine details    |
| `q3_k` | 0.4          | Lossy, falls back to q8_0*         |
| `q2_k` | 0.3          | Very lossy, falls back to q8_0*    |

\* K-quants (q2_k, q3_k) require a native C extension from llama.cpp for a correct implementation. This script falls back to q8_0 to avoid producing incorrect weights.

## GGUF Metadata Written

| Key                        | Value                      |
|----------------------------|----------------------------|
| `general.architecture`     | `sdxl`                     |
| `general.name`             | checkpoint filename (stem) |
| `sdxl.latent_channels`     | `16`                       |
| `sdxl.quantization_level`  | selected level string      |

## Compatibility

The script loads any PyTorch checkpoint that contains a state dict (top-level dict, or nested under `state_dict` / `model` keys). Tensor dtypes `float32`, `float16`, and `bfloat16` are all handled.

The written GGUF metadata is tailored for SDXL architectures with a 16-channel VAE (e.g. SDXL 1.0, SDXL Turbo, Pony Diffusion XL). Using this script on SD 1.5 or SD 2.x models will produce a valid GGUF file, but the architecture metadata will be incorrect — loaders such as ComfyUI or stable-diffusion.cpp may misinterpret the file.