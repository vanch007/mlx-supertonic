# mlx-supertonic

Apple Silicon MLX runtime for Supertonic 3 text-to-speech.

This repository has been converted from the original multi-runtime Supertonic
example project into a single MLX-first Python project. The runtime package is
`py/mlx_supertonic`, and the model assets live in `assets/mlx`.

## Status

- Runtime: MLX only
- Python package: `mlx-supertonic`
- CLI: `py/example_mlx.py`
- Model assets: `assets/mlx`
- Voice styles: `assets/voice_styles`
- Removed runtime dependencies: `onnx`, `onnxruntime`
- Removed legacy examples: C++, C#, Flutter, Go, iOS, Java, Node.js, Rust,
  Swift, and web ONNX demos

The runtime does not read `.onnx` files. The four Supertonic components are
stored as MLX graph assets:

- `duration_predictor`
- `text_encoder`
- `vector_estimator`
- `vocoder`

## Layout

```text
mlx-supertonic/
  assets/
    mlx/
      duration_predictor/
      text_encoder/
      vector_estimator/
      vocoder/
      tts.json
      unicode_indexer.json
    voice_styles/
      M1.json ... M5.json
      F1.json ... F5.json
  py/
    example_mlx.py
    mlx_supertonic/
      graph.py
      pipeline.py
    pyproject.toml
    requirements.txt
    uv.lock
```

## Quick Start

```bash
cd /Users/vanch/mlx-supertonic/py
uv sync
uv run python example_mlx.py
```

By default this uses `../assets/mlx`, `../assets/voice_styles/M1.json`, and
writes WAV files to `py/results_mlx/`.

## Examples

Single utterance:

```bash
cd /Users/vanch/mlx-supertonic/py
uv run python example_mlx.py \
  --text "A gentle breeze moved through the open window." \
  --lang en \
  --voice-style ../assets/voice_styles/M1.json
```

Batch synthesis:

```bash
cd /Users/vanch/mlx-supertonic/py
uv run python example_mlx.py \
  --batch \
  --voice-style ../assets/voice_styles/M1.json ../assets/voice_styles/F1.json \
  --text "Hello." "Good morning." \
  --lang en en
```

Long-form synthesis:

```bash
cd /Users/vanch/mlx-supertonic/py
uv run python example_mlx.py \
  --voice-style ../assets/voice_styles/M1.json \
  --text "Long text is automatically split into chunks when batch mode is not used."
```

## CLI Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--model-dir` | `../assets/mlx` | MLX model asset directory |
| `--voice-style` | `../assets/voice_styles/M1.json` | Voice style JSON path(s) |
| `--text` | sample English sentence | Text(s) to synthesize |
| `--lang` | `en` | Language code(s) |
| `--total-step` | `8` | Denoising steps |
| `--speed` | `1.05` | Speech speed factor |
| `--n-test` | `1` | Number of generations |
| `--save-dir` | `results_mlx` | Output directory |
| `--batch` | disabled | Batch processing mode |

## Features Preserved

- Single-utterance synthesis
- Batch synthesis
- Long-form chunking
- Speed control
- Multiple preset voice styles
- 31-language text preprocessing
- 16-bit WAV output through `soundfile`

## Verification

The current MLX-only runtime has been smoke-tested with:

```bash
cd /Users/vanch/mlx-supertonic/py
uv run python example_mlx.py --text "Hello." --total-step 8 --n-test 1
uv run python example_mlx.py \
  --batch \
  --voice-style ../assets/voice_styles/M1.json ../assets/voice_styles/F1.json \
  --text "Hello." "Good morning." \
  --lang en en \
  --total-step 1 \
  --n-test 1
```

The Python environment was also checked to confirm that `onnx` and
`onnxruntime` are not installed as runtime dependencies.

## License

Sample code is MIT licensed. Model asset licensing follows the upstream
Supertonic model license in `assets/LICENSE`.
