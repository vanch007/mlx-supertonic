# mlx-supertonic Python

Python MLX inference for Supertonic 3.

## Install

```bash
uv sync
```

Runtime dependencies are `mlx`, `numpy`, `soundfile`, `librosa`, and `PyYAML`.
The runtime does not require `onnx` or `onnxruntime`.

## Run

```bash
uv run python example_mlx.py
```

Default settings:

- Model directory: `../assets/mlx`
- Voice style: `../assets/voice_styles/M1.json`
- Output directory: `results_mlx`
- Total denoising steps: `8`
- Generations: `1`

## Batch

```bash
uv run python example_mlx.py \
  --batch \
  --voice-style ../assets/voice_styles/M1.json ../assets/voice_styles/F1.json \
  --text "Hello." "Good morning." \
  --lang en en
```

## Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--model-dir` | `../assets/mlx` | mlx-supertonic model asset directory |
| `--voice-style` | `../assets/voice_styles/M1.json` | Voice style JSON path(s) |
| `--text` | sample English sentence | Text(s) to synthesize |
| `--lang` | `en` | Language code(s) |
| `--total-step` | `8` | Denoising steps |
| `--speed` | `1.05` | Speech speed factor |
| `--n-test` | `1` | Number of generations |
| `--save-dir` | `results_mlx` | Output directory |
| `--batch` | disabled | Batch processing mode |
