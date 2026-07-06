import argparse
import os

import mlx.core as mx
import numpy as np
import soundfile as sf

from mlx_supertonic import load_text_to_speech, load_voice_style
from mlx_supertonic.pipeline import sanitize_filename, timer


def parse_args():
    parser = argparse.ArgumentParser(description="TTS inference with MLX")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="../assets/mlx",
        help="Path to mlx_supertonic model assets.",
    )
    parser.add_argument("--total-step", type=int, default=8, help="Number of denoising steps")
    parser.add_argument("--speed", type=float, default=1.05, help="Speech speed")
    parser.add_argument("--n-test", type=int, default=1, help="Number of generations")
    parser.add_argument("--batch", action="store_true", help="Batch processing")
    parser.add_argument(
        "--voice-style",
        type=str,
        nargs="+",
        default=["../assets/voice_styles/M1.json"],
        help="Voice style file path(s)",
    )
    parser.add_argument(
        "--text",
        type=str,
        nargs="+",
        default=[
            "This morning, I took a walk in the park, and the sound of the birds and the breeze was so pleasant."
        ],
        help="Text(s) to synthesize",
    )
    parser.add_argument("--lang", type=str, nargs="+", default=["en"], help="Language code(s)")
    parser.add_argument("--save-dir", type=str, default="results_mlx", help="Output directory")
    return parser.parse_args()


def main():
    print("=== TTS Inference with MLX (Python) ===\n")
    args = parse_args()
    if len(args.voice_style) != len(args.text):
        raise ValueError(
            f"Number of voice styles ({len(args.voice_style)}) must match number of texts ({len(args.text)})"
        )
    if len(args.lang) == 1 and len(args.text) > 1:
        args.lang = args.lang * len(args.text)
    if len(args.lang) != len(args.text):
        raise ValueError(f"Number of languages ({len(args.lang)}) must match number of texts ({len(args.text)})")

    text_to_speech = load_text_to_speech(args.model_dir)
    style = load_voice_style(args.voice_style, verbose=True)
    os.makedirs(args.save_dir, exist_ok=True)

    for n in range(args.n_test):
        print(f"\n[{n + 1}/{args.n_test}] Starting synthesis...")
        with timer("Generating speech from text"):
            if args.batch:
                wav, duration = text_to_speech.batch(args.text, args.lang, style, args.total_step, args.speed)
            else:
                wav, duration = text_to_speech(args.text[0], args.lang[0], style, args.total_step, args.speed)
            mx.eval(wav, duration)

        wav_np = np.array(wav)
        duration_np = np.array(duration).reshape(-1)
        for b in range(wav_np.shape[0]):
            fname = f"{sanitize_filename(args.text[b], 20)}_{n + 1}.wav"
            end = int(text_to_speech.sample_rate * duration_np[b])
            sf.write(os.path.join(args.save_dir, fname), wav_np[b, :end], text_to_speech.sample_rate)
            print(f"Saved: {args.save_dir}/{fname}")
    print("\n=== Synthesis completed successfully! ===")


if __name__ == "__main__":
    main()
