import argparse

from mlx_audio.stt import load


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio using MedASR on MLX")
    parser.add_argument("audio_file", help="Path to the audio file to transcribe.")
    parser.add_argument(
        "--model_path",
        default="google/medasr",
        help="Hugging Face repository or local checkpoint directory.",
    )
    args = parser.parse_args()

    print(f"Loading model from {args.model_path}...")
    try:
        model = load(args.model_path)
    except Exception as e:
        parser.exit(1, f"Error loading MedASR: {e}\n")

    print(f"Transcribing {args.audio_file}...")
    try:
        result = model.generate(args.audio_file)
    except Exception as e:
        parser.exit(1, f"Error transcribing audio: {e}\n")

    print("Transcription:")
    print(result.text)
    print(f"\nTranscription time: {result.total_time:.2f} seconds")


if __name__ == "__main__":
    main()
