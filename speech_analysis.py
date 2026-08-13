"""FT-1 bilingual speech analysis using the student's real recording."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
WAV_FILE = BASE_DIR / "voice.wav"
OUTPUT_DIR = BASE_DIR / "outputs"
TRANSITION_SECONDS = 30.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse English and Bengali speech in voice.wav."
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots without opening Matplotlib windows (used for automated verification).",
    )
    return parser.parse_args()


def recognize_section(recognizer, sr_module, offset: float, duration: float, language: str, label: str) -> str:
    """Send one real section of voice.wav to Google Speech Recognition."""
    if duration <= 0:
        return f"ERROR: No audio is available for the {label} section."

    try:
        with sr_module.AudioFile(str(WAV_FILE)) as source:
            audio = recognizer.record(source, offset=offset, duration=duration)
        return recognizer.recognize_google(audio, language=language)
    except sr_module.UnknownValueError:
        return f"ERROR: Google Speech Recognition could not understand the {label} audio."
    except sr_module.RequestError as exc:
        return f"ERROR: Google Speech Recognition request failed for {label}: {exc}"
    except Exception as exc:
        return f"ERROR: {type(exc).__name__} while recognizing {label}: {exc}"


def save_figure_rgb(figure, path: Path) -> None:
    """Save a 300-DPI RGB PNG that remains responsive when embedded in Word."""
    from PIL import Image

    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", transparent=False)
    with Image.open(path) as image:
        rgb_image = image.convert("RGB")
    rgb_image.save(path, format="PNG", dpi=(300, 300), optimize=True)


def main() -> int:
    args = parse_args()

    # Use a non-interactive backend only during automated verification.
    import matplotlib

    if args.no_show:
        matplotlib.use("Agg")

    import librosa
    import librosa.display
    import matplotlib.pyplot as plt
    import numpy as np
    import speech_recognition as sr

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    os.chdir(BASE_DIR)
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not WAV_FILE.exists():
        print(f"ERROR: Required WAV file not found: {WAV_FILE}")
        return 1

    # 1. Load the complete WAV recording through Librosa without resampling.
    y, sample_rate = librosa.load(WAV_FILE.name, sr=None, mono=True)
    number_of_samples = len(y)
    duration = librosa.get_duration(y=y, sr=sample_rate)
    transition = min(TRANSITION_SECONDS, duration)

    print("=" * 32)
    print("AUDIO INFORMATION")
    print("=" * 32)
    print(f"Audio duration: {duration:.3f} seconds")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Number of samples: {number_of_samples}")
    print(f"English section: 0.000-{transition:.3f} seconds")
    if duration > TRANSITION_SECONDS:
        print(f"Bengali section: {TRANSITION_SECONDS:.3f}-{duration:.3f} seconds")
    else:
        print("Bengali section: unavailable because the recording ends before 30 seconds")

    # 2. Generate and save the full-recording waveform.
    waveform_fig, waveform_ax = plt.subplots(figsize=(8.2, 4.5))
    librosa.display.waveshow(y, sr=sample_rate, ax=waveform_ax, color="#1f5a94", alpha=0.88)
    waveform_ax.axvspan(0, transition, color="#dceaf7", alpha=0.22)
    if duration > TRANSITION_SECONDS:
        waveform_ax.axvspan(TRANSITION_SECONDS, duration, color="#e3f2e7", alpha=0.28)
        waveform_ax.axvline(
            TRANSITION_SECONDS,
            color="#b33a3a",
            linestyle="--",
            linewidth=1.6,
            label="English/Bengali transition (30 s)",
        )
    waveform_ax.text(
        transition / 2,
        0.94,
        "English",
        transform=waveform_ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color="#183b5b",
    )
    if duration > TRANSITION_SECONDS:
        waveform_ax.text(
            (TRANSITION_SECONDS + duration) / 2,
            0.94,
            "Bengali",
            transform=waveform_ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#245936",
        )
    waveform_ax.set(
        title="Waveform of English and Bengali Speech",
        xlabel="Time (seconds)",
        ylabel="Amplitude",
        xlim=(0, duration),
    )
    waveform_ax.grid(True, alpha=0.22, linewidth=0.7)
    if duration > TRANSITION_SECONDS:
        waveform_ax.legend(loc="lower right", framealpha=0.95, fontsize=8)
    waveform_fig.tight_layout()
    save_figure_rgb(waveform_fig, OUTPUT_DIR / "waveform.png")

    # 3. Apply STFT, convert magnitude to dB, and plot on a log-frequency axis.
    n_fft = 2048
    hop_length = 512
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    stft_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)

    spectrogram_fig, spectrogram_ax = plt.subplots(figsize=(8.2, 4.8))
    spectrogram_image = librosa.display.specshow(
        stft_db,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="log",
        cmap="magma",
        ax=spectrogram_ax,
    )
    if duration > TRANSITION_SECONDS:
        spectrogram_ax.axvline(
            TRANSITION_SECONDS,
            color="cyan",
            linestyle="--",
            linewidth=1.5,
            label="English/Bengali transition (30 s)",
        )
    spectrogram_ax.text(
        transition / 2,
        0.96,
        "English",
        transform=spectrogram_ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "black", "alpha": 0.45, "edgecolor": "none"},
    )
    if duration > TRANSITION_SECONDS:
        spectrogram_ax.text(
            (TRANSITION_SECONDS + duration) / 2,
            0.96,
            "Bengali",
            transform=spectrogram_ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "black", "alpha": 0.45, "edgecolor": "none"},
        )
    spectrogram_ax.set(
        title="STFT Log-Frequency Spectrogram of English and Bengali Speech",
        xlabel="Time (seconds)",
        ylabel="Frequency (Hz, log scale)",
        xlim=(0, duration),
    )
    spectrogram_fig.colorbar(spectrogram_image, ax=spectrogram_ax, format="%+2.0f dB", label="Magnitude (dB)")
    if duration > TRANSITION_SECONDS:
        spectrogram_ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
    spectrogram_fig.tight_layout()
    save_figure_rgb(spectrogram_fig, OUTPUT_DIR / "spectrogram.png")

    # 4. Run Google Speech Recognition on the two actual sections separately.
    recognizer = sr.Recognizer()
    english_duration = min(TRANSITION_SECONDS, duration)
    bengali_duration = max(0.0, duration - TRANSITION_SECONDS)
    english_text = recognize_section(recognizer, sr, 0.0, english_duration, "en-IN", "English")
    bengali_text = recognize_section(
        recognizer,
        sr,
        TRANSITION_SECONDS,
        bengali_duration,
        "bn-IN",
        "Bengali",
    )

    recognition_output = (
        "================================\n"
        "GOOGLE SPEECH RECOGNITION OUTPUT\n"
        "================================\n\n"
        f"ENGLISH SPEECH: {english_text}\n\n"
        f"BENGALI SPEECH: {bengali_text}\n"
    )
    print("\n" + recognition_output)
    (OUTPUT_DIR / "recognized_text.txt").write_text(recognition_output, encoding="utf-8")

    print("Saved outputs:")
    print(f"- {OUTPUT_DIR / 'waveform.png'}")
    print(f"- {OUTPUT_DIR / 'spectrogram.png'}")
    print(f"- {OUTPUT_DIR / 'recognized_text.txt'}")

    # Plain `python speech_analysis.py` keeps both figures open for screenshots.
    if args.no_show:
        plt.close(waveform_fig)
        plt.close(spectrogram_fig)
    else:
        print("\nMatplotlib windows are open for screenshots. Close them to end the program.")
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
