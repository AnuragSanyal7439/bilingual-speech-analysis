# Bilingual Speech Analysis

FT-1 speech-processing assignment based on a real bilingual voice recording by Anurag Sanyal.

The recording contains:

- English: approximately 0–30 seconds
- Bengali: approximately 30–44.544 seconds
- Sample rate: 48,000 Hz
- Analysed samples: 2,138,112

## Analysis

The Python program:

- loads `voice.wav` using Librosa;
- generates a complete waveform with the 30-second language boundary;
- computes an STFT and displays a log-frequency spectrogram;
- sends the English and Bengali sections separately to Google Speech Recognition using `en-IN` and `bn-IN`;
- saves all generated outputs under `outputs/`.

## Run

```powershell
python -m pip install -r requirements.txt
python speech_analysis.py
```

The normal run keeps the Matplotlib windows open so screenshots can be captured for the report. For non-interactive verification, use:

```powershell
python speech_analysis.py --no-show
```

## Files

- `speech_analysis.py` – complete analysis program
- `voice.wav` – converted WAV recording
- `WhatsApp Audio 2026-08-13 at 11.24.03.mpeg` – original recording
- `outputs/waveform.png` – 300-DPI waveform
- `outputs/spectrogram.png` – 300-DPI STFT log-frequency spectrogram
- `outputs/recognized_text.txt` – uncorrected Google recognition output
- `FT1_Speech_Analysis_Report.docx` – completed assignment report

The confirmed source file was shorter than one minute. Its readable audio duration is 44.544 seconds, and no speech was stretched, synthesized, or replaced.
