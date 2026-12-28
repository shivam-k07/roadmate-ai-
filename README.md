# Roadmate AI — Driver Drowsiness & Yawn Detection Copilot

Real-time driver safety system built with **OpenCV**, **MediaPipe Face Landmarker**, **Google Gemini**, and **ElevenLabs**.

## Features
- Detects eye closure (**EAR**) and yawning (**MAR**) in real time.
- **Alerts 1–2 (Witty):** Short English wake-up lines (Gemini + ElevenLabs).
- **Alert 3 (Serious-Bold):** Deep dual-tone warning horn + firm pull-over command.
- **Alert 4+ (Emergency Siren):** Continuous layered emergency siren (12s+ until awake) with red flashing screen border.
- Live on-screen subtitles and status HUD.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file in this folder:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   ELEVENLABS_API_KEY=your_elevenlabs_api_key
   ```
3. Run:
   ```bash
   python main.py
   ```

## Controls
- **`r`** — Stop siren & reset counters
- **`q`** — Quit
