import cv2
import mediapipe as mp
import math
import time
import os
import io
import wave
import struct
import textwrap
import threading
import urllib.request
import winsound
from dotenv import load_dotenv

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Load API keys from .env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "").strip()

gemini_client = None
eleven_client = None

if GEMINI_API_KEY:
    try:
        from google import genai
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        print(f"[Gemini Init Error]: {e}")

if ELEVENLABS_API_KEY:
    try:
        from elevenlabs.client import ElevenLabs
        eleven_client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
    except Exception as e:
        print(f"[ElevenLabs Init Error]: {e}")

# 2. Auto-download MediaPipe FaceLandmarker model (first run only)
MODEL_PATH = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading face_landmarker.task model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model download complete!")

# 3. MediaPipe FaceLandmarker setup
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = vision.FaceLandmarker.create_from_options(options)

# Landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_CORNERS = (78, 308)
MOUTH_INNER = (13, 14)

# Settings
EAR_THRESHOLD = 0.20          # Below this = eyes closed
DROWSY_SECONDS = 1.2          # Trigger fast after 1.2s closed
MAR_THRESHOLD = 0.55          # Above this = yawn
YAWN_SECONDS = 1.5
ALERT_COOLDOWN = 3.0          # 3s cooldown between alerts
SIREN_MIN_SECONDS = 12.0      # Minimum 12s siren duration
SUBTITLE_DURATION = 8.0
CUSTOM_SIREN_FILE = "siren.wav"  # Optional: drop your own siren.wav here

# Shared state
alert_active = False
siren_active = False
driver_eyes_closed = False
stop_siren_event = threading.Event()
last_alert_time = 0.0
last_timestamp_ms = -1

drowsy_count = 0
yawn_count = 0
last_ai_message = ""
subtitle_expire_time = 0.0


def _clamp_sample(val):
    return max(-32767, min(32767, int(val)))


def generate_realistic_siren_wav(sample_rate=24000, volume=0.95):
    """Creates a realistic, piercing multi-harmonic emergency siren WAV in memory."""
    frames = bytearray()
    # Two-phase classic emergency wail sweep (rising + falling)
    phases = [
        (650.0, 1550.0, 0.58),
        (1550.0, 650.0, 0.58),
    ]
    for f_start, f_end, duration in phases:
        num_samples = int(sample_rate * duration)
        phase = 0.0
        for i in range(num_samples):
            t = i / max(num_samples - 1, 1)
            # Smooth curve for authentic siren pitch sweep
            freq = f_start + (f_end - f_start) * (0.5 - 0.5 * math.cos(math.pi * t))
            phase += 2.0 * math.pi * freq / sample_rate

            # Layered harmonics give a real metallic emergency-horn edge
            raw = (
                0.65 * math.sin(phase)
                + 0.25 * math.sin(2.0 * phase)
                + 0.15 * math.sin(3.0 * phase)
            )
            # Slight soft clipping for loudness & urgency
            shaped = math.tanh(raw * 1.6)
            sample = _clamp_sample(32767 * volume * shaped)
            frames.extend(struct.pack("<h", sample))

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return wav_buffer.getvalue()


def generate_bold_horn_wav(sample_rate=24000, volume=0.92):
    """Deep, authoritative dual-tone vehicle warning chime for Level 3."""
    frames = bytearray()
    bursts = [
        (420.0, 528.0, 0.20),  # Low dual-tone pulse
        (0.0, 0.0, 0.08),      # Short gap
        (420.0, 528.0, 0.20),
        (0.0, 0.0, 0.08),
        (360.0, 480.0, 0.34),  # Firm closing pulse
    ]
    for f1, f2, duration in bursts:
        num_samples = int(sample_rate * duration)
        for i in range(num_samples):
            if f1 == 0.0:
                sample = 0
            else:
                t = i / sample_rate
                env = min(1.0, i / 180.0, (num_samples - i) / 180.0)
                raw = 0.55 * math.sin(2.0 * math.pi * f1 * t) + 0.45 * math.sin(2.0 * math.pi * f2 * t)
                raw += 0.18 * math.sin(2.0 * math.pi * (f1 * 2) * t)
                sample = _clamp_sample(32767 * volume * env * math.tanh(raw * 1.3))
            frames.extend(struct.pack("<h", sample))

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return wav_buffer.getvalue()


def generate_fallback_beep_wav(sample_rate=24000, volume=0.85):
    frames = bytearray()
    for freq, duration in ((980.0, 0.25), (0.0, 0.08), (780.0, 0.25)):
        num_samples = int(sample_rate * duration)
        for i in range(num_samples):
            sample = 0 if freq == 0 else _clamp_sample(
                32767 * volume * math.sin(2.0 * math.pi * freq * (i / sample_rate))
            )
            frames.extend(struct.pack("<h", sample))
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return wav_buffer.getvalue()


# Load custom siren.wav if present, otherwise use realistic synthesized siren
if os.path.exists(CUSTOM_SIREN_FILE):
    with open(CUSTOM_SIREN_FILE, "rb") as f:
        SIREN_CYCLE_WAV = f.read()
    print(f"[Audio] Loaded custom siren file: {CUSTOM_SIREN_FILE}")
else:
    SIREN_CYCLE_WAV = generate_realistic_siren_wav()

BOLD_HORN_WAV = generate_bold_horn_wav()
FALLBACK_BEEP_WAV = generate_fallback_beep_wav()


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    v1 = distance(pts[1], pts[5])
    v2 = distance(pts[2], pts[4])
    horiz = distance(pts[0], pts[3])
    return 0.0 if horiz == 0 else (v1 + v2) / (2.0 * horiz)


def get_mar(landmarks, w, h):
    top = (landmarks[MOUTH_INNER[0]].x * w, landmarks[MOUTH_INNER[0]].y * h)
    bottom = (landmarks[MOUTH_INNER[1]].x * w, landmarks[MOUTH_INNER[1]].y * h)
    left = (landmarks[MOUTH_CORNERS[0]].x * w, landmarks[MOUTH_CORNERS[0]].y * h)
    right = (landmarks[MOUTH_CORNERS[1]].x * w, landmarks[MOUTH_CORNERS[1]].y * h)
    horiz = distance(left, right)
    return 0.0 if horiz == 0 else distance(top, bottom) / horiz


def play_pcm_bytes(pcm_bytes, sample_rate=24000):
    if not pcm_bytes:
        raise ValueError("Empty audio received from ElevenLabs.")
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    winsound.PlaySound(wav_buffer.getvalue(), winsound.SND_MEMORY)


def play_bold_warning_horn():
    winsound.PlaySound(BOLD_HORN_WAV, winsound.SND_MEMORY)


def play_emergency_siren(min_duration=SIREN_MIN_SECONDS):
    """Plays realistic emergency siren for at least 12s; keeps going if eyes stay closed."""
    global siren_active, last_ai_message, subtitle_expire_time
    siren_active = True
    stop_siren_event.clear()
    start = time.time()

    last_ai_message = "EMERGENCY ALERT: Eyes closed detected. Wake up and pull over immediately."
    subtitle_expire_time = time.time() + min_duration
    print("\n[ROADMATE AI | EMERGENCY SIREN]: Continuous siren active until driver wakes up.")

    try:
        while not stop_siren_event.is_set():
            elapsed = time.time() - start
            if elapsed >= min_duration and not driver_eyes_closed:
                break
            winsound.PlaySound(SIREN_CYCLE_WAV, winsound.SND_MEMORY)
            subtitle_expire_time = time.time() + 2.0
    finally:
        siren_active = False


def build_prompt(event_type, duration, count):
    if event_type == "YAWN":
        return (
            f"You are Roadmate, a calm, sharp, slightly witty in-car AI copilot. "
            f"The driver just let out a {duration:.1f}-second yawn. "
            f"Say one short, natural English line (under 14 words) nudging them to stay sharp or grab coffee. "
            f"Keep it cool and grounded—no cringe jokes, no emojis, no markdown."
        )
    if count in (1, 2):
        return (
            f"You are Roadmate, a sharp, lightly witty in-car AI copilot. "
            f"The driver's eyes have been closed for {duration:.1f} seconds (warning #{count}). "
            f"Say one short, clever, natural English line (under 15 words) to wake them up immediately. "
            f"Keep it realistic and smooth—no cringe clichés, no emojis, no markdown."
        )
    return (
        f"You are Roadmate, an authoritative, serious in-car safety AI. "
        f"The driver ignored two warnings and nodded off a third time. "
        f"Deliver one firm, calm, commanding English sentence (under 16 words) telling them to pull over safely now. "
        f"No jokes, no emojis, no markdown."
    )


def fallback_line(event_type, count):
    if event_type == "YAWN":
        return "Big yawn detected. Crack a window or grab a coffee at the next stop."
    if count == 1:
        return "Eyes on the road—you drifted off for a second. Stay with me."
    if count == 2:
        return "Second time catching you blinking long. Sit up and focus on the lane."
    return "Critical alert. Pull over at the nearest safe spot and take a break now."


def trigger_wake_up(event_type, duration, count):
    """Escalation: 1-2 Witty -> 3 Firm/Bold -> 4+ Realistic Emergency Siren (12s + continuous)."""
    global alert_active, last_ai_message, subtitle_expire_time
    try:
        # 4th+ Drowsy Alert: Realistic Emergency Siren
        if event_type == "DROWSY" and count >= 4:
            play_emergency_siren(SIREN_MIN_SECONDS)
            return

        # 3rd Drowsy Alert: Deep dual-tone warning horn before firm voice
        if event_type == "DROWSY" and count == 3:
            play_bold_warning_horn()

        line = fallback_line(event_type, count)
        if gemini_client:
            try:
                prompt = build_prompt(event_type, duration, count)
                response = gemini_client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                )
                if response and getattr(response, "text", None):
                    line = response.text.strip().strip('"')
            except Exception as ge:
                print(f"[Gemini Error]: {ge}")

        last_ai_message = line
        subtitle_expire_time = time.time() + SUBTITLE_DURATION
        label = "WITTY" if (event_type == "YAWN" or count <= 2) else "SERIOUS-BOLD"
        print(f"\n[ROADMATE AI | {event_type} #{count} ({label})]: {line}")

        if eleven_client:
            try:
                audio_chunks = eleven_client.text_to_speech.convert(
                    text=line,
                    voice_id="JBFqnCBsd6RMkjVDRZzb",  # George
                    model_id="eleven_v4_turbo",
                    output_format="pcm_24000",
                )
                pcm_data = b"".join(
                    chunk for chunk in audio_chunks if isinstance(chunk, bytes)
                )
                play_pcm_bytes(pcm_data, sample_rate=24000)
            except Exception as ee:
                print(f"[ElevenLabs Error]: {ee}")
                winsound.PlaySound(FALLBACK_BEEP_WAV, winsound.SND_MEMORY)
        else:
            winsound.PlaySound(FALLBACK_BEEP_WAV, winsound.SND_MEMORY)

    finally:
        alert_active = False


def draw_subtitle_bar(frame, text, is_speaking, is_siren):
    h, w, _ = frame.shape
    lines = textwrap.wrap(text, width=max(32, w // 12))[:3]
    line_height = 28
    box_height = 24 + len(lines) * line_height
    y1 = h - box_height

    overlay = frame.copy()
    bg_color = (0, 0, 120) if is_siren else (15, 15, 15)
    cv2.rectangle(overlay, (0, y1), (w, h), bg_color, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    if is_siren:
        label, label_color = "EMERGENCY SIREN ACTIVE:", (0, 255, 255)
    elif is_speaking:
        label, label_color = "ROADMATE SPEAKING:", (0, 255, 255)
    else:
        label, label_color = "ROADMATE AI:", (180, 220, 255)

    cv2.putText(frame, label, (16, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, label_color, 2)
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line, (16, y1 + 46 + i * line_height),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2
        )


def start_alert(event_type, duration):
    global alert_active, last_alert_time, drowsy_count, yawn_count
    now = time.time()
    if alert_active or (now - last_alert_time < ALERT_COOLDOWN):
        return False

    alert_active = True
    last_alert_time = now
    if event_type == "DROWSY":
        drowsy_count += 1
        count_to_use = drowsy_count
    else:
        yawn_count += 1
        count_to_use = yawn_count

    threading.Thread(
        target=trigger_wake_up, args=(event_type, duration, count_to_use), daemon=True
    ).start()
    return True


def get_mode_text(count):
    if count == 0:
        return "Standby"
    if count <= 2:
        return f"Witty ({count}/2)"
    if count == 3:
        return "SERIOUS-BOLD"
    return "EMERGENCY SIREN"


# 4. Start Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
closed_start_time = None
yawn_start_time = None
start_ms = time.monotonic() * 1000

if not cap.isOpened():
    print("ERROR: Could not open webcam!")
    detector.close()
    exit(1)

print("=== Roadmate AI Active ===")
print(f"Gemini Connected: {gemini_client is not None}")
print(f"ElevenLabs Connected: {eleven_client is not None}")
print("Controls: 'q' = quit | 'r' = reset & stop siren")

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int(time.monotonic() * 1000 - start_ms)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        results = detector.detect_for_video(mp_image, timestamp_ms)

        status = "NO FACE"
        color = (200, 200, 200)
        ear_value = 0.0
        mar_value = 0.0

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]
            left_ear = get_ear(landmarks, LEFT_EYE, w, h)
            right_ear = get_ear(landmarks, RIGHT_EYE, w, h)
            ear_value = (left_ear + right_ear) / 2.0
            mar_value = get_mar(landmarks, w, h)

            for idx in LEFT_EYE + RIGHT_EYE:
                cx, cy = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
                cv2.circle(frame, (cx, cy), 2, (0, 255, 255), -1)

            for idx in MOUTH_INNER + MOUTH_CORNERS:
                cx, cy = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
                cv2.circle(frame, (cx, cy), 3, (255, 0, 255), -1)

            if ear_value < EAR_THRESHOLD:
                driver_eyes_closed = True
                if closed_start_time is None:
                    closed_start_time = time.time()
                elapsed_eye = time.time() - closed_start_time

                if elapsed_eye >= DROWSY_SECONDS:
                    status = f"DROWSY! {get_mode_text(max(drowsy_count, 1))} ({elapsed_eye:.1f}s)"
                    color = (0, 0, 255)
                    start_alert("DROWSY", elapsed_eye)
                else:
                    status = f"Eyes Closed... ({elapsed_eye:.1f}s)"
                    color = (0, 165, 255)
            else:
                driver_eyes_closed = False
                closed_start_time = None
                status = "AWAKE"
                color = (0, 255, 0)

            if mar_value > MAR_THRESHOLD:
                if yawn_start_time is None:
                    yawn_start_time = time.time()
                elapsed_yawn = time.time() - yawn_start_time
                if elapsed_yawn >= YAWN_SECONDS:
                    if status == "AWAKE":
                        status = f"YAWN DETECTED! ({elapsed_yawn:.1f}s)"
                        color = (255, 100, 255)
                    start_alert("YAWN", elapsed_yawn)
            else:
                yawn_start_time = None
        else:
            driver_eyes_closed = False

        # Flashing red border during emergency siren
        if siren_active and int(time.time() * 4) % 2 == 0:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 14)

        # Top HUD bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 102), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        cv2.putText(frame, f"Status: {status}", (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, color, 2)
        cv2.putText(frame, f"EAR: {ear_value:.2f}   MAR: {mar_value:.2f}", (16, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"Alerts: {drowsy_count}  |  Yawns: {yawn_count}  |  Mode: {get_mode_text(drowsy_count)}",
            (16, 92),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 2
        )

        if last_ai_message and (alert_active or time.time() < subtitle_expire_time):
            draw_subtitle_bar(frame, last_ai_message, alert_active, siren_active)

        cv2.imshow("Roadmate AI - Voice Copilot", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            stop_siren_event.set()
            winsound.PlaySound(None, 0)
            break
        elif key == ord("r"):
            stop_siren_event.set()
            winsound.PlaySound(None, 0)
            drowsy_count = 0
            yawn_count = 0
            last_ai_message = ""
            subtitle_expire_time = 0.0
            last_alert_time = 0.0
            print("[RESET] Siren stopped and counters reset.")
finally:
    stop_siren_event.set()
    winsound.PlaySound(None, 0)
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
