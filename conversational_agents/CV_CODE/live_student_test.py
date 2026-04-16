#!/usr/bin/env python3
"""
live_student_test.py
--------------------
Live classroom simulation — real mic + speaker, no ROS needed.

HOW IT WORKS:
  - Teacher story plays line by line via macOS `say` command.
  - A continuous sd.InputStream callback ALWAYS captures mic audio
    in the background — even while teacher is speaking.
  - When student RMS crosses threshold → audio chunks are collected.
  - After silence → Whisper transcribes → validated → put in queue.
  - Main thread checks queue after each story line and responds.
  - Quiz round: teacher asks question, waits, student answers.

Press Ctrl+C to stop.
"""

import time, os, wave, tempfile, subprocess, threading, queue
import numpy as np
import sounddevice as sd
import whisper

# ── Settings ─────────────────────────────────────────────────────────────────
SAMPLE_RATE        = 16000
BLOCK_SIZE         = int(SAMPLE_RATE * 0.1)   # 100ms chunks from InputStream
START_RMS          = 0.030    # RMS to start capturing student speech (higher = ignore speaker bleed)
SILENCE_RMS        = 0.012    # RMS below this = silence
SILENCE_STOP_SEC   = 1.0      # seconds of silence to end recording
MAX_RECORD_SEC     = 8.0      # max student recording length
MIN_SPEECH_SEC     = 0.4      # minimum to be considered real speech
MIN_WORDS          = 3        # minimum words after transcription
TTS_VOICE          = "Samantha"
TTS_RATE           = 170

# ── Load Whisper ──────────────────────────────────────────────────────────────
print("\n⏳ Loading Whisper (base)...\n")
stt_model = whisper.load_model("base")
print("✅ Whisper ready.\n")

# ── Shared state ──────────────────────────────────────────────────────────────
interrupt_q           = queue.Queue()      # valid student questions land here
teacher_talking       = threading.Event() # SET while teacher TTS is playing
session_active        = threading.Event() # SET while session is running
student_speaking      = threading.Event() # SET the moment student starts talking
teacher_stopped_at    = [0.0]             # timestamp when teacher last finished speaking
MIC_COOLDOWN_SEC      = 0.6              # seconds after teacher stops before mic opens
current_story_index   = [0]              # which story line teacher is currently on

# ── Story content ─────────────────────────────────────────────────────────────
STORY_LINES = [
    "In a magical land, a young boy named Arthur dreamed of being brave and kind.",
    "Arthur lived quietly, but he always helped people when they were scared or sad.",
    "One day, a bright crowd gathered near a stone in the town square.",
    "Inside the stone, there was a sword that shined like silver lightning.",
    "People whispered, only the true king can pull this sword out of the stone.",
    "Strong knights tried again and again, but the sword did not move even a little.",
    "Arthur walked closer, not to show off, but only to see what was happening.",
    "Merlin the wizard watched Arthur carefully, as if he knew a secret.",
    "Arthur held the sword gently, and the sword came out smoothly, like it was waiting for him.",
    "The crowd gasped, because they understood something important had happened.",
    "Merlin said, Arthur, you were chosen to lead with courage and a good heart.",
    "Arthur did not become proud; he promised to protect people who cannot protect themselves.",
    "Later, Arthur created the Round Table so no knight would feel less important.",
    "At the Round Table, everyone spoke politely and listened to each other.",
    "When danger came, Arthur lifted Excalibur and gave people hope.",
    "And that is why King Arthur is remembered as fair, brave, and kind.",
]

QUIZ = [
    ("Where was the sword placed?",          "Inside a stone in the town square."),
    ("Who was watching Arthur carefully?",   "Merlin the wizard."),
    ("Why did Arthur make the Round Table?", "So everyone would be equal and respected."),
    ("What did Arthur promise to do?",       "To protect people who cannot protect themselves."),
    ("What do people remember Arthur for?",  "Being fair, brave, and kind."),
]

# ── Validation sets ───────────────────────────────────────────────────────────
QUESTION_TRIGGERS = {
    "doubt", "question", "confused", "understand", "clarify",
    "don't understand", "dont understand", "not clear", "lost",
    "i don't know", "i dont know", "no idea", "not sure",
    "i have a doubt", "i have a question", "i'm curious",
    "i want to ask", "can i ask", "excuse me", "sorry",
    "please explain", "can you explain", "can you repeat", "say again",
    "repeat that", "what do you mean", "i am confused", "meaning of",
    "what is", "what are", "what was", "what were", "what does", "what did",
    "who is", "who was", "who are", "who were",
    "why did", "why does", "why is", "why are", "how come",
    "how did", "how does", "how is", "how are",
    "when did", "when does", "when is", "when was",
    "where is", "where was", "where did", "where are",
    "which is", "which was", "is it", "was it", "does it",
    "can you", "could you", "would you", "will you",
    "tell me", "tell us", "explain", "teacher", "sir", "miss",
}

LESSON_KEYWORDS = {
    "arthur", "king", "merlin", "wizard", "knight", "knights",
    "sword", "stone", "excalibur", "round table", "roundtable",
    "crown", "castle", "silver", "lightning", "square",
    "magical", "legend", "brave", "bravery", "courage", "fair",
    "chosen", "pulled", "pulling", "equal", "equality", "respect",
    "protect", "danger", "hope", "leadership", "leader", "noble",
    "story", "lesson", "class", "topic", "happened", "history",
}

# ── TTS ───────────────────────────────────────────────────────────────────────
def speak(text, label="TEACHER"):
    print(f"\n🗣️  [{label}]: {text}")
    teacher_talking.set()
    subprocess.run(["say", "-v", TTS_VOICE, "-r", str(TTS_RATE), text], check=False)
    teacher_talking.clear()
    teacher_stopped_at[0] = time.time()   # record exactly when teacher finished

# ── Validation ────────────────────────────────────────────────────────────────
def is_valid_question(text):
    t = (text or "").lower().strip()
    if len(t.split()) < MIN_WORDS:
        return False
    return any(tr in t for tr in QUESTION_TRIGGERS) or \
           any(kw in t for kw in LESSON_KEYWORDS)

# ── Save WAV helper ───────────────────────────────────────────────────────────
def save_wav(audio):
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        i16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        wf.writeframes(i16.tobytes())
    return path

# ══════════════════════════════════════════════════════════════════════════════
# CONTINUOUS MIC WORKER
# Uses sd.InputStream — audio callback runs in its OWN C-level thread,
# completely independent of the main thread and the speak() call.
# This is the ONLY correct way to listen while teacher is talking.
# ══════════════════════════════════════════════════════════════════════════════
def mic_worker():
    audio_buffer = []
    speech_on    = False
    silence_time = 0.0
    total_time   = 0.0
    overlap_teacher = False   # was teacher talking during this capture?

    chunk_q = queue.Queue()

    def callback(indata, frames, time_info, status):
        # Runs in sounddevice audio thread — just enqueue raw audio
        chunk_q.put(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="float32", blocksize=BLOCK_SIZE,
                        callback=callback):
        print("  🎙️  Mic stream OPEN — always listening in background.\n")

        while session_active.is_set():
            try:
                chunk = chunk_q.get(timeout=0.5)
            except queue.Empty:
                continue

            audio = np.squeeze(chunk)
            rms   = float(np.sqrt(np.mean(np.square(audio))))

            if not speech_on:
                # ── Cooldown gate: wait MIC_COOLDOWN_SEC after teacher stops ──
                # Prevents mic from picking up speaker echo/bleed
                # More reliable than checking teacher_talking event directly
                since_teacher = time.time() - teacher_stopped_at[0]
                mic_ready = (not teacher_talking.is_set()) and (since_teacher >= MIC_COOLDOWN_SEC)

                if rms >= START_RMS and mic_ready:
                    speech_on       = True
                    total_time      = 0.0
                    silence_time    = 0.0
                    audio_buffer    = [audio]
                    overlap_teacher = False
                    student_speaking.set()
                    print("  🔴 Student speech detected...")
            else:
                audio_buffer.append(audio)
                total_time += BLOCK_SIZE / SAMPLE_RATE

                if teacher_talking.is_set():
                    overlap_teacher = True  # teacher started mid-capture

                if rms < SILENCE_RMS:
                    silence_time += BLOCK_SIZE / SAMPLE_RATE
                else:
                    silence_time = 0.0

                # End of student speech
                if silence_time >= SILENCE_STOP_SEC or total_time >= MAX_RECORD_SEC:
                    speech_on    = False
                    full_audio   = np.concatenate(audio_buffer, axis=0)
                    audio_buffer = []
                    duration     = len(full_audio) / SAMPLE_RATE

                    if duration < MIN_SPEECH_SEC:
                        print("  ⚠️  Too short — skipped.")
                        continue

                    print("  📝 Transcribing student speech...")
                    wav_path = save_wav(full_audio)
                    result   = stt_model.transcribe(wav_path, language="en", fp16=False)
                    os.remove(wav_path)
                    text = (result.get("text") or "").strip()

                    if not text:
                        continue

                    print(f"  📜 Student said: '{text}'")

                    if is_valid_question(text):
                        print("  ✅ Valid — queued for teacher.")
                        interrupt_q.put(text)
                    else:
                        print("  ❌ Not lesson-related — ignored.")

                    student_speaking.clear()   # ← done processing, release main thread

# ── Queue helpers ─────────────────────────────────────────────────────────────
def check_interrupt():
    try:
        return interrupt_q.get_nowait()
    except queue.Empty:
        return ""

def drain_queue():
    while not interrupt_q.empty():
        try:
            interrupt_q.get_nowait()
        except queue.Empty:
            break

# ── Story-based answer lookup ─────────────────────────────────────────────────
# IMPORTANT: Use SPECIFIC topic words only — never generic words like
# "who", "what", "why" — those match every question and give wrong answers.
# Each tuple: (set of specific keywords, answer string)
# The entry whose keywords score the MOST matches wins.
STORY_ANSWERS = [
    # ── King's name / Arthur identity ──────────────────────────────────────
    ({"name", "king", "arthur", "called", "boy", "young", "character"},
     "The king's name is Arthur! He was a young boy who dreamed of being brave and kind. "
     "He always helped people who were scared or sad."),

    # ── Sword in the stone / location ──────────────────────────────────────
    ({"sword", "stone", "placed", "kept", "square", "town", "silver", "lightning"},
     "The sword was placed inside a stone in the town square. "
     "It shined like silver lightning and only the true king could pull it out."),

    # ── Merlin the wizard ──────────────────────────────────────────────────
    ({"merlin", "wizard", "watching", "secret", "special"},
     "Merlin the wizard was watching Arthur very carefully, "
     "because he already knew Arthur was special and was meant to be king."),

    # ── Round Table ────────────────────────────────────────────────────────
    ({"round table", "roundtable", "equal", "equality", "knight", "knights", "important"},
     "Arthur created the Round Table so that every knight felt equally important and respected. "
     "No one sat at the head — everyone was equal."),

    # ── Arthur's promise ───────────────────────────────────────────────────
    ({"promise", "promised", "protect", "protection", "people"},
     "Arthur promised to protect people who cannot protect themselves. "
     "He never became proud even after becoming king."),

    # ── Excalibur / pulling sword / true king ──────────────────────────────
    ({"excalibur", "pulled", "pull", "true king", "proved", "chosen", "lifted"},
     "Arthur proved he was the true king by pulling Excalibur out of the stone "
     "when no knight could. Merlin then declared him the chosen leader."),

    # ── What Arthur is remembered for ──────────────────────────────────────
    ({"brave", "bravery", "courage", "fair", "kind", "kindness", "remembered", "memory"},
     "King Arthur is remembered for being fair, brave, and kind to everyone around him. "
     "He is a legend because of his good heart."),
]

def find_answer(text):
    """
    Match the student's question to the best story answer.
    Uses SPECIFIC noun/topic keywords only — never generic words.
    The entry with the highest keyword match score wins.
    Returns (answer_text, matched) — matched=False means out-of-lesson.
    """
    t = text.lower()
    best_match = None
    best_score = 0

    for keywords, answer in STORY_ANSWERS:
        score = sum(1 for kw in keywords if kw in t)
        if score > best_score:
            best_score = score
            best_match = answer

    if best_match and best_score >= 1:
        return best_match, True   # ✅ matched lesson content

    return None, False            # ❌ out of lesson scope


def get_story_context():
    """
    Return the story lines taught SO FAR based on current_story_index.
    Lets the teacher refer to what has already been covered.
    """
    idx = current_story_index[0]
    if idx == 0:
        return "We have just started the story."
    covered = STORY_LINES[:idx]
    return "So far in the story: " + " ".join(covered[-2:])  # last 2 lines for context


def handle_interrupt(text):
    """
    Teacher responds to a student question.

    FLOW:
      1. Try to match the question to lesson content (find_answer)
      2. If matched → give the direct story-based answer
      3. If NOT matched (out of lesson) →
            - Acknowledge the student
            - Say it is outside this lesson
            - Offer a short discussion / hint
            - Relate it back to the current story portion
    """
    answer, matched = find_answer(text)

    if matched:
        # ── Lesson-relevant question → direct answer ──────────────────────
        speak(
            f"Good question! You asked: {text}. "
            f"{answer}",
            label="TEACHER ANSWERS"
        )
    else:
        # ── Out-of-lesson question → redirect + brief discussion ──────────
        context = get_story_context()
        speak(
            f"That is an interesting thought! You asked: {text}. "
            f"However, that is not part of our lesson today. "
            f"In our lesson we are talking about King Arthur and his story of courage and leadership. "
            f"{context}. "
            f"If you have questions about Arthur, the sword, Merlin, or the Round Table, "
            f"I am happy to discuss those with you!",
            label="TEACHER DISCUSSION"
        )

def open_floor(wait_seconds=8.0):
    """Deliberate pause — teacher explicitly waiting for student."""
    print(f"\n👂 [FLOOR OPEN — {wait_seconds}s]")
    start = time.time()
    while time.time() - start < wait_seconds:
        text = check_interrupt()
        if text:
            handle_interrupt(text)
            return text
        time.sleep(0.1)
    print("  (No response)")
    return ""

# ══════════════════════════════════════════════════════════════════════════════
# MAIN SESSION
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    SEP = "─" * 60
    print(SEP)
    print("  🏫 LIVE CLASSROOM — King Arthur")
    print("  Story flows continuously.")
    print("  Speak AFTER a sentence ends to ask a doubt anytime.")
    print(SEP)

    # Start continuous mic worker in background thread
    session_active.set()
    threading.Thread(target=mic_worker, daemon=True).start()
    time.sleep(1.5)   # let mic stream open before starting

    # ── Greeting ──────────────────────────────────────────────────────────
    speak("Hello everyone! Today I will tell you a magical story about King Arthur!")
    time.sleep(0.5)

    # ── Story — flows fully, gap between lines for student ────────────────
    print(f"\n{SEP}\n  📖 STORY\n{SEP}")
    for i, line in enumerate(STORY_LINES):
        speak(line)

        # After EVERY line — teacher explicitly pauses and invites student
        speak("Please ask me if you have any doubt.", label="TEACHER")

        # Wait up to 8s for student to start speaking
        wait_start      = time.time()
        student_started = False

        print("  👂 Listening for student question (8s)...")

        while time.time() - wait_start < 8.0:
            if student_speaking.is_set() and not student_started:
                student_started = True
                print("  ⏸️  Story paused — student is speaking, waiting for transcription...")

            if student_started:
                # Wait for mic_worker to finish transcription
                t_wait = time.time()
                while student_speaking.is_set() and time.time() - t_wait < 12.0:
                    time.sleep(0.05)

                interrupted = check_interrupt()
                if interrupted:
                    handle_interrupt(interrupted)
                    drain_queue()
                    time.sleep(0.3)
                    speak("Alright, let me continue the story.", label="TEACHER")
                else:
                    speak("Okay, let us move on.", label="TEACHER")
                break

            time.sleep(0.05)

        if not student_started:
            speak("Good, let us continue.", label="TEACHER")

    # ── Comprehension question ─────────────────────────────────────────────
    print(f"\n{SEP}\n  ❓ COMPREHENSION QUESTION\n{SEP}")
    drain_queue()
    speak("Now tell me: What proved that Arthur was chosen to be the true king?")
    open_floor(wait_seconds=8.0)
    speak("The correct answer is: He pulled the sword out of the stone when no one else could.")
    drain_queue()

    # ── Quiz ──────────────────────────────────────────────────────────────
    print(f"\n{SEP}\n  🏆 QUIZ\n{SEP}")
    speak("Now I will ask you five questions. Answer after I stop speaking.")

    for i, (question, correct) in enumerate(QUIZ, start=1):
        drain_queue()
        speak(f"Question {i}. {question}")
        answer = open_floor(wait_seconds=8.0)
        if not answer:
            speak(f"The correct answer is: {correct}", label="TEACHER FEEDBACK")
        drain_queue()
        time.sleep(0.3)

    # ── Done ──────────────────────────────────────────────────────────────
    session_active.clear()
    speak("Great job everyone! The lecture is complete. Thank you and bye bye!")
    print(f"\n{SEP}\n  ✅ SESSION COMPLETE\n{SEP}\n")
