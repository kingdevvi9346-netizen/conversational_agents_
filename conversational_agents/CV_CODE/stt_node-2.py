#!/usr/bin/env python3
import os
import time
import wave
import tempfile

import numpy as np
import rospy
import sounddevice as sd
import whisper
from std_msgs.msg import String, Bool


class STTNode:
    def __init__(self):
        rospy.init_node("stt_node")

        self.pub = rospy.Publisher("/human/text", String, queue_size=10)

        self.model_size = rospy.get_param("~model_size", "base")
        self.sample_rate = int(rospy.get_param("~sample_rate", 16000))
        self.device = rospy.get_param("~device", None)
        self.language = rospy.get_param("~language", "en")

        # Listening / detection settings
        self.energy_threshold = float(rospy.get_param("~energy_threshold", 0.015))
        self.start_threshold = float(rospy.get_param("~start_threshold", 0.02))
        self.silence_threshold = float(rospy.get_param("~silence_threshold", 0.012))
        self.max_record_seconds = float(rospy.get_param("~max_record_seconds", 6.0))
        self.min_speech_seconds = float(rospy.get_param("~min_speech_seconds", 0.4))
        self.silence_duration_stop = float(rospy.get_param("~silence_duration_stop", 0.7))
        self.chunk_duration = float(rospy.get_param("~chunk_duration", 0.2))

        self.miro_speaking = False
        self.teacher_started = False

        rospy.Subscriber("/miro/speaking", Bool, self.miro_speaking_callback)
        rospy.Subscriber("/teacher/state", String, self.teacher_state_callback)

        rospy.loginfo("Loading Whisper model: %s", self.model_size)
        self.model = whisper.load_model(self.model_size)

        rospy.loginfo("STT ready. Listening is allowed during teacher speech, but not during MiRo speech.")

    # ---------------- subscribers ----------------

    def miro_speaking_callback(self, msg):
        self.miro_speaking = bool(msg.data)

    def teacher_state_callback(self, msg):
        state = (msg.data or "").strip()
        if state in ["SPEAKING", "IDLE"]:
            self.teacher_started = True

    # ---------------- listen policy ----------------

    def should_listen(self):
        # Keep listening during teacher speech so interruption works.
        # Do not listen while MiRo is speaking.
        return self.teacher_started and not self.miro_speaking

    # ---------------- audio helpers ----------------

    def compute_rms(self, audio):
        if audio is None or len(audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio))))

    def record_chunk(self, seconds):
        frames = int(self.sample_rate * seconds)
        audio = sd.rec(
            frames,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device
        )
        sd.wait()
        return np.squeeze(audio)

    def record_until_silence(self):
        """
        Wait for speech to begin, then keep recording until enough silence appears.
        """
        collected = []
        speech_started = False
        silence_time = 0.0
        total_time = 0.0

        while not rospy.is_shutdown() and self.should_listen():
            chunk = self.record_chunk(self.chunk_duration)
            rms = self.compute_rms(chunk)
            total_time += self.chunk_duration

            if not speech_started:
                if rms >= self.start_threshold:
                    speech_started = True
                    collected.append(chunk)
                    silence_time = 0.0
                    rospy.loginfo("[STT] Speech detected. Recording...")
                else:
                    if total_time >= self.max_record_seconds:
                        return None, 0.0
                    continue
            else:
                collected.append(chunk)

                if rms < self.silence_threshold:
                    silence_time += self.chunk_duration
                else:
                    silence_time = 0.0

                if silence_time >= self.silence_duration_stop:
                    break

                if total_time >= self.max_record_seconds:
                    break

        if not collected:
            return None, 0.0

        audio = np.concatenate(collected, axis=0)
        rms = self.compute_rms(audio)
        return audio, rms

    def save_wav(self, audio):
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)

            audio_i16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
            wf.writeframes(audio_i16.tobytes())

        return path

    # ---------------- text filtering ----------------

    def is_useful_text(self, text):
        t = (text or "").strip().lower()

        if not t:
            return False

        if len(t) < 4:
            return False

        words = t.split()

        # Valid short triggers should be accepted
        valid_short_phrases = {
            "i have a doubt",
            "i have doubt",
            "i have a question",
            "teacher i have a doubt",
            "i want to ask something",
            "i don't know",
            "i dont know",
            "i do not know",
            "no idea",
        }
        if t in valid_short_phrases:
            return True

        # reject very small broken fragments
        if len(words) == 1 and len(words[0]) < 5:
            return False

        bad_fragments = {
            "i ha",
            "can yo",
            "what i",
            "why d",
            "who i",
            "uh",
            "um",
            "hmm",
            "ah",
            "eh",
            "mmm",
        }
        if t in bad_fragments:
            return False

        return True

    # ---------------- main loop ----------------

    def run(self):
        rospy.loginfo("[STT] Ready. Listening for human speech...")

        while not rospy.is_shutdown():
            try:
                if not self.should_listen():
                    time.sleep(0.05)
                    continue

                audio, rms = self.record_until_silence()

                if audio is None:
                    time.sleep(0.1)
                    continue

                duration = len(audio) / float(self.sample_rate)

                if duration < self.min_speech_seconds:
                    rospy.loginfo("[STT] Speech too short (%.2fs). Skipping.", duration)
                    continue

                if rms < self.energy_threshold:
                    rospy.loginfo("[STT] Too quiet (rms=%.4f). Skipping.", rms)
                    continue

                wav_path = self.save_wav(audio)

                rospy.loginfo("[STT] Transcribing...")
                result = self.model.transcribe(
                    wav_path,
                    language=self.language,
                    fp16=False
                )

                if os.path.exists(wav_path):
                    os.remove(wav_path)

                text = (result.get("text") or "").strip()

                if not self.is_useful_text(text):
                    rospy.loginfo("[STT] Ignoring weak/partial text: %s", text)
                    continue

                if self.should_listen():
                    rospy.loginfo("[STT] You said: %s", text)
                    self.pub.publish(String(data=text))
                else:
                    rospy.loginfo("[STT] Skipped because MiRo started speaking.")

                time.sleep(0.1)

            except Exception as e:
                rospy.logerr("STT error: %s", str(e))
                time.sleep(0.3)


if __name__ == "__main__":
    node = STTNode()
    node.run()
