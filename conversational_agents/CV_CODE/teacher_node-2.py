#!/usr/bin/env python3
import os
import time
import json
import threading
import subprocess
import signal

import rospy
from std_msgs.msg import String, Bool


class TeacherNode:
    def __init__(self):
        rospy.init_node("teacher_node")

        self.topic_name = rospy.get_param("~topic_name", "King Arthur")
        self.wait_human_seconds = float(rospy.get_param("~wait_seconds", 6.0))
        self.quiz_count = int(rospy.get_param("~quiz_count", 5))
        self.sentence_pause = float(rospy.get_param("~sentence_pause", 0.25))
        self.miro_answer_timeout = float(rospy.get_param("~miro_answer_timeout", 8.0))

        self.wav_path = rospy.get_param("~wav_path", "/tmp/teacher.wav")

        # OpenAI
        self.openai_api_key = rospy.get_param("~openai_api_key", os.getenv("OPENAI_API_KEY", "").strip())
        self.openai_tts_voice = rospy.get_param("~openai_tts_voice", "coral")
        self.openai_tts_model = rospy.get_param("~openai_tts_model", "gpt-4o-mini-tts")
        self.openai_llm_model = rospy.get_param("~openai_llm_model", "gpt-4o-mini")

        self.pub_text = rospy.Publisher("/teacher/text", String, queue_size=10)
        self.pub_state = rospy.Publisher("/teacher/state", String, queue_size=10, latch=True)
        self.pub_phase = rospy.Publisher("/teacher/phase", String, queue_size=10, latch=True)
        self.pub_allow_interrupt = rospy.Publisher("/teacher/allow_miro_interrupt", Bool, queue_size=10, latch=True)
        self.pub_last_chunk = rospy.Publisher("/teacher/last_chunk", String, queue_size=10)
        self.pub_question_to_miro = rospy.Publisher("/teacher/question_to_miro", String, queue_size=10)

        rospy.Subscriber("/human/text", String, self.on_human_text)
        rospy.Subscriber("/miro/speaking", Bool, self.on_miro_speaking)
        rospy.Subscriber("/miro/answer", String, self.on_miro_answer)

        self._lock = threading.Lock()
        self._human_event = threading.Event()
        self._human_last = ""
        self._human_last_time = 0.0

        self._miro_answer_event = threading.Event()
        self._miro_answer = ""

        self._miro_speaking = False
        self._miro_speaking_event = threading.Event()

        self._play_proc = None
        self._interrupt_flag = threading.Event()

        self.last_chunk_text = ""
        self.story_lines_cache = []
        self.story_summary_cache = ""

        if self.openai_api_key:
            rospy.loginfo("Teacher OpenAI ready. TTS voice=%s TTS model=%s LLM model=%s",
                          self.openai_tts_voice, self.openai_tts_model, self.openai_llm_model)
        else:
            rospy.logwarn("Teacher OpenAI key missing. Set OPENAI_API_KEY before launch.")

        rospy.loginfo("Teacher ready (LLM human-doubt answering + OpenAI coral TTS).")

    # ---------------- basic pub helpers ----------------

    def set_state(self, s: str):
        self.pub_state.publish(String(data=s))

    def pulse_state(self, s: str, pulse_sec: float = 0.10):
        self.pub_state.publish(String(data=s))
        time.sleep(pulse_sec)
        self.pub_state.publish(String(data="IDLE"))

    def set_phase(self, p: str):
        self.pub_phase.publish(String(data=p))

    def allow_miro_interrupt(self, on: bool):
        self.pub_allow_interrupt.publish(Bool(data=on))

    def say(self, text: str):
        rospy.loginfo("\n[TEACHER SAYS] %s\n", text)
        self.pub_text.publish(String(data=text))

    # ---------------- subscribers ----------------

    def on_miro_speaking(self, msg: Bool):
        self._miro_speaking = bool(msg.data)
        self._miro_speaking_event.set()

    def on_miro_answer(self, msg: String):
        txt = (msg.data or "").strip()
        if not txt:
            return
        self._miro_answer = txt
        self._miro_answer_event.set()

    def on_human_text(self, msg: String):
        txt = (msg.data or "").strip()
        if not txt or len(txt) < 2:
            return
        with self._lock:
            self._human_last = txt
            self._human_last_time = time.time()
            self._human_event.set()
        self._interrupt_flag.set()
        rospy.loginfo("[HUMAN SAID] %s", txt)

    # ---------------- timing coordination ----------------

    def wait_until_miro_silent(self, timeout=20.0):
        start = time.time()
        while self._miro_speaking and (time.time() - start) < timeout and not rospy.is_shutdown():
            time.sleep(0.02)

    def wait_for_miro_turn(self, timeout_start=2.0, timeout_end=25.0):
        start = time.time()
        while not rospy.is_shutdown() and (time.time() - start) < timeout_start:
            if self._miro_speaking:
                break
            self._miro_speaking_event.clear()
            self._miro_speaking_event.wait(timeout=0.05)

        start2 = time.time()
        while not rospy.is_shutdown() and (time.time() - start2) < timeout_end:
            if not self._miro_speaking:
                return
            self._miro_speaking_event.clear()
            self._miro_speaking_event.wait(timeout=0.05)

    # ---------------- OpenAI TTS ----------------

    def _tts_generate_wav(self, text: str) -> bool:
        if not self.openai_api_key:
            rospy.logwarn("Teacher: OPENAI_API_KEY not set for TTS.")
            return False

        payload = {
            "model": self.openai_tts_model,
            "voice": self.openai_tts_voice,
            "input": text,
            "response_format": "wav",
        }

        cmd = [
            "curl",
            "--max-time", "15",
            "https://api.openai.com/v1/audio/speech",
            "-H", "Authorization: Bearer %s" % self.openai_api_key,
            "-H", "Content-Type: application/json",
            "-o", self.wav_path,
            "-d", json.dumps(payload),
        ]

        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            stdout, stderr = proc.communicate(timeout=18)

            if proc.returncode != 0:
                rospy.logwarn("Teacher TTS curl failed: %s", stderr.strip())
                return False

            if not os.path.exists(self.wav_path) or os.path.getsize(self.wav_path) == 0:
                rospy.logwarn("Teacher TTS output file missing or empty.")
                return False

            return True

        except subprocess.TimeoutExpired:
            rospy.logwarn("Teacher TTS timeout.")
            if proc is not None:
                proc.kill()
            return False

        except Exception as e:
            rospy.logwarn("Teacher TTS exception: %s", str(e))
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            return False

    def _stop_playback(self):
        try:
            if self._play_proc and self._play_proc.poll() is None:
                self._play_proc.send_signal(signal.SIGINT)
                time.sleep(0.05)
                if self._play_proc.poll() is None:
                    self._play_proc.terminate()
                time.sleep(0.05)
                if self._play_proc.poll() is None:
                    self._play_proc.kill()
        except Exception:
            pass
        self._play_proc = None

    def speak_interruptible(self, text: str) -> bool:
        self.wait_until_miro_silent()

        self._interrupt_flag.clear()
        self.set_state("SPEAKING")
        self.say(text)

        try:
            ok = self._tts_generate_wav(text)
        except Exception as e:
            rospy.logwarn("Teacher TTS generate failed: %s", str(e))
            ok = False

        if not ok:
            self.set_state("IDLE")
            return True

        try:
            self._play_proc = subprocess.Popen(
                ["aplay", self.wav_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            while self._play_proc.poll() is None and not rospy.is_shutdown():
                if self._interrupt_flag.is_set():
                    self._stop_playback()
                    self.set_state("IDLE")
                    return False
                time.sleep(0.02)
        except Exception as e:
            rospy.logwarn("Teacher playback failed: %s", str(e))

        self.set_state("IDLE")
        return True

    # ---------------- human wait ----------------

    def _consume_latest_human(self) -> str:
        with self._lock:
            return self._human_last

    def wait_for_human(self, seconds: float) -> str:
        self.set_phase("WAITING_HUMAN")
        self._human_event.clear()
        got = self._human_event.wait(timeout=seconds)
        self.set_phase("IDLE")
        if not got:
            return ""
        return self._consume_latest_human()

    # ---------------- OpenAI LLM ----------------

    def llm_text(self, system_prompt: str, user_prompt: str) -> str:
        if not self.openai_api_key:
            return ""

        payload = {
            "model": self.openai_llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.5,
        }

        cmd = [
            "curl",
            "--max-time", "15",
            "https://api.openai.com/v1/chat/completions",
            "-H", "Authorization: Bearer %s" % self.openai_api_key,
            "-H", "Content-Type: application/json",
            "-d", json.dumps(payload),
        ]

        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            stdout, stderr = proc.communicate(timeout=18)

            if proc.returncode != 0:
                rospy.logwarn("Teacher LLM curl failed: %s", stderr.strip())
                return ""

            data = json.loads(stdout)
            return (data["choices"][0]["message"]["content"] or "").strip()

        except subprocess.TimeoutExpired:
            rospy.logwarn("Teacher LLM timeout.")
            if proc is not None:
                proc.kill()
            return ""
        except Exception as e:
            rospy.logwarn("Teacher LLM exception: %s", str(e))
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            return ""

    def classify_human_doubt_relevance(self, doubt_text: str) -> str:
        system_prompt = (
            "You are a classroom teaching assistant. "
            "Classify the student's utterance into exactly one label only: "
            "RELEVANT, OUT_OF_TOPIC, or UNCLEAR. "
            "RELEVANT means it is a clear doubt/question about the current story lesson. "
            "OUT_OF_TOPIC means it is clear but unrelated to the current lesson. "
            "UNCLEAR means incomplete, badly transcribed, nonsense, or too vague to answer."
        )

        user_prompt = (
            "Current topic: {topic}\n"
            "Story summary: {summary}\n"
            "Recent lesson context: {last_chunk}\n"
            "Student utterance: {doubt}\n"
            "Return only one word: RELEVANT or OUT_OF_TOPIC or UNCLEAR."
        ).format(
            topic=self.topic_name,
            summary=self.story_summary_cache,
            last_chunk=self.last_chunk_text,
            doubt=doubt_text,
        )

        result = self.llm_text(system_prompt, user_prompt).upper().strip()

        if "RELEVANT" in result:
            return "RELEVANT"
        if "OUT_OF_TOPIC" in result:
            return "OUT_OF_TOPIC"
        return "UNCLEAR"

    def answer_human_doubt_llm(self, doubt_text: str) -> str:
        system_prompt = (
            "You are a smart, friendly classroom teacher. "
            "Answer the student's doubt naturally like a real human teacher. "
            "Use simple spoken English. Keep the answer short and clear, about 2 to 4 sentences. "
            "If the question is unclear or incomplete, reply exactly: "
            "'I did not understand your doubt. Can you please repeat it clearly?' "
            "If the question is outside the current lesson topic, reply exactly: "
            "'This is not the topic we are discussing. If you want, meet me after the class and I will clarify your doubt.' "
            "If the question is relevant, answer correctly using the lesson context. "
            "Do not say you are an AI."
        )

        user_prompt = (
            "Current topic: {topic}\n"
            "Story summary: {summary}\n"
            "Recent lesson context: {last_chunk}\n"
            "Student question: {doubt}"
        ).format(
            topic=self.topic_name,
            summary=self.story_summary_cache,
            last_chunk=self.last_chunk_text,
            doubt=doubt_text,
        )

        return self.llm_text(system_prompt, user_prompt)

    # ---------------- miro ask/wait ----------------

    def ask_miro_and_wait(self, payload: str) -> str:
        self.set_phase("WAITING_MIRO")
        self._miro_answer = ""
        self._miro_answer_event.clear()
        self._miro_speaking_event.clear()

        self.pub_question_to_miro.publish(String(data=payload))
        got = self._miro_answer_event.wait(timeout=self.miro_answer_timeout)
        ans = self._miro_answer if got else ""
        self.wait_for_miro_turn()
        return ans

    # ---------------- story builder ----------------

    def build_story(self):
        story_lines = [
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
            "And that is why King Arthur is remembered as fair, brave, and kind."
        ]

        summary = (
            "Arthur is a kind boy in a magical land. A sword is stuck in a stone. "
            "Many strong knights fail to pull it out. Arthur pulls it out, showing he is chosen to be king. "
            "Merlin recognizes Arthur's special role. Arthur later creates the Round Table to show fairness and equality."
        )

        mid_question = "What proved that Arthur was chosen to be the true king?"
        mid_answer = "He pulled the sword out of the stone when no one else could."

        quiz = [
            ("Where was the sword placed?", "Inside a stone in the town square."),
            ("Who was watching Arthur carefully?", "Merlin the wizard."),
            ("Why did Arthur make the Round Table?", "So everyone would be equal and respected."),
            ("What did Arthur promise to do?", "To protect people who cannot protect themselves."),
            ("What do people remember Arthur for?", "Being fair, brave, and kind."),
        ]

        self.story_lines_cache = story_lines[:]
        self.story_summary_cache = summary
        return story_lines, mid_question, mid_answer, quiz

    # ---------------- doubt handling ----------------

    def explain_miro_doubt(self, doubt_text: str):
        t = (doubt_text or "").strip().lower()
        self.set_phase("DOUBT_EXPLAIN")

        if "who is arthur" in t or ("who" in t and "arthur" in t):
            self.speak_interruptible("Arthur is the main character in the story, and he becomes King Arthur.")
            self.speak_interruptible("He is special because he pulls the sword out of the stone when nobody else can.")
            self.speak_interruptible("That moment shows he is chosen to lead, and he tries to lead with kindness and courage.")
            return

        if "round table" in t:
            self.speak_interruptible("The Round Table is where Arthur and his knights meet to talk and make fair decisions.")
            self.speak_interruptible("It is round so nobody sits as the boss, so everyone is equal and respected.")
            self.speak_interruptible("That is why the Round Table means fairness and teamwork.")
            return

        if "sword" in t and "stone" in t:
            self.speak_interruptible("The sword in the stone is a magical test in the legend.")
            self.speak_interruptible("Many strong knights tried, but only the true king could pull it out.")
            self.speak_interruptible("When Arthur pulled it out easily, everyone understood he was chosen to lead.")
            return

        self.speak_interruptible("Okay, I understand your doubt. I will explain clearly.")
        if self.last_chunk_text:
            self.speak_interruptible("This is the part we were talking about.")
            self.speak_interruptible(self.last_chunk_text)
        self.speak_interruptible("The main meaning is bravery, fairness, and doing the right thing.")

    def clarify_human_doubt(self, doubt_text: str):
        self.set_phase("HUMAN_DOUBT")
        self.allow_miro_interrupt(False)

        classification = self.classify_human_doubt_relevance(doubt_text)

        if classification == "UNCLEAR":
            self.speak_interruptible("I did not understand your doubt. Can you please repeat it clearly?")
            return

        if classification == "OUT_OF_TOPIC":
            self.speak_interruptible(
                "This is not the topic we are discussing. If you want, meet me after the class and I will clarify your doubt."
            )
            return

        answer = self.answer_human_doubt_llm(doubt_text)
        if answer:
            self.speak_interruptible(answer)
        else:
            self.speak_interruptible("I did not understand your doubt. Can you please repeat it clearly?")

    def miro_doubt_sequence(self):
        self.set_phase("MIRO_DOUBT")
        self.allow_miro_interrupt(False)

        _ = self.ask_miro_and_wait("__MIRO_INTERRUPT__")
        self.speak_interruptible("Okay MiRo. Can you tell me where the part you have not understood?")
        doubt_text = self.ask_miro_and_wait("__MIRO_DOUBT_DETAIL__")

        self.speak_interruptible("Okay MiRo. I understand your doubt.")
        self.explain_miro_doubt(doubt_text)

        self.speak_interruptible("Anybody have doubts? You can ask now.")
        human = self.wait_for_human(self.wait_human_seconds)
        if human:
            self.clarify_human_doubt(human)

    # ---------------- feedback ----------------

    def teacher_feedback_for_miro(self, miro_ans: str, correct_ans: str):
        if not miro_ans:
            self.set_phase("QUIZ_FEEDBACK")
            self.speak_interruptible("MiRo did not answer. I will tell you the right answer.")
            self.speak_interruptible(correct_ans)
            return

        low = miro_ans.strip().lower()

        if low in ("i don't know", "i dont know", "i do not know"):
            self.set_phase("QUIZ_FEEDBACK")
            self.speak_interruptible("It is okay MiRo.")
            self.pulse_state("MIRO_OKAY")
            self.speak_interruptible("The correct answer is:")
            self.speak_interruptible(correct_ans)
            return

        if low == correct_ans.strip().lower():
            self.set_phase("QUIZ_FEEDBACK")
            self.speak_interruptible("Very good MiRo! This is the right answer.")
            self.pulse_state("MIRO_CORRECT")
            return

        self.set_phase("QUIZ_FEEDBACK")
        self.speak_interruptible("That answer is wrong MiRo.")
        self.pulse_state("MIRO_WRONG")
        self.speak_interruptible("It is okay MiRo.")
        self.pulse_state("MIRO_OKAY")
        self.speak_interruptible("I will tell you the right answer.")
        self.speak_interruptible(correct_ans)

    # ---------------- main run ----------------

    def run(self):
        story_lines, mid_q, mid_a, quiz = self.build_story()

        self.set_phase("GREETING")
        self.allow_miro_interrupt(False)
        self.speak_interruptible(
            "Hello everyone! How are you today? I am so excited! Today I will tell you a magical story!"
        )
        time.sleep(self.sentence_pause)

        self.set_phase("STORY_PART_1")
        self.allow_miro_interrupt(False)

        for idx, line in enumerate(story_lines[:6], start=1):
            self.last_chunk_text = line
            self.pub_last_chunk.publish(String(data=line))

            finished = self.speak_interruptible(line)
            time.sleep(self.sentence_pause)

            if not finished:
                self.clarify_human_doubt(self._consume_latest_human())

            if idx == 4:
                self.miro_doubt_sequence()

        self.set_phase("STORY_PART_2")
        for line in story_lines[6:12]:
            self.last_chunk_text = line
            self.pub_last_chunk.publish(String(data=line))

            finished = self.speak_interruptible(line)
            time.sleep(self.sentence_pause)

            if not finished:
                self.clarify_human_doubt(self._consume_latest_human())

        self.set_phase("MID_QUESTION")
        self.last_chunk_text = f"{mid_q} (Correct: {mid_a})"
        self.pub_last_chunk.publish(String(data=self.last_chunk_text))

        self.speak_interruptible(f"Okay now tell me this: {mid_q}")
        self.speak_interruptible("Anybody want to answer or ask a doubt?")
        human = self.wait_for_human(self.wait_human_seconds)
        if human:
            self.clarify_human_doubt(human)

        miro_ans = self.ask_miro_and_wait(f"MID::{mid_q}::{mid_a}")
        self.teacher_feedback_for_miro(miro_ans, mid_a)

        self.set_phase("STORY_PART_3")
        for line in story_lines[12:]:
            self.last_chunk_text = line
            self.pub_last_chunk.publish(String(data=line))

            finished = self.speak_interruptible(line)
            time.sleep(self.sentence_pause)

            if not finished:
                self.clarify_human_doubt(self._consume_latest_human())

        self.set_phase("QUIZ_INTRO")
        self.speak_interruptible("Okay now I will ask you some questions based on the story I just told.")
        self.set_phase("QUIZ")

        for i, (q, correct) in enumerate(quiz[: self.quiz_count], start=1):
            self.last_chunk_text = f"Question: {q} | Correct: {correct}"
            self.pub_last_chunk.publish(String(data=self.last_chunk_text))

            self.speak_interruptible(f"Question {i}. {q}")
            miro_ans = self.ask_miro_and_wait(f"QUIZ::{i}::{q}::{correct}")
            self.teacher_feedback_for_miro(miro_ans, correct)
            time.sleep(self.sentence_pause)

        self.set_phase("DONE")
        self.speak_interruptible("Great job everyone! The lecture is complete. Thank you and bye bye!")


if __name__ == "__main__":
    TeacherNode().run()
