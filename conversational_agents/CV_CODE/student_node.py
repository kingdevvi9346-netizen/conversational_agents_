#!/usr/bin/env python3
"""
student_node.py
---------------
A ROS node representing a HUMAN STUDENT in the classroom session.

Subscribes to:
    /teacher/state          (String) — teacher's current state
    /teacher/phase          (String) — current lesson phase
    /teacher/text           (String) — what the teacher is saying
    /teacher/last_chunk     (String) — last story sentence spoken
    /teacher/question_to_miro (String) — quiz/question payloads
    /human/text             (String) — what the student said (from STT)
    /miro/answer            (String) — MiRo's answer (student can hear it)
    /miro/speaking          (Bool)   — whether MiRo is currently speaking

Publishes:
    /student/state          (String) — student's current state
    /student/text           (String) — student's spoken/typed response

This node does NOT include any MiRo robot control (no kinematics,
no cosmetics, no TTS via piper). It only tracks lesson events and
logs the student-side of the session.
"""

import rospy
from std_msgs.msg import String, Bool


# ── Lesson phases where the student is expected to respond ──────────────────
OPEN_FLOOR_PHASES = {
    "WAITING_HUMAN",   # teacher explicitly waiting for student input
    "MID_QUESTION",    # mid-story comprehension question open to students
    "QUIZ",            # quiz round
    "QUIZ_FEEDBACK",   # teacher giving feedback — student listens
    "HUMAN_DOUBT",     # teacher is answering a student doubt
}


class StudentNode:

    def __init__(self):

        rospy.init_node("student_node")

        # ── Publishers ──────────────────────────────────────────────────────
        self.pub_state = rospy.Publisher("/student/state", String, queue_size=10, latch=True)
        self.pub_text  = rospy.Publisher("/student/text",  String, queue_size=10)

        # ── Subscribers ─────────────────────────────────────────────────────
        rospy.Subscriber("/teacher/state",           String, self.on_teacher_state)
        rospy.Subscriber("/teacher/phase",           String, self.on_teacher_phase)
        rospy.Subscriber("/teacher/text",            String, self.on_teacher_text)
        rospy.Subscriber("/teacher/last_chunk",      String, self.on_last_chunk)
        rospy.Subscriber("/teacher/question_to_miro",String, self.on_teacher_question)
        rospy.Subscriber("/human/text",              String, self.on_human_text)
        rospy.Subscriber("/miro/answer",             String, self.on_miro_answer)
        rospy.Subscriber("/miro/speaking",           Bool,   self.on_miro_speaking)

        # ── Internal state ──────────────────────────────────────────────────
        self.teacher_state   = "IDLE"
        self.lesson_phase    = "IDLE"
        self.last_chunk      = ""
        self.miro_speaking   = False
        self.floor_is_open   = False   # True when teacher expects student input

        rospy.loginfo("[STUDENT] Student node ready. Listening to classroom session.")

    # -----------------------------------------------------------------------
    # Teacher state callbacks
    # -----------------------------------------------------------------------

    def on_teacher_state(self, msg):
        """
        React to teacher's state changes.
        States: SPEAKING | IDLE | MIRO_CORRECT | MIRO_WRONG | MIRO_OKAY
        """
        state = (msg.data or "").strip()
        prev  = self.teacher_state
        self.teacher_state = state

        if state == "SPEAKING":
            # Teacher has started speaking — student should listen
            self.set_student_state("LISTENING")
            rospy.loginfo("[STUDENT] Teacher is speaking — listening.")

        elif state == "IDLE" and prev == "SPEAKING":
            # Teacher just finished speaking — student can now speak if floor is open
            if self.floor_is_open:
                self.set_student_state("CAN_RESPOND")
                rospy.loginfo("[STUDENT] Teacher finished — floor is open, student may respond.")
            else:
                self.set_student_state("IDLE")

        elif state == "MIRO_CORRECT":
            rospy.loginfo("[STUDENT] MiRo got the answer correct!")

        elif state == "MIRO_WRONG":
            rospy.loginfo("[STUDENT] MiRo got the answer wrong.")

        elif state == "MIRO_OKAY":
            rospy.loginfo("[STUDENT] Teacher reassured MiRo — it is okay.")

    def on_teacher_phase(self, msg):
        """
        Track lesson phase so student knows when participation is expected.
        Phases: GREETING | STORY_PART_1 | STORY_PART_2 | MID_QUESTION |
                STORY_PART_3 | QUIZ_INTRO | QUIZ | QUIZ_FEEDBACK |
                WAITING_HUMAN | HUMAN_DOUBT | MIRO_DOUBT | DOUBT_EXPLAIN | DONE
        """
        phase = (msg.data or "").strip()
        self.lesson_phase = phase

        # Decide if the floor is open for student participation
        self.floor_is_open = phase in OPEN_FLOOR_PHASES

        rospy.loginfo("[STUDENT] Lesson phase → %s  (floor_open=%s)", phase, self.floor_is_open)

        if phase == "WAITING_HUMAN":
            self.set_student_state("CAN_RESPOND")
            rospy.loginfo("[STUDENT] Teacher is waiting — student can speak now.")

        elif phase == "DONE":
            self.set_student_state("IDLE")
            rospy.loginfo("[STUDENT] Lesson is complete.")

    def on_teacher_text(self, msg):
        """
        Log every sentence the teacher says — student is hearing this.
        """
        text = (msg.data or "").strip()
        if text:
            rospy.loginfo("[STUDENT HEARS TEACHER] %s", text)

    def on_last_chunk(self, msg):
        """
        Track the last story sentence spoken by the teacher.
        Useful context if student wants to ask a doubt about it.
        """
        chunk = (msg.data or "").strip()
        if chunk:
            self.last_chunk = chunk
            rospy.loginfo("[STUDENT] Story chunk received: %s", chunk)

    # -----------------------------------------------------------------------
    # Quiz / question callbacks
    # -----------------------------------------------------------------------

    def on_teacher_question(self, msg):
        """
        React to questions the teacher sends to MiRo.
        Student can also hear these questions and think about the answer.
        """
        payload = (msg.data or "").strip()

        if payload == "__MIRO_INTERRUPT__":
            rospy.loginfo("[STUDENT] MiRo is raising a doubt — waiting for doubt handling.")

        elif payload == "__MIRO_DOUBT_DETAIL__":
            rospy.loginfo("[STUDENT] Teacher asking MiRo to explain the doubt.")

        elif payload.startswith("MID::"):
            parts = payload.split("::", 2)
            question = parts[1].strip() if len(parts) >= 2 else payload
            rospy.loginfo("[STUDENT] Mid-question asked: %s", question)
            rospy.loginfo("[STUDENT] Student can also answer this question.")

        elif payload.startswith("QUIZ::"):
            parts = payload.split("::", 3)
            q_num  = parts[1].strip() if len(parts) > 1 else "?"
            q_text = parts[2].strip() if len(parts) > 2 else payload
            rospy.loginfo("[STUDENT] Quiz Q%s: %s", q_num, q_text)

    # -----------------------------------------------------------------------
    # Human text callback (student's own speech via STT)
    # -----------------------------------------------------------------------

    def is_valid_student_question(self, text: str) -> bool:
        """
        Check whether the student's interruption is a valid question
        or doubt — NOT random noise or off-topic chatter.

        A valid student interruption must contain at least one of:
          1. A question word / doubt phrase  (general intent)
          2. A lesson-related keyword        (topic relevance)

        ── ADD YOUR OWN PHRASES BELOW ──────────────────────────────────
        You can extend QUESTION_TRIGGERS or LESSON_KEYWORDS with
        your own words at any time.
        ────────────────────────────────────────────────────────────────
        """

        t = (text or "").lower().strip()

        if not t:
            return False

        # ── Rule 1: Minimum word count ───────────────────────────────
        # A valid question needs at least 3 words.
        # Single words or two-word fragments are likely noise.
        words = t.split()
        if len(words) < 3:
            rospy.loginfo("[STUDENT VALIDATE] Rejected — too short (%d words): '%s'", len(words), text)
            return False

        # ── Rule 2: Must contain a question / doubt trigger word ─────
        # These show the student has an INTENT to ask something.
        # ✏️  ADD YOUR OWN TRIGGERS HERE ↓
        QUESTION_TRIGGERS = {
            # Explicit Doubt / Clarification
            "doubt", "question", "confused", "understand", "clarify",
            "don't understand", "dont understand", "not clear", "lost",
            "i don't know", "i dont know", "no idea", "not sure",
            "i have a doubt", "i have a question", "i'm curious",
            "i want to ask", "can i ask", "excuse me", "sorry",
            "please explain", "can you explain", "can you repeat", "say again",
            "repeat that", "what do you mean", "i am confused", "meaning of",
            # Interrogatives / Sentence Starters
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

        # ── Rule 3: Must contain a lesson-related keyword ────────────
        # These ensure the question is ABOUT the current lesson topic.
        # ✏️  ADD YOUR OWN LESSON KEYWORDS HERE ↓
        LESSON_KEYWORDS = {
            # Main Characters & Figures
            "arthur", "king", "merlin", "wizard", "knight", "knights",
            # Objects & Symbols
            "sword", "stone", "excalibur", "round table", "roundtable",
            "crown", "castle", "silver", "lightning", "square",
            # Concepts & Values
            "magical", "legend", "brave", "bravery", "courage", "fair",
            "chosen", "pulled", "pulling", "equal", "equality", "respect",
            "protect", "danger", "hope", "leadership", "leader", "noble",
            # Contextual
            "story", "lesson", "class", "topic", "happened", "history",
        }

        has_trigger = any(trigger in t for trigger in QUESTION_TRIGGERS)
        has_keyword = any(keyword in t for keyword in LESSON_KEYWORDS)

        # Valid if it has a question intent OR a lesson keyword
        # (either alone is enough — student saying "what is excalibur?" is valid)
        if has_trigger or has_keyword:
            rospy.loginfo(
                "[STUDENT VALIDATE] Accepted (trigger=%s, keyword=%s): '%s'",
                has_trigger, has_keyword, text
            )
            return True

        # Neither matched — likely random speech / noise
        rospy.loginfo("[STUDENT VALIDATE] Rejected — no question intent or lesson keyword: '%s'", text)
        return False

    def on_human_text(self, msg):
        """
        Called when the STT node captures student speech.
        Validates whether it is a real question before publishing.
        """
        text = (msg.data or "").strip()
        if not text:
            return

        rospy.loginfo("[STUDENT SPOKE] %s", text)

        # ── Validation gate ──────────────────────────────────────────
        # Check if this is a genuine student question/doubt.
        # If not — it is noise, random chatter, or off-topic speech.
        # Drop it silently so the teacher is NOT interrupted.
        if not self.is_valid_student_question(text):
            rospy.loginfo("[STUDENT] Interruption dropped — not a valid question.")
            return
        # ─────────────────────────────────────────────────────────────

        self.set_student_state("SPEAKING")

        # Forward on the student's own topic so other nodes can track it
        self.pub_text.publish(String(data=text))

        self.set_student_state("WAITING_RESPONSE")

    # -----------------------------------------------------------------------
    # MiRo callbacks (student observes MiRo as a classmate)
    # -----------------------------------------------------------------------

    def on_miro_answer(self, msg):
        """
        Student hears MiRo's answer — logs it for awareness.
        """
        answer = (msg.data or "").strip()
        if answer:
            rospy.loginfo("[STUDENT HEARS MIRO] MiRo answered: %s", answer)

    def on_miro_speaking(self, msg):
        """
        Track whether MiRo is currently speaking.
        Student should not talk while MiRo is speaking.
        """
        self.miro_speaking = bool(msg.data)

        if self.miro_speaking:
            rospy.loginfo("[STUDENT] MiRo is speaking — student waiting.")
        else:
            rospy.loginfo("[STUDENT] MiRo finished speaking.")

    # -----------------------------------------------------------------------
    # Student state publisher
    # -----------------------------------------------------------------------

    def set_student_state(self, state: str):
        """
        Publish the student's current state so other nodes can react.

        States:
            IDLE            — doing nothing
            LISTENING       — teacher is speaking, student is listening
            CAN_RESPOND     — floor is open, student may speak
            SPEAKING        — student is currently speaking (STT captured)
            WAITING_RESPONSE— student spoke, waiting for teacher's reply
        """
        self.pub_state.publish(String(data=state))
        rospy.loginfo("[STUDENT STATE] → %s", state)

    # -----------------------------------------------------------------------
    # Main spin
    # -----------------------------------------------------------------------

    def spin(self):
        rospy.loginfo("[STUDENT] Spinning — monitoring classroom session.")
        rospy.spin()


if __name__ == "__main__":
    node = StudentNode()
    node.spin()
