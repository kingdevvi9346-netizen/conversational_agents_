#!/usr/bin/env python3
"""
test_student_mock.py
--------------------
A standalone mock test for student_node.py logic.

Simulates the full classroom session WITHOUT needing ROS, roscore,
or any robot hardware. All rospy calls are replaced with print statements.

Run with:
    python3 test_student_mock.py
"""

# ── Mock rospy so the student logic runs without ROS ────────────────────────

class MockMsg:
    def __init__(self, data):
        self.data = data

class MockPublisher:
    def __init__(self, topic, *args, **kwargs):
        self.topic = topic
    def publish(self, msg):
        data = msg.data if hasattr(msg, "data") else msg
        print(f"    [PUB → {self.topic}]  {data}")

class MockSubscriber:
    def __init__(self, *args, **kwargs):
        pass

class MockLogger:
    @staticmethod
    def info(fmt, *args):
        print("  LOG:", fmt % args if args else fmt)
    @staticmethod
    def loginfo(fmt, *args):
        print("  LOG:", fmt % args if args else fmt)
    @staticmethod
    def logwarn(fmt, *args):
        print("  WARN:", fmt % args if args else fmt)

import sys, types

# Build a fake rospy module
rospy_mock = types.ModuleType("rospy")
rospy_mock.Publisher   = MockPublisher
rospy_mock.Subscriber  = MockSubscriber
rospy_mock.loginfo     = MockLogger.info
rospy_mock.logwarn     = MockLogger.logwarn
rospy_mock.init_node   = lambda *a, **k: None
rospy_mock.spin        = lambda: None

# Build a fake std_msgs.msg module
std_msgs_mock          = types.ModuleType("std_msgs")
std_msgs_msg_mock      = types.ModuleType("std_msgs.msg")
std_msgs_msg_mock.String = MockMsg
std_msgs_msg_mock.Bool   = MockMsg
std_msgs_mock.msg        = std_msgs_msg_mock
sys.modules["rospy"]          = rospy_mock
sys.modules["std_msgs"]       = std_msgs_mock
sys.modules["std_msgs.msg"]   = std_msgs_msg_mock

# ── Now import the real student node ────────────────────────────────────────
sys.path.insert(0, "/Volumes/arjun/conversational_agents/CV_CODE")
from student_node import StudentNode

# ── Helpers ─────────────────────────────────────────────────────────────────

SEP  = "─" * 65
PASS = "✅ PASS"
FAIL = "❌ FAIL"

def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)

def send(node, topic_method, data):
    """Simulate a ROS topic message arriving at the node."""
    topic_method(MockMsg(data))

# ── Build node ───────────────────────────────────────────────────────────────
section("STARTUP — Creating StudentNode")
node = StudentNode()

# ════════════════════════════════════════════════════════════════════════════
# TEST 1 — Teacher begins lesson (GREETING phase)
# ════════════════════════════════════════════════════════════════════════════
section("TEST 1 — Teacher Greeting Phase")
send(node, node.on_teacher_phase, "GREETING")
send(node, node.on_teacher_state, "SPEAKING")
send(node, node.on_teacher_text,  "Hello everyone! Today I will tell you a magical story!")
send(node, node.on_teacher_state, "IDLE")
print(f"  floor_is_open = {node.floor_is_open}  (expected False)  →  {PASS if not node.floor_is_open else FAIL}")

# ════════════════════════════════════════════════════════════════════════════
# TEST 2 — Story Part 1 lines + last chunk tracking
# ════════════════════════════════════════════════════════════════════════════
section("TEST 2 — Story Lines & Last Chunk Tracking")
send(node, node.on_teacher_phase, "STORY_PART_1")
send(node, node.on_teacher_state, "SPEAKING")
send(node, node.on_teacher_text,  "In a magical land, a young boy named Arthur dreamed of being brave.")
send(node, node.on_last_chunk,    "In a magical land, a young boy named Arthur dreamed of being brave.")
send(node, node.on_teacher_state, "IDLE")
print(f"  last_chunk set correctly → {PASS if 'Arthur' in node.last_chunk else FAIL}")

# ════════════════════════════════════════════════════════════════════════════
# TEST 3 — Validation: Valid student questions (should PASS)
# ════════════════════════════════════════════════════════════════════════════
section("TEST 3 — Valid Student Questions (all should be ACCEPTED)")

valid_inputs = [
    "What is the round table?",
    "Who is Merlin the wizard?",
    "Why did Arthur pull the sword?",
    "I have a doubt about excalibur",
    "Can you explain what happened with the stone?",
    "I am confused about the knight",
    "Teacher can you repeat that?",
    "I don't understand what bravery means here",
    "What does courage mean in this story?",
    "Who was chosen to be the king?",
]

for q in valid_inputs:
    result = node.is_valid_student_question(q)
    status = PASS if result else FAIL
    print(f"  {status}  \"{q}\"")

# ════════════════════════════════════════════════════════════════════════════
# TEST 4 — Validation: Noise / off-topic (should be REJECTED)
# ════════════════════════════════════════════════════════════════════════════
section("TEST 4 — Noise / Off-Topic (all should be REJECTED)")

invalid_inputs = [
    "uh",
    "hmm okay",
    "the the the",
    "I like pizza",
    "What time is lunch?",
    "okay",
    "yes yes",
    "ha",
    "my bag is on the table",
    "the weather is nice today",
]

for q in invalid_inputs:
    result = node.is_valid_student_question(q)
    status = PASS if not result else FAIL
    print(f"  {status}  \"{q}\"")

# ════════════════════════════════════════════════════════════════════════════
# TEST 5 — Floor open: WAITING_HUMAN phase
# ════════════════════════════════════════════════════════════════════════════
section("TEST 5 — Floor Opens When Teacher Waits for Human")
send(node, node.on_teacher_phase, "WAITING_HUMAN")
print(f"  floor_is_open = {node.floor_is_open}  (expected True)  →  {PASS if node.floor_is_open else FAIL}")

# ════════════════════════════════════════════════════════════════════════════
# TEST 6 — Valid student speaks during open floor
# ════════════════════════════════════════════════════════════════════════════
section("TEST 6 — Student Speaks Valid Question (should publish)")
print("  Sending: 'What proved Arthur was the true king?'")
send(node, node.on_human_text, "What proved Arthur was the true king?")

# ════════════════════════════════════════════════════════════════════════════
# TEST 7 — Invalid student speech during open floor (noise)
# ════════════════════════════════════════════════════════════════════════════
section("TEST 7 — Student Noise During Open Floor (should be DROPPED)")
print("  Sending: 'I like pizza today'")
send(node, node.on_human_text, "I like pizza today")

# ════════════════════════════════════════════════════════════════════════════
# TEST 8 — Quiz round
# ════════════════════════════════════════════════════════════════════════════
section("TEST 8 — Quiz Round (student hears all questions)")
send(node, node.on_teacher_phase, "QUIZ")
send(node, node.on_teacher_question, "QUIZ::1::Where was the sword placed?::Inside a stone in the town square.")
send(node, node.on_teacher_question, "QUIZ::2::Who was watching Arthur carefully?::Merlin the wizard.")
send(node, node.on_teacher_question, "QUIZ::3::Why did Arthur make the Round Table?::So everyone would be equal.")

# ════════════════════════════════════════════════════════════════════════════
# TEST 9 — MiRo answers + student hears it
# ════════════════════════════════════════════════════════════════════════════
section("TEST 9 — MiRo Answers (student hears as classmate)")
send(node, node.on_miro_speaking, True)
send(node, node.on_miro_answer,   "Inside a stone in the town square.")
send(node, node.on_miro_speaking, False)

# ════════════════════════════════════════════════════════════════════════════
# TEST 10 — Lesson ends
# ════════════════════════════════════════════════════════════════════════════
section("TEST 10 — Lesson Done")
send(node, node.on_teacher_phase, "DONE")
send(node, node.on_teacher_text,  "Great job everyone! The lecture is complete. Thank you and bye bye!")
print(f"  floor_is_open = {node.floor_is_open}  (expected False)  →  {PASS if not node.floor_is_open else FAIL}")

# ── Summary ──────────────────────────────────────────────────────────────────
section("ALL TESTS COMPLETE")
print("  If all rows show ✅ PASS — student_node logic is working correctly.")
print(SEP + "\n")
