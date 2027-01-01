"""Stateful environment and validated dispatch for six diagnostic tools."""

import json
import re
from copy import deepcopy

from utils.data_pipeline import parse_question
from utils.agent_tools import create_tool_registry


def execute_tool_call(
    action_text,
    registry
):

    # 1. Parse the generated action
    try:
        action = json.loads(action_text)

    except (json.JSONDecodeError, TypeError):
        return {
            "status": "error",
            "tool": None,
            "error": "invalid_json"
        }

    # 2. Validate the action structure
    if not isinstance(action, dict):
        return {
            "status": "error",
            "tool": None,
            "error": "invalid_action_type"
        }

    if set(action.keys()) != {"tool"}:
        return {
            "status": "error",
            "tool": None,
            "error": "invalid_action_schema"
        }

    tool_name = action["tool"]

    if not isinstance(tool_name, str):
        return {
            "status": "error",
            "tool": None,
            "error": "invalid_tool_name"
        }

    # 3. Validate the requested tool
    if tool_name not in registry:
        return {
            "status": "error",
            "tool": tool_name,
            "error": "unknown_tool"
        }

    # 4. Execute the tool
    observation = registry[tool_name]()

    # 5. Build response
    result = {
        "status": "success",
        "tool": tool_name,
        "observation": observation
    }

    # Reject non-JSON numerical values.
    json.dumps(result, allow_nan=False)

    return result


class DiagnosticEnvironment:

    def __init__(self, max_turns=8):

        if max_turns < 1:
            raise ValueError("max_turns must be positive")

        self.max_turns = max_turns
        self.registry = {}

        self.question = None
        self.drive_df = None
        self.engineering_df = None

        self.turn = 0
        self.history = []

        self.terminated = False
        self.truncated = False

        self.final_answer = None


    def reset(self, question):

        parsed = parse_question(question)

        self.question = question

        self.drive_df = parsed["drive_test"]
        self.engineering_df = parsed["engineering"]

        self.registry = create_tool_registry(
            drive_df=self.drive_df,
            engineering_df=self.engineering_df
        )

        self.turn = 0
        self.history = []

        self.terminated = False
        self.truncated = False

        self.final_answer = None

        return {
            "question": self.question,
            "available_tools": list(self.registry.keys()),
            "turn": self.turn,
            "max_turns": self.max_turns
        }


    @property
    def done(self):

        return self.terminated or self.truncated


    def step(self, action_text):

        if self.drive_df is None:
            raise RuntimeError("Call reset() before step()")

        if self.done:
            raise RuntimeError("Episode has already ended")

        self.turn += 1

        # 1. Check final diagnosis
        final_match = re.fullmatch(
            r"\\boxed\{(C[1-8])\}",
            action_text.strip()
        )

        if final_match is not None:

            self.final_answer = final_match.group(1)

            self.terminated = True

            observation = {
                "status": "success",
                "type": "final_answer",
                "answer": self.final_answer
            }

        # 2. Dispatch tool call
        else:

            observation = execute_tool_call(
                action_text=action_text,
                registry=self.registry
            )

        # 3. Check turn limit
        if not self.terminated:
            if self.turn >= self.max_turns:
                self.truncated = True

        # 4. Record interaction
        transition = {
            "turn": self.turn,
            "action": action_text,
            "observation": observation,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "done": self.done
        }

        self.history.append(deepcopy(transition))

        return transition
