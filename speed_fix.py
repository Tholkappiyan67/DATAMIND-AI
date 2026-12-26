"""Makes chat answers faster. Run once from the project root: python speed_fix.py"""

from pathlib import Path

QUICK_PLAN = r'''

def quick_plan(question: str, frame: pd.DataFrame) -> list[ToolCallRequest]:
    """Use keyword rules before the model, but only for simple, unfiltered questions."""
    text = question.lower().strip(" ?.!")
    text = re.sub(r"\b(in|of) (the|this) (dataset|data|file)\b", "", text).strip()
    plan = fallback_plan(text, frame)
    if not plan or plan[0].name == "correlation_analysis":
        return plan
    # Filters, rankings, trends and multi-part questions need more than a keyword rule
    complex_words = (
        r"\b(where|only|above|below|over|under|than|between|excluding|except|for|in|"
        r"not|without|and|lowest|least|top|monthly|trend)\b"
    )
    if re.search(complex_words, text):
        return []
    simple_count = (
        r"how many (rows|records|columns)"
        r"( are there| are available| does (it|the dataset) have)?"
    )
    if plan[0].name == "get_dataset_info" and not re.fullmatch(simple_count, text):
        return []
    return plan
'''

TESTS = '''"""Tests for the faster chat path."""

import pandas as pd

from backend.agents.graph import answer_question
from backend.agents.router import quick_plan

FRAME = pd.DataFrame({"region": ["North", "South"], "sales": [10.0, 30.0]})


class CountingLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        call = {"function": {"name": "get_dataset_info", "arguments": {}}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": [call]}}


def test_simple_question_skips_the_model():
    llm = CountingLLM()
    answer = answer_question("What is the average sales?", FRAME, llm=llm, fast=True)
    assert llm.calls == 0
    assert answer.steps[0]["data"]["mean"] == 20.0


def test_filtered_question_is_left_to_the_model():
    assert quick_plan("What is the average sales in North?", FRAME) == []


def test_model_is_called_once_when_the_tool_succeeds():
    llm = CountingLLM()
    answer_question("Describe the dataset", FRAME, llm=llm, fast=True)
    assert llm.calls == 1
'''

EDITS = {
    "backend/agents/graph.py": [
        ("import fallback_plan\n", "import fallback_plan, quick_plan\n"),
        ("    max_tool_calls: int,\n):", "    max_tool_calls: int,\n    fast: bool = False,\n):"),
        (
            '            return {"pending_calls": []}\n        try:\n',
            '            return {"pending_calls": []}\n'
            '        if fast and state["step_count"] == 0:\n'
            '            quick = quick_plan(state["question"], frame)\n'
            "            if quick:\n"
            '                note = "Answered by keyword rules, without the model."\n'
            '                return {"pending_calls": quick, "notes": [note]}\n'
            "        try:\n",
        ),
        (
            '        if state["fallback_used"] or state["step_count"] >= max_tool_calls:\n',
            '        succeeded = all(step["status"] == "ok" for step in state["steps"])\n'
            "        if fast and succeeded:\n"
            '            return "finalize"\n'
            '        if state["fallback_used"] or state["step_count"] >= max_tool_calls:\n',
        ),
        (
            "    max_tool_calls: int | None = None,\n",
            "    max_tool_calls: int | None = None,\n    fast: bool = False,\n",
        ),
        ("        limit,\n    )", "        limit,\n        fast,\n    )"),
    ],
    "backend/routes/chat.py": [
        ("stored.frame, llm=llm)", "stored.frame, llm=llm, fast=True)"),
    ],
    "backend/services/llm_service.py": [
        ('"stream": False,\n', '"stream": False,\n            "keep_alive": "30m",\n'),
    ],
}


def main() -> None:
    router = Path("backend/agents/router.py")
    router_text = router.read_text(encoding="utf-8")
    if "def quick_plan" in router_text:
        print("Already applied. Nothing changed.")
        return

    # Prepare every change first, so a mismatch leaves all files untouched
    updated = {router: router_text + QUICK_PLAN}
    for name, edits in EDITS.items():
        text = Path(name).read_text(encoding="utf-8")
        for old, new in edits:
            if text.count(old) != 1:
                raise SystemExit(f"Nothing changed. {name} differs near: {old.strip()!r}")
            text = text.replace(old, new)
        updated[Path(name)] = text

    for path, text in updated.items():
        path.write_text(text, encoding="utf-8")
    Path("tests/test_speed.py").write_text(TESTS, encoding="utf-8")
    print("Speed fix applied.")


if __name__ == "__main__":
    main()
