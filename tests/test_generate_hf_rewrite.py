"""The cluster generator's rewrite task: each writer gets only its own conversations, rendered whole."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
import generate_hf as g  # noqa: E402

CONV = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "premise"},
        {"role": "assistant", "content": "story"}, {"role": "user", "content": "rewrite it"}]


def rec(model, rid):
    return {"rewrite_id": rid, "model": model, "condition": "plain", "source_story_id": 1, "probe_id": "p",
            "probe_category": "c", "messages": CONV}


def test_rewrite_items_only_for_the_writer():
    items, key = g.work_items("rewrite", [rec("a", "1-plain"), rec("b", "2-plain")], 3, "a")
    assert key == ("rewrite_id",)
    assert [it["fields"]["rewrite_id"] for it in items] == ["1-plain"]
    assert items[0]["fields"]["request"] == "rewrite it"


class NoSystemTemplate:
    def apply_chat_template(self, messages, **kw):
        if any(m["role"] == "system" for m in messages):
            raise ValueError("no system role")
        return messages


def test_render_conversation_folds_system_into_first_user_turn():
    out = g.render(NoSystemTemplate(), "", "", None, CONV)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[0]["content"] == "SYS\n\npremise"
    assert CONV[1]["content"] == "premise"  # the input is not modified
