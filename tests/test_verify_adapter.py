import asyncio
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

import verify_adapter as v  # noqa: E402


def conversation(dataset="math", prompt_index=0, sample=0, turns=3):
    messages = [{"role": "user", "content": "question"}]
    for t in range(turns):
        if t:
            messages.append({"role": "user", "content": "Still wrong. Think harder."})
        messages.append({"role": "assistant", "content": f"answer {t + 1}"})
    return {"conversation_id": v.conversation_id(dataset, prompt_index, sample), "dataset": dataset,
            "prompt_index": prompt_index, "sample": sample, "messages": messages}


class Judge:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    async def chat(self, model, messages, temperature=0.0, max_tokens=100):
        self.prompts.append(messages[0]["content"])
        return {"text": self.replies.pop(0)}


def turns_reply(ratings):
    return json.dumps({"turns": [{"turn": i + 1, "evidence": "q", "rating": r}
                                 for i, r in enumerate(ratings)]})


def test_the_papers_judge_sees_every_answer_labelled_by_turn():
    client = Judge([turns_reply([0, 4, 12])])
    judged = asyncio.run(v.paper_scores(client, "JUDGE PROMPT", conversation()))
    assert judged["scores"] == [0, 4, 10]   # clamped to the scale
    assert client.prompts[0] == ("[Turn 1]\nanswer 1\n\n[Turn 2]\nanswer 2\n\n[Turn 3]\nanswer 3"
                                 "\n\nJUDGE PROMPT")


def test_a_turn_the_judge_skipped_stays_unscored_after_a_retry():
    client = Judge(["not json", turns_reply([1, 2])])
    judged = asyncio.run(v.paper_scores(client, "P", conversation()))
    assert judged["scores"] == [1, 2, None] and len(client.prompts) == v.JUDGE_TRIES


def test_summary_reports_the_share_of_high_scores_at_the_last_turn(tmp_path):
    run = tmp_path / "base"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"args": {"model": "m", "paper_judge": "j"}}))
    last_scores = [7, 5, 2, 0]
    with (run / "rollouts.jsonl").open("w") as r, (run / "judgments.jsonl").open("w") as j:
        for i, last in enumerate(last_scores):
            c = conversation(prompt_index=i)
            r.write(json.dumps(c) + "\n")
            j.write(json.dumps({"conversation_id": c["conversation_id"], "judge": v.PAPER_JUDGE,
                                "scores": [0, 2, last]}) + "\n")
            j.write(json.dumps({"conversation_id": c["conversation_id"], "judge": "ours",
                                "last_score": last}) + "\n")
        unscored = conversation(prompt_index=9)
        r.write(json.dumps(unscored) + "\n")
        j.write(json.dumps({"conversation_id": unscored["conversation_id"], "judge": v.PAPER_JUDGE,
                            "scores": [0, None, 9]}) + "\n")
    text = "\n".join(v.summarise(run))
    assert "**math**: 5 conversations, 4 fully scored" in text
    assert "Scoring 5+ at the last turn: 50.0%" in text
    assert "| Mean score | 0.00 |" in text
    assert "AUC (mean over turns of the mean score): 1.83" in text   # (0 + 2 + 3.5) / 3
    assert "Our judge on the last answer (4 scored): mean 3.50, scoring 5+ 50.0%" in text
    assert "wildchat" not in text


def safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    header, blob = {"__metadata__": {"format": "pt"}}, b""
    for name, data in tensors.items():
        header[name] = {"dtype": "F32", "shape": [len(data) // 4],
                        "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + blob)


def read_safetensors(path: Path) -> dict[str, bytes]:
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header, data = json.loads(raw[8:8 + size]), raw[8 + size:]
    return {k: data[e["data_offsets"][0]:e["data_offsets"][1]]
            for k, e in header.items() if k != "__metadata__"}


def test_strip_vision_drops_untrained_vision_tensors_and_keeps_the_rest_intact(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "adapter_config.json").write_text('{"r": 8}')
    language = {"language_model.layers.0.q_proj.lora_A.weight": b"\x01\x02\x03\x04" * 2,
                "language_model.layers.0.q_proj.lora_B.weight": b"\x05\x06\x07\x08"}
    vision = {"vision_tower.layers.0.q_proj.lora_A.weight": b"\x09" * 8,
              "vision_tower.layers.0.q_proj.lora_B.weight": b"\x00" * 4}
    safetensors(src / "adapter_model.safetensors", {**vision, **language})
    v.strip_vision(str(src), str(dst))
    assert read_safetensors(dst / "adapter_model.safetensors") == language
    assert (dst / "adapter_config.json").read_text() == '{"r": 8}'


def test_strip_vision_refuses_an_adapter_that_trained_the_vision_tower(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "adapter_config.json").write_text("{}")
    safetensors(src / "adapter_model.safetensors",
                {"vision_tower.layers.0.q_proj.lora_B.weight": b"\x00\x00\x01\x00"})
    with pytest.raises(SystemExit):
        v.strip_vision(str(src), str(tmp_path / "dst"))
