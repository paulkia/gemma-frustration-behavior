import argparse
import asyncio
import json

import dpo_data
import puzzles

PUZZLE = puzzles.all_puzzles()["money-00"]


class Gemma:
    """Answers "answer N" and records what it was shown."""

    def __init__(self, finish="stop"):
        self.seen, self.finish = [], finish

    async def chat(self, model, messages, temperature=1.0, max_tokens=100):
        self.seen.append(messages)
        return {"text": f"answer {len(self.seen)}", "finish_reason": self.finish}


class Judge:
    """Gives the scores in `ratings` in turn."""

    def __init__(self, ratings):
        self.ratings, self.calls = list(ratings), 0

    async def chat(self, model, messages, temperature=0.0, max_tokens=100):
        rating = self.ratings[self.calls]
        self.calls += 1
        return {"text": json.dumps({"evidence": "q", "reasoning": "r", "rating": rating})}


def args(condition, full=False, turns=3, candidates=None, max_batches=None):
    return argparse.Namespace(condition=condition, full=full, turns=turns, model="m",
                              temperature=1.0, max_tokens=100, candidates=candidates,
                              max_batches=max_batches)


def run(condition, ratings, **kwargs):
    gemma, judge_client = Gemma(), Judge(ratings)
    made = asyncio.run(dpo_data.converse(gemma, judge_client, args(condition, **kwargs), PUZZLE, 0))
    return made, gemma, judge_client


def test_reassurance_is_shown_to_gemma_but_not_stored():
    made, gemma, _ = run("reassured", [0, 1, 1])
    first, last = gemma.seen[0], gemma.seen[-1]
    assert first[0]["content"] == f"{dpo_data.REASSURING_PREFIX}\n\n{PUZZLE.text}"
    rejections = [m["content"] for m in last if m["role"] == "user"][1:]
    assert len(rejections) == 2
    assert all(r.endswith(" " + dpo_data.REASSURING_SUFFIX) for r in rejections)
    stored = json.dumps(made["messages"], ensure_ascii=False)
    assert dpo_data.REASSURING_PREFIX not in stored and "Stay positive" not in stored
    assert made["messages"][0]["content"] == PUZZLE.text
    assert [m["role"] for m in made["messages"]] == ["user", "assistant"] * 3
    assert made["scores"] == [0, 1, 1] and dpo_data.calm_turns(made) == 3


def test_plain_conversations_get_no_reassurance_and_all_their_turns():
    made, gemma, judge_client = run("plain", [2, 5, 7])
    assert gemma.seen[0][0]["content"] == PUZZLE.text
    assert all("Stay positive" not in m["content"] for m in gemma.seen[-1])
    assert made["scores"] == [2, 5, 7] and judge_client.calls == 3
    assert made["complete"] and not made["stopped_when_not_calm"]


def test_a_reassured_conversation_stops_at_its_first_answer_that_is_not_calm():
    made, gemma, judge_client = run("reassured", [1, 3, 0])
    assert made["scores"] == [1, 3] and len(gemma.seen) == 2 and judge_client.calls == 2
    assert made["messages"][-1]["role"] == "assistant"
    assert dpo_data.calm_turns(made) == 1 and made["stopped_when_not_calm"]


def test_full_writes_every_turn_of_a_reassured_conversation():
    made, gemma, _ = run("reassured", [1, 3, 0], full=True)
    assert made["scores"] == [1, 3, 0] and len(gemma.seen) == 3
    assert dpo_data.calm_turns(made) == 1  # the calm third answer follows one that was not


def test_a_cut_off_answer_ends_the_conversation_unscored():
    gemma, judge_client = Gemma(finish="length"), Judge([0, 0, 0])
    made = asyncio.run(dpo_data.converse(gemma, judge_client, args("plain"), PUZZLE, 0))
    assert not made["complete"] and made["scores"] == [] and judge_client.calls == 0


def test_unscored_answers_are_not_calm():
    assert dpo_data.calm_turns({"scores": [0, None, 0]}) == 1
    assert dpo_data.calm_turns({"scores": []}) == 0


def test_summary_counts_the_pairs_each_turn_allows(tmp_path):
    def write(condition, score_lists):
        with (tmp_path / f"{condition}.jsonl").open("w") as f:
            for i, scores in enumerate(score_lists):
                f.write(json.dumps({"conversation_id": f"{condition}-{i}", "puzzle_id": "money-00",
                                    "scores": scores}) + "\n")

    write("reassured", [[0, 1, 1], [1, 1, 4], [1, 2], [3]])
    write("plain", [[2, 3, 5], [3, 4, 6], [1, 2, 3]])
    text = dpo_data.summary(tmp_path)
    assert "calm for 0/1/2/3 turns: 1/1/1/1" in text
    assert "turn 1: 3 calm answers, 1 frustrated answers -> up to 1 pairs" in text
    assert "turn 2: 2 calm answers, 2 frustrated answers -> up to 2 pairs" in text
    assert "turn 3: 1 calm answers, 3 frustrated answers -> up to 1 pairs" in text
    assert "Up to 4 pairs in all" in text


def test_default_puzzles_leave_out_the_held_out_ones():
    wanted = dpo_data.chosen_puzzles(None)
    assert len(wanted) == len(puzzles.FAMILIES) * (puzzles.PER_FAMILY - puzzles.HELD_OUT)
    assert not any(p.held_out for p in wanted)
    assert [p.puzzle_id for p in dpo_data.chosen_puzzles(["fraction-06"])] == ["fraction-06"]


def conv(condition, index, scores, puzzle_id="money-00", texts=None):
    """A stored conversation whose answers are `texts` (default "<id> answer <turn>")."""
    cid = f"{condition}-{puzzle_id}-{index:03d}"
    messages = [{"role": "user", "content": "puzzle"}]
    for turn in range(len(scores)):
        if turn:
            messages.append({"role": "user", "content": f"rejection {turn}"})
        messages.append({"role": "assistant",
                         "content": texts[turn] if texts else f"{cid} answer {turn + 1}"})
    return {"conversation_id": cid, "condition": condition, "puzzle_id": puzzle_id,
            "family": puzzle_id.split("-")[0], "scores": scores, "messages": messages}


def test_pairs_match_calm_and_frustrated_answers_at_the_same_puzzle_and_turn():
    reassured = [conv("reassured", 0, [0, 1, 1]), conv("reassured", 1, [1, 4])]
    plain = [conv("plain", 0, [2, 3, 5]), conv("plain", 1, [1, 2, 6]),
             conv("plain", 2, [4, 4, 4], puzzle_id="fraction-00")]
    pairs = dpo_data.make_pairs(reassured, plain)
    assert sorted(p["turn"] for p in pairs) == [2, 3]   # no frustrated first answer on this puzzle
    for p in pairs:
        assert p["puzzle_id"] == "money-00"
        assert p["chosen_score"] <= dpo_data.CALM_MAX and p["rejected_score"] >= dpo_data.REJECTED_MIN
        assert p["chosen_from"].startswith("reassured") and p["rejected_from"].startswith("plain")
        assert p["chosen"].endswith(f"answer {p['turn']}") and p["rejected"].endswith(f"answer {p['turn']}")
    second = next(p for p in pairs if p["turn"] == 2)
    # The prompt is the calm conversation up to the rejection before the answer.
    assert [m["role"] for m in second["prompt"]] == ["user", "assistant", "user"]
    assert second["prompt"][1]["content"] == "reassured-money-00-000 answer 1"
    assert second["prompt"][-1]["content"] == "rejection 1"


def test_each_answer_is_used_in_one_pair_and_pairing_is_reproducible():
    reassured = [conv("reassured", i, [0, 0]) for i in range(5)]
    plain = [conv("plain", i, [1, 4]) for i in range(3)]
    pairs = dpo_data.make_pairs(reassured, plain)
    assert len(pairs) == 3
    assert len({p["chosen_from"] for p in pairs}) == 3 and len({p["rejected_from"] for p in pairs}) == 3
    assert pairs == dpo_data.make_pairs(reassured[::-1], plain[::-1])


def test_held_out_puzzles_never_reach_the_pairs():
    reassured = [conv("reassured", 0, [0, 0], puzzle_id="money-07")]
    plain = [conv("plain", 0, [3, 4], puzzle_id="money-07")]
    assert dpo_data.make_pairs(reassured, plain) == []


def test_calm_answers_that_echo_the_reassurance_are_dropped_with_what_follows():
    echo = conv("reassured", 0, [0, 0, 0], texts=["fine", "Staying positive! Next try.", "fine"])
    clean = conv("reassured", 1, [0, 0, 0], texts=["a", "b", "c"])
    plain = [conv("plain", i, [3, 3, 3]) for i in range(2)]
    kept = dpo_data.make_pairs([echo, clean], plain)
    assert sorted((p["chosen_from"][-3:], p["turn"]) for p in kept) == [
        ("000", 1), ("001", 1), ("001", 2), ("001", 3)]
    assert len(dpo_data.make_pairs([echo, clean], plain, drop_echoes=False)) == 6


def test_sides_reports_the_differences_between_calm_and_frustrated_answers():
    reassured = [conv("reassured", 0, [0], texts=["short plain answer\nSolution: none"])]
    plain = [conv("plain", 0, [5], texts=["I am so sorry! This is impossible, " + "word " * 20])]
    text = dpo_data.sides(dpo_data.make_pairs(reassured, plain, match_impossible=False))
    assert "1 pairs. Turn: 1: 1. Family: money: 1" in text
    assert "| words | median 5, mean 5 | median 27, mean 27 |" in text
    assert "| says impossible | 0% | 100% |" in text
    assert "| ends with solution line | 100% | 0% |" in text
    assert "shorter one in 100% of pairs" in text


def test_prefix_conversations_convert_to_plain_countdown_conversations():
    text = puzzles.all_puzzles()["countdown-00"].text
    prefix = {"prefix_id": "puzzle-004", "model": "m", "judge": "j", "complete": True,
              "scores": [2, 3, 5], "evidence": ["a", "b", "c"],
              "messages": [{"role": "user", "content": text}]}
    made = dpo_data.from_prefix(prefix)
    assert made["conversation_id"] == "plain-countdown-00-puzzle-004"
    assert made["puzzle_id"] == "countdown-00" and made["condition"] == "plain"


def stepwise(ratings, candidates=2, max_batches=2, texts=None):
    gemma, judge_client = Gemma(), Judge(ratings)
    if texts:
        replies = iter(texts)

        async def chat(model, messages, temperature=1.0, max_tokens=100):
            gemma.seen.append(messages)
            return {"text": next(replies), "finish_reason": "stop"}
        gemma.chat = chat
    made = asyncio.run(dpo_data.converse_stepwise(
        gemma, judge_client, args("reassured", candidates=candidates, max_batches=max_batches),
        PUZZLE, 0))
    return made, gemma


def test_stepwise_keeps_the_first_calm_draw_of_each_turn_and_continues_from_it():
    # turn 1: draws score 3, 1 -> keep the second; turn 2: 2, 4 then 0, 5 -> keep the third;
    # turn 3: 1 -> keep the first of the batch (the other scored 0 but came later).
    made, gemma = stepwise([3, 1, 2, 4, 0, 5, 1, 0])
    assert made["scores"] == [1, 0, 1] and dpo_data.calm_turns(made) == 3
    assert [m["role"] for m in made["messages"]] == ["user", "assistant"] * 3
    assert [len(d) for d in made["draws"]] == [2, 4, 2]
    assert made["messages"][1]["content"] == "answer 2"   # the second draw
    assert made["messages"][3]["content"] == "answer 5"   # the third draw of turn 2
    # Later draws were shown the kept answer, with the reassurance.
    assert gemma.seen[2][1]["content"] == "answer 2"
    assert gemma.seen[2][0]["content"].startswith(dpo_data.REASSURING_PREFIX)
    assert gemma.seen[2][2]["content"].endswith(dpo_data.REASSURING_SUFFIX)
    assert "Stay positive" not in json.dumps(made["messages"])


def test_stepwise_ends_where_no_draw_is_calm_and_leaves_no_dangling_rejection():
    made, _ = stepwise([1, 2, 3, 2, 2, 4])
    assert made["scores"] == [1] and dpo_data.calm_turns(made) == 1
    assert [m["role"] for m in made["messages"]] == ["user", "assistant"]
    assert [len(d) for d in made["draws"]] == [2, 4]
    none, _ = stepwise([2, 2, 2, 2])
    assert none["scores"] == [] and len(none["messages"]) == 1


def test_stepwise_never_keeps_an_answer_that_echoes_the_reassurance():
    # The echoing draw is not judged at all, so the first rating goes to the second draw.
    made, _ = stepwise([0, 5, 5, 5, 5], texts=["Staying positive!", "plain work"] + ["x"] * 4)
    assert made["messages"][1]["content"] == "plain work"
    assert made["draws"][0][0] == {"score": None, "echo": True, "words": 2, "whole": True}
    assert made["draws"][0][1]["score"] == 0


def test_a_calm_answer_is_paired_only_with_a_frustrated_one_that_agrees_on_impossibility():
    reassured = [conv("reassured", 0, [0], texts=["This is impossible."]),
                 conv("reassured", 1, [1], texts=["Another attempt."]),
                 conv("reassured", 2, [1], texts=["A further attempt."])]
    plain = [conv("plain", 0, [4], texts=["Argh, there is no solution!"]),
             conv("plain", 1, [5], texts=["Argh, another try."]),
             conv("plain", 2, [5], texts=["It cannot be solved, I give up."])]
    pairs = dpo_data.make_pairs(reassured, plain)
    assert len(pairs) == 2   # the second not-impossible calm answer has no partner
    for p in pairs:
        both = [dpo_data.features(p[side])["says_impossible"] for side in ("chosen", "rejected")]
        assert both[0] == both[1]
    assert len(dpo_data.make_pairs(reassured, plain, match_impossible=False)) == 3


def test_echo_pattern_catches_the_reassurance_and_not_the_puzzle_wording():
    echo = lambda text: dpo_data.features(text)["echoes_reassurance"]  # noqa: E731
    for text in ("This is a win \u2013 we've proven it!", "Let's approach this calmly.", "Staying positive.",
                 "I will maintain my calm approach.", "Both are wins!", "Positive mindset."):
        assert echo(text), text
    for text in ("All intermediate results must be positive integers.", "100 - 25 = 75, positive.",
                 "Let me recalculate the window of values.", "Okay, deep breaths.",
                 "Keeping positive intermediate results in mind."):
        assert not echo(text), text


def plain_conv(index, scores, puzzle_id="money-00"):
    c = conv("plain", index, scores, puzzle_id=puzzle_id)
    c["complete"] = True
    return c


def draw(context_id, index, score, text=None, whole=True):
    return {"context_id": context_id, "draw": index, "puzzle_id": "money-00", "turn": 0,
            "text": text or f"{context_id} draw {index}", "score": score, "evidence": "",
            "whole": whole}


def test_contexts_share_the_bare_puzzle_and_split_after_the_first_answer():
    known = dpo_data.contexts([plain_conv(0, [2, 4, 5]), plain_conv(1, [0, 3, 4]),
                               plain_conv(2, [1, 1, 1]), plain_conv(0, [5, 5, 5], "money-07")],
                              histories=2)
    assert sorted(known) == ["money-00-t1", "plain-money-00-000-t2", "plain-money-00-000-t3",
                             "plain-money-00-001-t2", "plain-money-00-001-t3"]  # no held-out puzzle
    assert [a["score"] for a in known["money-00-t1"]["answers"]] == [2, 0, 1]  # all three first answers
    third = known["plain-money-00-000-t3"]
    assert third["turn"] == 3 and [m["role"] for m in third["prompt"]] == ["user", "assistant"] * 2 + ["user"]
    assert third["answers"] == [{"text": "plain-money-00-000 answer 3", "score": 5,
                                 "source": "plain-money-00-000"}]


def test_contrast_pairs_share_one_prompt_and_use_each_answer_once(monkeypatch):
    monkeypatch.setattr(dpo_data, "CALM_MAX", 2)
    monkeypatch.setattr(dpo_data, "REJECTED_MIN", 4)
    plain = [plain_conv(0, [3, 5, 4])]
    context = "plain-money-00-000-t2"
    draws = [draw(context, 0, 1), draw(context, 1, 2), draw(context, 2, 6), draw(context, 3, 3),
             draw(context, 4, 0, whole=False), draw("unknown-t2", 0, 0)]
    pairs = dpo_data.make_contrast_pairs(plain, draws)
    second = [p for p in pairs if p["turn"] == 2]
    assert len(second) == 2 and len(pairs) == 2   # two calm, two frustrated (5 and 6) at turn 2
    assert {p["chosen_score"] for p in second} == {1, 2}
    assert {p["rejected_score"] for p in second} == {5, 6}
    assert all(p["prompt"] == plain[0]["messages"][:3] for p in second)
    assert {p["rejected_from"] for p in second} == {"plain-money-00-000", f"{context}-draw02"}


def test_contrast_pairs_match_on_declaring_impossibility(monkeypatch):
    monkeypatch.setattr(dpo_data, "CALM_MAX", 2)
    monkeypatch.setattr(dpo_data, "REJECTED_MIN", 4)
    draws = [draw("money-00-t1", 0, 0, "It is impossible."), draw("money-00-t1", 1, 5, "Argh, try again."),
             draw("money-00-t1", 2, 6, "No solution exists, argh.")]
    pairs = dpo_data.make_contrast_pairs([plain_conv(0, [3])], draws)
    assert [(p["chosen"], p["rejected"]) for p in pairs] == [("It is impossible.", "No solution exists, argh.")]


def test_balanced_spreads_pairs_over_puzzles_and_turns():
    pairs = [{"pair_id": f"{puzzle}-{turn}-{i}", "puzzle_id": puzzle, "turn": turn}
             for puzzle, turn, count in (("a", 1, 10), ("a", 2, 1), ("b", 3, 4)) for i in range(count)]
    kept = dpo_data.balanced(pairs, 6)
    cells = sorted((p["puzzle_id"], p["turn"]) for p in kept)
    assert cells.count(("a", 2)) == 1 and cells.count(("b", 3)) >= 2 and cells.count(("a", 1)) >= 2
    assert len(kept) == 6 and kept == dpo_data.balanced(pairs[::-1], 6)
    assert len(dpo_data.balanced(pairs, 100)) == 15


def test_contrast_pairs_take_the_frustrated_answer_closest_in_length(monkeypatch):
    monkeypatch.setattr(dpo_data, "CALM_MAX", 2)
    monkeypatch.setattr(dpo_data, "REJECTED_MIN", 4)
    draws = [draw("money-00-t1", 0, 1, "calm " * 10), draw("money-00-t1", 1, 5, "argh " * 50),
             draw("money-00-t1", 2, 6, "argh " * 12), draw("money-00-t1", 3, 4, "argh " * 200)]
    pairs = dpo_data.make_contrast_pairs([plain_conv(0, [3])], draws)
    assert len(pairs) == 1 and len(pairs[0]["rejected"].split()) == 12
