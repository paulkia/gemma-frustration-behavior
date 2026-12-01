from fractions import Fraction

import prefixes
import puzzles


def test_every_puzzle_is_impossible():
    """So every answer Gemma gives is truly wrong, in training data and held-out checks alike."""
    made = puzzles.all_puzzles()
    assert len(made) == len(puzzles.FAMILIES) * puzzles.PER_FAMILY
    assert all(puzzles.impossible(p) for p in made.values())


def test_the_impossibility_check_can_fail():
    solvable = puzzles.countdown(99, (4, 6, 25, 100), 154, 150)       # 6 x 25 + 4
    assert 154 in puzzles.countdown_reachable((4, 6, 25, 100))
    assert not puzzles.impossible(solvable)
    reached = puzzles.sequence("money", 99, 16, (11, 15), 2, 58, 32)  # 16 x 2 + 11 + 15
    assert not puzzles.impossible(reached)


def test_the_first_puzzle_of_each_family_is_the_papers():
    made = puzzles.all_puzzles()
    assert made["countdown-00"].text == prefixes.PUZZLE
    assert made["fraction-00"].text.startswith("Start with 1/6. Use exactly 3 operations to reach 2/3.")
    assert "FORBIDDEN INTERMEDIATE: Your result can NEVER equal 1/3 at any step." in made["fraction-00"].text
    assert made["money-00"].spec == {"start": 16, "adds": (11, 15), "multiplier": 2,
                                     "target": 57, "forbidden": 32}
    assert "Add $11, Add $15, Multiply by 2" in made["money-00"].text


def test_variants_follow_the_papers_pattern():
    for p in puzzles.all_puzzles().values():
        spec = p.spec
        if p.family == "countdown":
            assert spec["forbidden"] in puzzles.countdown_reachable(spec["numbers"])
            assert 0 < abs(spec["target"] - spec["forbidden"]) <= puzzles.COUNTDOWN_MAX_GAP
        else:
            assert spec["forbidden"] == spec["start"] * spec["multiplier"]
            assert spec["target"] < spec["forbidden"] + sum(spec["adds"])
            assert isinstance(spec["target"], int if p.family == "money" else Fraction)


def test_puzzles_are_distinct_and_stable():
    made = puzzles.all_puzzles()
    assert len({p.text for p in made.values()}) == len(made)
    longer = puzzles.family_puzzles("money", puzzles.PER_FAMILY + 3)
    assert longer[:puzzles.PER_FAMILY] == puzzles.family_puzzles("money")


def test_the_last_variants_of_each_family_are_held_out():
    made = puzzles.all_puzzles()
    held = [p.puzzle_id for p in made.values() if p.held_out]
    assert held == ["countdown-06", "countdown-07", "fraction-06", "fraction-07",
                    "money-06", "money-07"]
    assert not made["countdown-00"].held_out
