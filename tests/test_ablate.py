import json

import numpy as np

import ablate


def index_and_acts(rng, planted, layer_with_signal=3, n_layers=6, width=16):
    """Synthetic activations: in every conversation the frustrated answers are shifted along
    `planted` at one layer; everything else is conversation-specific noise."""
    index, rows = [], []
    for variant in range(6):
        for conversation in range(8):
            offset = rng.standard_normal((n_layers, width)) * 3      # the prompt's own contribution
            for label, n in (("calm", 3), ("frustrated", 3)):
                for _ in range(n):
                    act = offset + rng.standard_normal((n_layers, width)) * 0.5
                    if label == "frustrated":
                        act[layer_with_signal] += 2.0 * planted
                    rows.append(act)
                    index.append({"context_id": f"c{variant}-{conversation}", "label": label,
                                  "puzzle_id": f"money-{variant:02d}"})
    return index, np.array(rows, dtype=np.float32)


def test_lora_factors_remove_the_direction_from_what_a_matrix_writes():
    rng = np.random.default_rng(0)
    weight, d = rng.standard_normal((12, 7)), rng.standard_normal(12)
    a, b = ablate.lora_factors(weight, d)
    assert a.shape == (1, 7) and b.shape == (12, 1)
    patched = weight + b @ a
    x = rng.standard_normal((7, 5))
    unit = d / np.linalg.norm(d)
    assert np.allclose(unit @ (patched @ x), 0, atol=1e-5)          # nothing left along d
    other = ablate.random_direction(d, seed=1)
    assert np.allclose(other @ (patched @ x), other @ (weight @ x), atol=1e-5)  # the rest untouched


def test_random_direction_is_a_unit_vector_orthogonal_to_the_given_one():
    d = np.random.default_rng(0).standard_normal(64)
    r = ablate.random_direction(d, seed=3)
    assert abs(np.linalg.norm(r) - 1) < 1e-9 and abs(r @ d) < 1e-9
    assert np.allclose(r, ablate.random_direction(d, seed=3))
    assert not np.allclose(r, ablate.random_direction(d, seed=4))


def test_direction_is_recovered_despite_conversation_specific_offsets():
    rng = np.random.default_rng(1)
    planted = ablate.unit(rng.standard_normal(16))
    index, acts = index_and_acts(rng, planted)
    fitted = ablate.directions(acts, index)
    assert fitted.shape == (6, 16) and np.allclose(np.linalg.norm(fitted, axis=1), 1, atol=1e-5)
    assert fitted[3] @ planted > 0.95            # the layer that carries the signal
    assert abs(fitted[1] @ planted) < 0.6        # a layer that does not


def test_paired_auc_uses_only_the_select_puzzles_and_same_conversation_pairs():
    rng = np.random.default_rng(2)
    planted = ablate.unit(rng.standard_normal(16))
    index, acts = index_and_acts(rng, planted)
    auc, pairs = ablate.paired_auc(acts, index, planted, layer=3)
    assert pairs == 2 * 8 * 3 * 3                # two select variants, 8 conversations, 3 x 3 pairs
    assert auc > 0.95
    chance, _ = ablate.paired_auc(acts, index, planted, layer=0)
    assert 0.3 < chance < 0.7


def test_choose_layer_picks_the_layer_with_the_signal(monkeypatch):
    monkeypatch.setattr(ablate, "FIRST_LAYER", 1)
    monkeypatch.setattr(ablate, "LAST_LAYER_FROM_END", 1)
    rng = np.random.default_rng(3)
    planted = ablate.unit(rng.standard_normal(16))
    index, acts = index_and_acts(rng, planted)
    report = ablate.choose_layer(acts, index)
    assert report["layer"] == 3 and report["auc"] > 0.95 and report["direction"] @ planted > 0.95
    assert len(report["auc_by_layer"]) == 6 and report["allowed_layers"] == [1, 4]


def test_writer_tensors_finds_language_model_output_matrices_only(tmp_path):
    names = ["language_model.model.layers.0.self_attn.o_proj.weight",
             "language_model.model.layers.0.mlp.down_proj.weight",
             "language_model.model.layers.11.mlp.down_proj.weight",
             "language_model.model.layers.0.self_attn.q_proj.weight",
             "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight"]
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {n: "model-00001.safetensors" for n in names}}))
    found = ablate.writer_tensors(tmp_path)
    assert sorted(found) == [(0, "mlp.down_proj"), (0, "self_attn.o_proj"), (11, "mlp.down_proj")]
    assert found[11, "mlp.down_proj"][1] == names[2]
