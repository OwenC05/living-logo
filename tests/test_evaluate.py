import torch

from nca.evaluate import STROKES, evaluate, stroke_mask
from nca.reference import random_model


def test_stroke_mask_cuts_a_capsule():
    m = stroke_mask(20, 20, (4.0, 10.0), (16.0, 10.0), 2.0)
    assert m.shape == (20, 20)
    assert m[10, 10] == 0  # on the line (indexing is [y, x])
    assert m[10, 4] == 0 and m[10, 15] == 0  # at both ends
    assert m[5, 10] == 1  # beside it
    assert m[10, 1] == 1 and m[10, 19] == 1  # beyond the round ends


def test_evaluate_reports_each_check():
    model = random_model(seed=0)
    target = torch.zeros(4, 24, 24)
    target[:, 8:16, 8:16] = 1.0
    frames = []
    result = evaluate(
        model, target, stability_steps=12, trials=2, grow_steps=4, scratch_marks=(0, 3, 6), frames=frames
    )
    assert result["target_alive"] == 64
    assert list(result["left_alone"]) == [12]
    assert set(result["scratches"]) == set(STROKES)
    for s in result["scratches"].values():
        assert list(s["after"]) == [0, 3, 6]
        assert all(len(r["loss"]) == 2 and len(r["alive"]) == 2 for r in s["after"].values())
        assert 0 <= s["runaway"] <= 2 and 0 <= s["worse_than_scratch"] <= 2
    assert [label for label, _ in frames][:3] == ["diagonal +0", "diagonal +3", "diagonal +6"]
    assert len(frames) == len(STROKES) * 3
