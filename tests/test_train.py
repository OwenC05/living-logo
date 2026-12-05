import torch

from nca.train import damage_mask


def test_damage_masks():
    torch.manual_seed(0)
    for shape in ("circle", "stroke", "mixed"):
        m = damage_mask(32, 72, 72, torch.device("cpu"), shape)
        assert m.shape == (32, 1, 72, 72)
        assert set(m.unique().tolist()) <= {0.0, 1.0}
        holes = (m == 0).flatten(1).sum(1)
        assert bool((holes > 0).all()), f"{shape}: every sample gets a wound"
        assert bool((holes < 72 * 72 / 2).all()), f"{shape}: wounds stay partial"


def test_strokes_are_long_and_thin():
    torch.manual_seed(1)
    m = damage_mask(64, 72, 72, torch.device("cpu"), "stroke")
    wounds = m[:, 0] == 0
    rows = wounds.any(dim=2).sum(1).float()
    cols = wounds.any(dim=1).sum(1).float()
    area = wounds.flatten(1).sum(1).float()
    # A stroke covers much less than its bounding box, unlike a disc (~79%).
    fill = area / (rows * cols)
    assert float(fill.median()) < 0.6
