import torch

from nca.hashmask import fire_mask
from nca.model import NCA, make_seed


def test_new_model_leaves_the_seed_alone():
    model = NCA()
    seed = make_seed(16, 16)
    out = model(seed)
    assert torch.equal(out, seed)  # the last layer starts at zero


def test_perception_filters():
    model = NCA()
    x = torch.zeros(1, 16, 5, 5)
    x[0, 2, 2, 3] = 8.0  # channel 2, one cell to the right of the centre
    y = model.perceive(x)
    # output channel 3*c + f; f = 0 identity, 1 Sobel x, 2 Sobel y
    assert y[0, 6, 2, 3] == 8.0  # identity
    assert y[0, 7, 2, 2] == 2.0  # Sobel x at the centre: +2/8 weight to the right
    assert y[0, 8, 2, 2] == 0.0  # no vertical gradient at the centre
    assert y[0, 8, 1, 3] == 2.0  # Sobel y one row above: the cell is below it


def test_cells_without_living_neighbours_are_cleared():
    torch.manual_seed(0)
    model = NCA()
    torch.nn.init.normal_(model.w2.weight, std=0.1)
    x = make_seed(16, 16)
    fire = torch.ones(1, 1, 16, 16)
    out = model(x, fire=fire)
    alive_before = torch.nn.functional.max_pool2d(x[:, 3:4], 3, 1, 1) > 0.1
    assert torch.all(out[:, :, ~alive_before[0, 0]] == 0)


def test_fire_mask_selects_updated_cells():
    torch.manual_seed(0)
    model = NCA()
    torch.nn.init.normal_(model.w2.weight, std=0.1)
    x = make_seed(16, 16)
    x[:, 3] = 1.0  # everything alive, so masking does not interfere
    fire = fire_mask(16, 16, step=0, seed=1, fire_rate=0.5)
    out = model(x, fire=fire)
    still = fire[0, 0] == 0
    assert torch.equal(out[0][:, still], x[0][:, still])
    assert not torch.equal(out[0][:, ~still], x[0][:, ~still])


def test_seed_position():
    x = make_seed(10, 12, position=(2, 7))
    assert x[0, 3:, 2, 7].eq(1).all()
    assert x[0, :3].eq(0).all()
    assert x.sum() == 13
