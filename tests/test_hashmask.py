import torch

from nca.hashmask import fire_mask, fire_threshold, lowbias32, lowbias32_int

SAMPLES = [0, 1, 2, 3, 255, 65535, 65536, 12345678, 0x7FFFFFFF, 0x80000000, 0xDEADBEEF, 0xFFFFFFFF]


def test_tensor_hash_matches_int_hash():
    xs = torch.tensor(SAMPLES, dtype=torch.int64)
    assert lowbias32(xs).tolist() == [lowbias32_int(x) for x in SAMPLES]


def test_tensor_hash_matches_on_a_dense_range():
    xs = torch.arange(0, 1 << 20, 97, dtype=torch.int64)
    got = lowbias32(xs).tolist()
    assert got == [lowbias32_int(int(x)) for x in xs]


def test_known_value():
    # lowbias32(1) computed by hand from the published constants
    x = 1
    x ^= x >> 16
    x = (x * 0x7FEB352D) % 2**32
    x ^= x >> 15
    x = (x * 0x846CA68B) % 2**32
    x ^= x >> 16
    assert lowbias32_int(1) == x


def test_mask_is_deterministic_and_about_half():
    a = fire_mask(72, 72, step=5, seed=3, fire_rate=0.5)
    b = fire_mask(72, 72, step=5, seed=3, fire_rate=0.5)
    c = fire_mask(72, 72, step=6, seed=3, fire_rate=0.5)
    assert a.shape == (1, 1, 72, 72)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert 0.45 < float(a.mean()) < 0.55


def test_threshold_extremes():
    assert fire_mask(8, 8, 0, 0, 0.0).sum() == 0
    assert fire_mask(8, 8, 0, 0, 1.0).sum() == 64
    assert fire_threshold(0.5) == 1 << 23
