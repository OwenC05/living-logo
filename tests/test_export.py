import json

import numpy as np
import torch

from nca.export import _unb64, load_document, model_from_document, weights_document
from nca.hashmask import fire_mask
from nca.model import make_seed
from nca.reference import random_model


def test_round_trip_reproduces_the_model():
    model = random_model(seed=3)
    doc = json.loads(json.dumps(weights_document(model, (24, 24), (12, 12))))
    again = model_from_document(doc)
    x = make_seed(24, 24)
    a, b = x.clone(), x.clone()
    with torch.no_grad():
        for t in range(10):
            fire = fire_mask(24, 24, t, 0, 0.5)
            a, b = model(a, fire=fire), again(b, fire=fire)
    assert torch.equal(a, b)


def test_load_document_reads_a_written_file(tmp_path):
    model = random_model(seed=6)
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(weights_document(model, (24, 24), (12, 12))), encoding="utf-8", newline="\n"
    )
    again = model_from_document(load_document(path)).state_dict()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, again[name]), name


def test_browser_layout_computes_the_same_update():
    """Evaluate one cell's update from the exported arrays the way the shader does."""
    model = random_model(seed=4)
    doc = weights_document(model, (8, 8), (4, 4))
    c, h = doc["channels"], doc["hidden"]
    w1 = _unb64(doc["w1"], (h, 3 * c))
    b1 = _unb64(doc["b1"], (h,))
    w2 = _unb64(doc["w2"], (c, h))

    torch.manual_seed(5)
    x = torch.rand(1, c, 8, 8)
    with torch.no_grad():
        per = model.perceive(x)[0, :, 4, 4].numpy()  # PyTorch order: 3*channel + filter
        dx_torch = model.w2(torch.relu(model.w1(model.perceive(x))))[0, :, 4, 4].numpy()
    browser_p = np.array([per[3 * ch + f] for f in range(3) for ch in range(c)])  # filter*C + channel
    dx_browser = w2 @ np.maximum(w1 @ browser_p + b1, 0.0)
    np.testing.assert_allclose(dx_browser, dx_torch, rtol=1e-5, atol=1e-6)
