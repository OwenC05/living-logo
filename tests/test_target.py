import numpy as np
from PIL import Image

from nca.target import make_target, render_text_large


def test_text_target_shape_and_premultiplied():
    t = make_target(text="OC", size=40, pad=16)
    assert t.shape == (4, 72, 72)
    assert t.dtype == np.float32
    assert t[3].max() > 0.99  # solid ink somewhere
    assert np.all(t[:3] <= t[3:4] + 1e-6)  # colour never exceeds alpha
    assert t[:, :16].max() == 0 and t[:, -16:].max() == 0  # padding stays empty


def test_image_target(tmp_path):
    img = Image.new("RGBA", (100, 50), (0, 0, 0, 0))
    img.paste((255, 0, 0, 255), (10, 10, 90, 40))
    path = tmp_path / "logo.png"
    img.save(path)
    t = make_target(image=path, size=40, pad=4)
    assert t.shape == (4, 48, 48)
    red = t[0][t[3] > 0.99]
    assert red.size > 0 and np.allclose(red, 1.0, atol=1e-2)


def test_saved_text_target_is_identical(tmp_path):
    """--image on a PNG from python -m nca.target trains on exactly the --text target."""
    path = tmp_path / "oc.png"
    render_text_large("OC", 40).save(path)
    assert np.array_equal(make_target(image=path), make_target(text="OC"))
