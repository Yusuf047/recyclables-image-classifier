import numpy as np
import pytest
from PIL import Image

from src import pipeline as p


@pytest.fixture
def images(tmp_path):
    rng = np.random.default_rng(0)
    for cls in p.CLASSES:
        (tmp_path / cls).mkdir()
        for i in range(12):
            Image.fromarray(rng.integers(0, 255, (40, 50, 3), dtype="uint8")).save(tmp_path / cls / f"{i}.png")
    return tmp_path


def test_repeat_images_are_dropped_even_when_saved_in_another_format(images):
    with Image.open(images / "metal" / "0.png") as im:
        im.save(images / "metal" / "copy.bmp")
    audit = p.audit_images(images)
    assert len(audit) == 85 and len(p.clean(audit)) == 84


def test_same_image_under_two_labels_is_an_error(images):
    with Image.open(images / "metal" / "0.png") as im:
        im.save(images / "paper" / "copy.png")
    with pytest.raises(ValueError, match="two labels"):
        p.clean(p.audit_images(images))


def test_corrupt_files_are_flagged(images):
    (images / "shoes" / "bad.jpg").write_bytes(b"not an image")
    assert (~p.audit_images(images)["readable"]).sum() == 1


def test_split_keeps_every_class_and_shares_nothing(images):
    parts = p.split(p.clean(p.audit_images(images)))
    assert sum(map(len, parts)) == 84
    assert all(set(d["label"]) == set(p.CLASSES) for d in parts)


def test_wrong_extension_still_loads(images):
    with Image.open(images / "paper" / "1.png") as im:
        im.save(images / "paper" / "disguised.jpg", format="PNG")
    x, y = p.load_pixels(p.audit_images(images).query("label == 'paper'"), size=(32, 32))
    assert x.shape == (13, 32, 32, 3) and set(y) == {p.CLASSES.index("paper")}


def test_selected_model_has_the_reported_size():
    assert p.build_cnn(**p.ARCHITECTURES["cnn3_depth"]).count_params() == 110_663
