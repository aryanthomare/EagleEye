import cv2
import numpy as np
import pytest

from eagleeye.detector import SAM3_WEIGHTS, Detection, Detector, Sam3Detector, YoloeDetector, base_pixel


def test_base_pixel():
    m = np.zeros((50, 60), bool)
    m[10:21, 30:41] = True
    assert base_pixel(m) == (35.0, 20.0)


def test_base_pixel_empty():
    assert base_pixel(np.zeros((5, 5), bool)) is None


@pytest.mark.slow
def test_yoloe_finds_person():
    from ultralytics.utils import ASSETS
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    det: Detector = YoloeDetector()
    det.set_prompts(["person"])
    out = det.detect(img)
    assert len(out) >= 1
    assert all(isinstance(d, Detection) for d in out)
    assert out[0].label == "person"
    assert out[0].mask.shape == img.shape[:2] and out[0].mask.dtype == bool
    assert 0 < out[0].score <= 1


@pytest.mark.slow
def test_yoloe_finds_the_same_in_several_pictures_at_once():
    from ultralytics.utils import ASSETS
    bus, zidane = (cv2.imread(str(ASSETS / f"{n}.jpg")) for n in ("bus", "zidane"))  # of different sizes
    det = YoloeDetector()
    det.set_prompts(["person"])
    pictures = [bus, np.zeros_like(bus), zidane, bus[:, ::-1].copy()]
    for one, many in zip([det.detect(p) for p in pictures], det.detect_many(pictures), strict=True):
        assert len(one) == len(many)
        for a, b in zip(one, many):
            assert np.allclose(a.box, b.box, atol=0.5) and a.mask.shape == b.mask.shape and b.mask.dtype == bool
            assert (a.mask & b.mask).sum() / (a.mask | b.mask).sum() > 0.999


@pytest.mark.slow
@pytest.mark.skipif(not SAM3_WEIGHTS.exists(), reason="sam3.pt is gated on Hugging Face; download it to the repo root")
def test_sam3_finds_person_and_bus():
    from ultralytics.utils import ASSETS
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    det: Detector = Sam3Detector()
    det.set_prompts(["person", "bus"])
    out = det.detect(img)
    assert {d.label for d in out} == {"person", "bus"}
    assert all(d.mask.shape == img.shape[:2] and d.mask.dtype == bool and 0.6 <= d.score <= 1 for d in out)
    det.set_prompts([])
    assert det.detect(img) == []
