import numpy as np
import pytest

from face.studies.channel_exposure import panels, variants


def test_only_second_side_is_changed():
    clean = np.arange(20).reshape(2, 10, 1)
    result = panels(
        (clean, clean), (clean + 80, clean + 90), (clean[:, 5:] + 40, clean[:, 5:] + 50)
    )
    for name, offset in [("dark", 80), ("blur", 40)]:
        for i, out in enumerate(result[name]):
            np.testing.assert_array_equal(out[:, :5], clean[:, :5])
            np.testing.assert_array_equal(out[:, 5:], clean[:, 5:] + offset + i * 10)
    np.testing.assert_array_equal(result["both_dark"][0], clean + 80)


def test_transforms_preserve_pixel_order():
    pytest.importorskip("cv2")
    x = np.arange(20, dtype=np.uint8).reshape(2, 10, 1, 1, 1)
    pixels = np.broadcast_to(x, (2, 10, 112, 112, 3))
    dark, blur = variants(pixels)
    np.testing.assert_array_equal(blur.reshape(2, 5, 112, 112, 3), pixels[:, 5:])
    np.testing.assert_array_equal(dark, np.rint(0.55 * pixels))
    with pytest.raises(ValueError):
        variants(pixels[:, 5:])
