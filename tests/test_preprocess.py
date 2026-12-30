import numpy as np
import pytest

from car.config import CONFIG_DIR, CameraConfig, load_config
from car.preprocess import preprocess

CAMERA = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")


def test_output_is_the_network_input_size() -> None:
    result = preprocess(np.zeros((240, 320, 3), dtype=np.uint8), CAMERA)
    assert result.shape == (66, 200, 3)
    assert result.dtype == np.uint8


def test_only_the_kept_rows_matter() -> None:
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    image[75:182] = (10, 20, 30)  # rows 75 to 181
    assert np.all(preprocess(image, CAMERA) == (10, 20, 30))


@pytest.mark.parametrize(
    "image", [np.zeros((66, 200, 3), dtype=np.uint8), np.zeros((240, 320, 3), dtype=np.float32)]
)
def test_wrong_images_are_rejected(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="expected uint8"):
        preprocess(image, CAMERA)
