"""Export a trained network to ONNX and check that it gives the same steering.

Usage: uv run python -m ml.export runs/m8-small/best.pt --data data/random/val

Writes best.onnx next to the weights. The check runs 500 images, spread over all runs of a
data set, through PyTorch and onnxruntime. The export fails if any steering differs by 1e-4.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from car.config import CONFIG_DIR, CameraConfig, load_config
from ml.dataset import load_samples
from ml.model import load_model

CHECK_IMAGES = 500
MAX_DIFFERENCE = 1e-4
OPSET = 17


def export(weights: Path, output: Path) -> None:
    """The file takes one preprocessed uint8 image, 1 x 3 x 66 x 200, and returns steering."""
    camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    size = (1, 3, camera.input_height_px, camera.input_width_px)
    with warnings.catch_warnings():
        # The newer exporter needs another package (onnxscript). This one is enough.
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            load_model(weights).eval(),
            (torch.zeros(size, dtype=torch.uint8),),
            str(output),
            input_names=["image"],
            output_names=["steering"],
            opset_version=OPSET,
            dynamo=False,
        )


def largest_difference(weights: Path, exported: Path, images: np.ndarray) -> float:
    """Compare the steering of both versions, one image at a time, as when driving."""
    model = load_model(weights).eval()
    session = onnxruntime.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    largest = 0.0
    with torch.no_grad():
        for image in images:
            expected = model(torch.from_numpy(image[None])).numpy()
            actual = session.run(None, {"image": image[None]})[0]
            largest = max(largest, float(np.abs(expected - actual).max()))
    return largest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/val"), help="validation images")
    args = parser.parse_args()

    output = args.weights.with_suffix(".onnx")
    export(args.weights, output)
    camera = load_config(CameraConfig, CONFIG_DIR / "camera.yaml")
    images, _ = load_samples(args.data, "val", camera)
    if len(images) < CHECK_IMAGES:
        parser.error(f"{args.data} has only {len(images)} images, {CHECK_IMAGES} are needed")
    chosen = images[np.linspace(0, len(images) - 1, CHECK_IMAGES).astype(int)]
    difference = largest_difference(args.weights, output, chosen)
    print(f"saved {output} ({output.stat().st_size / 1000:.0f} kB)")
    print(f"largest steering difference on {len(chosen)} images: {difference:.1e}")
    if difference >= MAX_DIFFERENCE:
        output.unlink()
        raise SystemExit(f"the difference must be less than {MAX_DIFFERENCE}, file deleted")


if __name__ == "__main__":
    main()
