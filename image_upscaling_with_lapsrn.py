"""Upscale one picture 8 times with LapSRN.

Usage: python image_upscaling_with_lapsrn.py photo.jpg
Writes photo_upscaled_lapsrn.png next to the input.
"""
import sys
from pathlib import Path

import cv2
from cv2 import dnn_superres

if len(sys.argv) != 2:
    sys.exit("Usage: python image_upscaling_with_lapsrn.py <image file>")

image_path = Path(sys.argv[1])
image = cv2.imread(str(image_path))
if image is None:
    sys.exit(f"Could not read an image from {image_path}")

# Load the model and set its name and scale for the right pre- and post-processing
sr = dnn_superres.DnnSuperResImpl_create()
sr.readModel("LapSRN_x8.pb")
sr.setModel("lapsrn", 8)

result = sr.upsample(image)
out_path = image_path.with_name(f"{image_path.stem}_upscaled_lapsrn.png")
cv2.imwrite(str(out_path), result)
print(f"Saved {out_path}")
