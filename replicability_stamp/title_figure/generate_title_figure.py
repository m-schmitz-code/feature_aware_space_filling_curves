"""Title figure for the replicability stamp: a feature-aware space-filling curve
drawn as a white path over the image it linearizes.

The image is the "Blobs" sample of the project page: four colored discs on a
dark blue background. The discs are scaled such that they fit into the circle
inscribed in the square, with a margin of background pixels, so they stay
visible when the figure is shown with rounded corners or cropped to a circle.

With the default parameters this writes title_figure.png (512 x 512) next to
this script. It runs in pure Python. After cloning, from the repository root:

    poetry install
    cd replicability_stamp/title_figure
    poetry run python generate_title_figure.py

Add --circle-preview to also write a copy cropped to a circle, for checking.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from feature_aware_space_filling_curves import FeatureAwareSFC2D


HERE = Path(__file__).resolve().parent

BACKGROUND = "#1d3b5a"
# Discs of the "Blobs" sample of the project page, as (x, y, radius, color) on a
# 256 x 256 canvas.
BLOBS = [
    (70, 80, 60, "#f2c14e"),
    (180, 150, 75, "#e4572e"),
    (90, 190, 45, "#76b041"),
    (200, 60, 35, "#f7f7f2"),
]


def hex_rgb(color):
    return np.array([int(color[k:k + 2], 16) for k in (1, 3, 5)], dtype=np.float32)


def blob_image(grid, margin):
    """Rasterize the discs on a grid x grid image by sampling each pixel center.

    The discs are scaled about the canvas center such that the outermost disc
    edge lies `margin` pixels inside the inscribed circle; the rest is
    background.
    """
    center = 128.0
    reach = max(np.hypot(x - center, y - center) + r for x, y, r, _ in BLOBS)
    scale = (grid / 2 - margin) / (grid / 2) * center / reach

    coords = (np.arange(grid) + 0.5) * 256.0 / grid
    xs, ys = np.meshgrid(coords, coords)
    image = np.broadcast_to(hex_rgb(BACKGROUND), (grid, grid, 3)).copy()
    for x, y, r, color in BLOBS:
        bx, by = center + (x - center) * scale, center + (y - center) * scale
        inside = np.hypot(xs - bx, ys - by) <= r * scale
        image[inside] = hex_rgb(color)
    return image


def render(image, order, size, line_width, supersample=4):
    """Draw the image with nearest-neighbor upscaling and the curve on top."""
    grid = image.shape[0]
    big = size * supersample
    canvas = Image.fromarray(image.astype(np.uint8)).resize((big, big), Image.NEAREST)

    cell = big / grid
    points = [((idx % grid + 0.5) * cell, (idx // grid + 0.5) * cell) for idx in order]
    width = round(line_width * supersample)
    outline = round(width + 2 * max(1.0, line_width * 0.35) * supersample)

    draw = ImageDraw.Draw(canvas)
    # A dark outline keeps the path visible on the light disc.
    for w, color in ((outline, (16, 24, 36)), (width, (255, 255, 255))):
        draw.line(points, fill=color, width=w, joint="curve")
        for px, py in (points[0], points[-1]):
            draw.ellipse([px - w / 2, py - w / 2, px + w / 2, py + w / 2], fill=color)
    return canvas.resize((size, size), Image.LANCZOS)


def circle_crop(image):
    size = image.size[0]
    mask = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, size * 4 - 1, size * 4 - 1], fill=255)
    out = image.convert("RGBA")
    out.putalpha(mask.resize((size, size), Image.LANCZOS))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", type=int, default=32,
                        help="pixels per side of the linearized image (even, default 32)")
    parser.add_argument("--size", type=int, default=512, help="output size in pixels (default 512)")
    parser.add_argument("--margin", type=float, default=1.0,
                        help="background pixels between the discs and the inscribed circle (default 1)")
    parser.add_argument("--line-width", type=float, default=None,
                        help="width of the path in output pixels (default: 24%% of a cell)")
    parser.add_argument("--spatial-blend-weight", type=float, default=0.2)
    parser.add_argument("--use-cpp", action="store_true", help="use the C++ extensions if built")
    parser.add_argument("--output", type=Path, default=HERE / "title_figure.png")
    parser.add_argument("--circle-preview", action="store_true",
                        help="also write a copy cropped to a circle, next to the output")
    args = parser.parse_args()
    if args.grid % 2:
        parser.error("--grid must be even")

    image = blob_image(args.grid, args.margin)
    order = FeatureAwareSFC2D(image / 255.0, spatial_blend_weight=args.spatial_blend_weight,
                              use_cpp=args.use_cpp).linearize()
    line_width = args.line_width if args.line_width is not None else 0.24 * args.size / args.grid

    figure = render(image, order, args.size, line_width)
    figure.save(args.output)
    print(f"wrote {args.output}")
    if args.circle_preview:
        preview = args.output.with_name(args.output.stem + "_circle.png")
        circle_crop(figure).save(preview)
        print(f"wrote {preview}")


if __name__ == "__main__":
    main()
