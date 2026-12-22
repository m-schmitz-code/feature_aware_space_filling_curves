"""Explanation figure: how a feature-aware space-filling curve is built.

Panels:
  (a) the input image
  (b) super-pixels (2x2 blocks) and an illustrative two-level partitioning
  (c) the traversal order over the super-pixels
  (d) the full pixel-level linearization
  (e) the pixel colors in linearization order

Replicability stamp: with the default parameters this reproduces the
terrace example figure, as explanation_figure.png next to this script. It
runs in pure Python, so the C++ speedups do not need to be built. After
cloning, from the repository root:

    poetry install
    cd replicability_stamp
    poetry run python generate_explanation_figure.py

Other images and settings, e.g.:

    poetry run python generate_explanation_figure.py --image my.png --crop 0 0 0 0
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering

from feature_aware_space_filling_curves import FeatureAwareSFC2D


HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE = HERE / "tarrace_pixel.jpg"
DEFAULT_CROP = (0, 4, 2, 0)  # top, right, bottom, left: trims the default image's edges
DEFAULT_OUTPUT = HERE / "explanation_figure.png"


# ─────────────────────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────────────────────
def _configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Lato", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.titlepad": 8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.fontsize": 9,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "legend.handlelength": 1.4,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _hide_spines(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)


def _image_axes(ax, field, title) -> None:
    """Common frame for the panels drawn on the image grid."""
    height, width = field.shape[:2]
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    _hide_spines(ax)
    ax.set_title(title)


def _legend_below(ax, handles=None, labels=None, ncol=1) -> None:
    kwargs = {k: v for k, v in (("handles", handles), ("labels", labels)) if v is not None}
    ax.legend(**kwargs, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=ncol, frameon=True)


def _outlined(line_width: float, pad: float = 1.6):
    """Path effect: a black stroke behind a white line, so it stays visible
    over light and dark super-pixels."""
    return [patheffects.Stroke(linewidth=line_width + pad, foreground="black"),
            patheffects.Normal()]


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
def load_image(path: Path, crop=DEFAULT_CROP, size: int | None = None,
               grayscale: bool = False) -> np.ndarray:
    """Image as floats in [0, 1], shape (H, W) or (H, W, 3).

    size: resize to size x size (bicubic) before cropping; None keeps the
    native resolution. crop: pixels removed from (top, right, bottom, left).
    An odd last row or column is dropped, since the curve needs even sizes."""
    image = Image.open(path).convert("L" if grayscale else "RGB")
    if size is not None:
        image = image.resize((size, size), resample=Image.Resampling.BICUBIC)
    field = np.asarray(image) / 255.0

    top, right, bottom, left = crop
    field = field[top:field.shape[0] - bottom, left:field.shape[1] - right]
    height, width = field.shape[:2]
    field = field[:height - height % 2, :width - width % 2]
    if field.shape[0] < 2 or field.shape[1] < 2:
        raise ValueError(f"image too small after cropping: {field.shape[:2]}")
    return field


def _block_average(field):
    """Super-pixel colors: the mean over each 2x2 block."""
    height, width = field.shape[:2]
    return field.reshape(height // 2, 2, width // 2, 2, *field.shape[2:]).mean(axis=(1, 3))


def _show_field(ax, image, field):
    """Draw image (the field or its block average) stretched over the field's extent."""
    height, width = field.shape[:2]
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", extent=(0, width, height, 0), interpolation="nearest")
    else:
        ax.imshow(np.clip(image, 0.0, 1.0), extent=(0, width, height, 0), interpolation="nearest")


# ─────────────────────────────────────────────────────────────────────────────
# Panel (a): the input image
# ─────────────────────────────────────────────────────────────────────────────
def _draw_input_image_panel(ax, field):
    _show_field(ax, field, field)
    _image_axes(ax, field, "(a) Input image")


# ─────────────────────────────────────────────────────────────────────────────
# Panel (b): illustrative two-level partitioning
# ─────────────────────────────────────────────────────────────────────────────
def _connected_bisection(nodes, adjacency_list, node_to_row, features):
    """Split nodes into two spatially contiguous groups: Ward clustering
    restricted to the induced block adjacency, the same idea the
    linearization uses for its splits. Returns {node: 0 or 1}."""
    if len(nodes) < 2:
        return {node: 0 for node in nodes}

    local_index = {node: i for i, node in enumerate(nodes)}
    rows, cols = [], []
    for node in nodes:
        for neighbor in adjacency_list.get(node, []):
            if neighbor in local_index:
                rows.append(local_index[node])
                cols.append(local_index[neighbor])
    connectivity = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(nodes), len(nodes)))

    sub_features = features[[node_to_row[node] for node in nodes]]
    labels = AgglomerativeClustering(n_clusters=2, connectivity=connectivity).fit(sub_features).labels_
    return {node: int(label) for node, label in zip(nodes, labels)}


def _two_level_split(adjacency_list, features):
    """Bisect all blocks, then bisect each half again. Only illustrates the
    idea of recursive partitioning; the linearization's own recursion is
    not exposed. Returns {node: 0..1} and {node: 0..3}."""
    nodes = list(adjacency_list)
    node_to_row = {node: row for row, node in enumerate(nodes)}

    level1 = _connected_bisection(nodes, adjacency_list, node_to_row, features)
    level2 = {}
    for branch in (0, 1):
        branch_nodes = [node for node in nodes if level1[node] == branch]
        sub_labels = _connected_bisection(branch_nodes, adjacency_list, node_to_row, features)
        for node in branch_nodes:
            level2[node] = branch * 2 + sub_labels[node]
    return level1, level2


def _boundary_segments(labels, block_height, block_width):
    """Pixel-space line segments between blocks with different labels."""
    grid = np.zeros((block_height, block_width), dtype=int)
    for (i, j), label in labels.items():
        grid[i, j] = label

    segments = []
    for i in range(block_height):
        for j in range(block_width):
            if j + 1 < block_width and grid[i, j + 1] != grid[i, j]:
                x = (j + 1) * 2
                segments.append(((x, i * 2), (x, (i + 1) * 2)))
            if i + 1 < block_height and grid[i + 1, j] != grid[i, j]:
                y = (i + 1) * 2
                segments.append(((j * 2, y), ((j + 1) * 2, y)))
    return segments


def _draw_partitioning_panel(ax, field, adjacency_list, features):
    block_height, block_width = field.shape[0] // 2, field.shape[1] // 2
    level1, level2 = _two_level_split(adjacency_list, features)
    level1_segments = _boundary_segments(level1, block_height, block_width)
    level1_set = set(level1_segments)
    level2_segments = [seg for seg in _boundary_segments(level2, block_height, block_width)
                       if seg not in level1_set]

    _show_field(ax, _block_average(field), field)

    # Thick solid lines for the 1st split, thinner dashed ones for the 2nd.
    level1_lw, level2_lw = 3.0, 1.4
    lc2 = LineCollection(level2_segments, colors="white", linewidths=level2_lw,
                         linestyles="dashed", zorder=5)
    lc2.set_path_effects(_outlined(level2_lw))
    ax.add_collection(lc2)
    lc1 = LineCollection(level1_segments, colors="white", linewidths=level1_lw, zorder=6)
    lc1.set_path_effects(_outlined(level1_lw))
    ax.add_collection(lc1)

    _image_axes(ax, field, "(b) Super-pixels & partitioning")
    _legend_below(ax, [
        Line2D([0], [0], color="white", linewidth=level1_lw,
               path_effects=_outlined(level1_lw), label="1st partitioning level"),
        Line2D([0], [0], color="white", linewidth=level2_lw, linestyle="dashed",
               path_effects=_outlined(level2_lw), label="2nd partitioning level"),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Panel (c): traversal order over the super-pixels
# ─────────────────────────────────────────────────────────────────────────────
def _draw_superpixel_tour_panel(fig, ax, cax, field, block_tour):
    _show_field(ax, _block_average(field), field)

    xs = [(j + 0.5) * 2 for _, j in block_tour]
    ys = [(i + 0.5) * 2 for i, _ in block_tour]

    # A wide semi-transparent white track under the colour-graded path keeps
    # the traversal readable over the super-pixels.
    ax.plot(xs, ys, color="white", linewidth=7, alpha=0.6,
            solid_capstyle="projecting", solid_joinstyle="round", zorder=3)

    points = np.array([xs, ys]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap="inferno", norm=plt.Normalize(0, len(block_tour) - 1),
                        linewidths=2.5, zorder=4)
    lc.set_array(np.arange(len(block_tour) - 1))
    ax.add_collection(lc)

    cbar = fig.colorbar(lc, cax=cax, ticks=[0, len(block_tour) - 1])
    cbar.set_label("Traversal order", size=9)
    cbar.ax.tick_params(labelsize=7, length=2.5, width=0.6)
    cbar.outline.set_linewidth(0.6)

    ax.scatter([xs[0]], [ys[0]], c="#140b34", s=42, marker="o",
               edgecolors="black", linewidths=0.6, zorder=5, label="Start")
    ax.scatter([xs[-1]], [ys[-1]], c="#F2E30F", s=42, marker="s",
               edgecolors="black", linewidths=0.6, zorder=5, label="End")

    _image_axes(ax, field, "(c) Super-pixel traversal order")
    _legend_below(ax, ncol=2)


# ─────────────────────────────────────────────────────────────────────────────
# Panel (d): full pixel-level linearization
# ─────────────────────────────────────────────────────────────────────────────
def _draw_linearization_panel(ax, linearizer, block_tour, curve):
    linearizer.visualize_block_tour_segments(block_tour, final_linearization=curve, ax=ax)
    _hide_spines(ax)
    ax.set_title("(d) Full pixel-level linearization")

    legend = ax.get_legend()
    if legend is not None:
        labels = [text.get_text() for text in legend.get_texts()]
        _legend_below(ax, legend.legend_handles, labels, ncol=2)


# ─────────────────────────────────────────────────────────────────────────────
# Panel (e): pixel colors in linearization order
# ─────────────────────────────────────────────────────────────────────────────
def _draw_linearized_strip_panel(ax, field, curve):
    colors = np.asarray([field[i, j] for i, j in curve])
    if colors.ndim == 1:
        ax.imshow(colors[np.newaxis, :], cmap="gray", aspect="auto", interpolation="nearest")
    else:
        ax.imshow(np.clip(colors, 0.0, 1.0)[np.newaxis], aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    _hide_spines(ax)
    ax.set_title("(e) Linearized pixel colors")


# ─────────────────────────────────────────────────────────────────────────────
# Figure assembly
# ─────────────────────────────────────────────────────────────────────────────
def create_explanation_figure(field: np.ndarray, output_path: Path = DEFAULT_OUTPUT,
                              spatial_blend_weight: float = 0.2, show: bool = False,
                              use_cpp: bool = False) -> Path:
    _configure_style()

    linearizer = FeatureAwareSFC2D(field, spatial_blend_weight=spatial_blend_weight, use_cpp=use_cpp)
    stages = linearizer.linearization_stages()

    # Every axes is placed by hand, in inches, so the gaps between panels are
    # equal even though panel (c) carries a colorbar. The four image panels
    # share the field's aspect ratio, so they all get the same width.
    axes_height = 4.2
    panel_w = field.shape[1] / field.shape[0] * axes_height
    gap = 0.45
    colorbar_pad = 0.12
    colorbar_w = 0.18
    colorbar_label_room = 0.35  # the rotated colorbar label sticks out past colorbar_w
    left_margin = 0.15
    right_margin = 0.15
    top_margin = 0.95
    legend_room = 1.35  # below the top row, for each panel's legend
    row_gap = 0.02
    strip_height = 0.375
    bottom_margin = 0.55

    fig_width = (left_margin + panel_w * 4 + gap * 3
                 + colorbar_pad + colorbar_w + colorbar_label_room + right_margin)
    fig_height = top_margin + axes_height + legend_room + row_gap + strip_height + bottom_margin
    fig = plt.figure(figsize=(fig_width, fig_height))

    def add_axes(x, width, y, height):
        return fig.add_axes([x / fig_width, y / fig_height, width / fig_width, height / fig_height])

    row1_bottom = bottom_margin + strip_height + row_gap + legend_room
    x = left_margin
    ax_a = add_axes(x, panel_w, row1_bottom, axes_height)
    x += panel_w + gap
    ax_b = add_axes(x, panel_w, row1_bottom, axes_height)
    x += panel_w + gap
    ax_c = add_axes(x, panel_w, row1_bottom, axes_height)
    x += panel_w + colorbar_pad
    cax = add_axes(x, colorbar_w, row1_bottom, axes_height)
    x += colorbar_w + colorbar_label_room + gap
    ax_d = add_axes(x, panel_w, row1_bottom, axes_height)
    ax_e = add_axes(left_margin, x + panel_w - left_margin, bottom_margin, strip_height)

    _draw_input_image_panel(ax_a, field)
    _draw_partitioning_panel(ax_b, field, stages.adjacency_list, stages.features)
    _draw_superpixel_tour_panel(fig, ax_c, cax, field, stages.block_tour)
    _draw_linearization_panel(ax_d, linearizer, stages.block_tour, stages.curve)
    _draw_linearized_strip_panel(ax_e, field, stages.curve)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--crop", type=int, nargs=4, default=DEFAULT_CROP,
                        metavar=("TOP", "RIGHT", "BOTTOM", "LEFT"),
                        help="pixels to remove from each edge (default: %(default)s)")
    parser.add_argument("--size", type=int, default=None,
                        help="resize to SIZE x SIZE before cropping (default: native size)")
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--spatial-blend-weight", type=float, default=0.3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--use-cpp", action="store_true",
                        help="use the C++ speedups if built (same figure, faster)")
    args = parser.parse_args()

    field = load_image(args.image, crop=args.crop, size=args.size, grayscale=args.grayscale)
    out = create_explanation_figure(field, args.output, args.spatial_blend_weight, args.show,
                                    use_cpp=args.use_cpp)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
