"""Debug plots of FeatureAwareSFC2D: the block tour over the 2x2 blocks,
coloured by role (regular, crossing, branching), with the pixel curve on top.

Needs matplotlib, which is imported only when a plot is drawn.
"""

import os


def _occurrence_roles(linearization, linearization_plan):
    """Role of every entry of the block tour: regular, crossing or excursion."""
    occurrence_roles = ["regular"] * len(linearization)
    cursor = 0
    for segment in linearization_plan:
        segment_blocks = segment["blocks"]
        if segment["type"] != "regular" and segment_blocks:
            occurrence_roles[cursor] = "crossing"
            for offset in range(1, len(segment_blocks)):
                occurrence_roles[cursor + offset] = "excursion"
        cursor += len(segment_blocks)
    return occurrence_roles


def visualize_block_tour_segments(sfc, linearization, final_linearization=None, show=True, save_path=None,
                                  failure_reason=None, ax=None):
    """Plot the block tour of sfc (a FeatureAwareSFC2D) and, if given, the pixel
    curve. With ax, draw into it and return; otherwise make a figure, save it
    to save_path if given, and show or close it."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from matplotlib.lines import Line2D
    except Exception as exc:
        raise RuntimeError("matplotlib is required for debug visualization") from exc

    block_height = sfc.height // 2
    block_width = sfc.width // 2

    external_ax = ax is not None

    plan = sfc._build_linearization_plan(linearization)
    occurrence_roles = _occurrence_roles(linearization, plan)

    block_role_priority = {"regular": 0, "excursion": 1, "crossing": 2}
    block_role = {}
    for block, role in zip(linearization, occurrence_roles):
        existing = block_role.get(block)
        if existing is None or block_role_priority[role] > block_role_priority[existing]:
            block_role[block] = role

    role_colors = {
        "regular": "#D9D9D9",
        "crossing": "#F28322",
        "excursion": "#D92534",
    }

    if external_ax:
        fig = ax.figure
    else:
        fig_w = max(6, block_width * 0.35)
        fig_h = max(6, block_height * 0.35)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for i in range(block_height):
        for j in range(block_width):
            block = (i, j)
            role = block_role.get(block, "regular")
            color = role_colors[role]
            y = block_height - 1 - i
            rect = Rectangle((j, y), 1, 1, facecolor=color, edgecolor="black", linewidth=1, alpha=0.55)
            ax.add_patch(rect)

    centers_x = [block[1] + 0.5 for block in linearization]
    centers_y = [block_height - 1 - block[0] + 0.5 for block in linearization]
    if centers_x:
        ax.plot(centers_x, centers_y, color="black", linewidth=0.8, alpha=0.8, label="Original block tour")
        ax.scatter(centers_x, centers_y, c="black", s=6, alpha=0.85)
        ax.scatter([centers_x[0]], [centers_y[0]], c="#140b34", s=36, marker="o", edgecolors="black", linewidths=0.6)
        ax.scatter([centers_x[-1]], [centers_y[-1]], c="#F2E30F", s=36, marker="s", edgecolors="black", linewidths=0.6)

    if final_linearization:
        final_x = [((pixel[1] + 0.5) / 2.0) for pixel in final_linearization]
        final_y = [block_height - ((pixel[0] + 0.5) / 2.0) for pixel in final_linearization]
        ax.plot(final_x, final_y, color="#4A90E2", linewidth=1.4, alpha=1.0, label="Final linearization")

    legend_handles = [
        Rectangle((0, 0), 1, 1, facecolor=role_colors["regular"], edgecolor="black", alpha=0.55, label="Regular"),
        Rectangle((0, 0), 1, 1, facecolor=role_colors["crossing"], edgecolor="black", alpha=0.55, label="Crossing"),
        Rectangle((0, 0), 1, 1, facecolor=role_colors["excursion"], edgecolor="black", alpha=0.55, label="Branching"),
        Line2D([0], [0], color="black", linewidth=1.0, label="Super-pixel tour"),
        Line2D([0], [0], color="#4A90E2", linewidth=1.4, label="Final linearization"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0, 0))

    ax.set_xlim(0, block_width)
    ax.set_ylim(0, block_height)
    ax.set_aspect("equal")

    #remove ticks and labels for a cleaner look
    ax.set_xticks([])
    ax.set_yticks([])

    title = "2x2 Block Tour Debug View"
    if failure_reason:
        title = f"{title}\nFailure: {failure_reason}"
        ax.text(
            0.01,
            0.01,
            f"Failure: {failure_reason}",
            transform=ax.transAxes,
            fontsize=8,
            color="#B22222",
            bbox=dict(facecolor="white", edgecolor="#B22222", alpha=0.8),
            ha="left",
            va="bottom",
            wrap=True,
        )
    ax.set_title(title)

    if external_ax:
        return

    if save_path is not None:
        fig.savefig(save_path, dpi=400, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_partial_linearization_on_error(sfc, repeated_tour, debug_save_path=None, debug_show=True, failure_reason=None):
    """Plot the curve assembled before a failure, saved next to debug_save_path
    as <name>_conflict.<ext>. Never raises: the caller re-raises the failure."""
    partial_curve = getattr(sfc, "_partial_linearization", [])

    conflict_save_path = None
    if debug_save_path is not None:
        root, ext = os.path.splitext(debug_save_path)
        conflict_save_path = f"{root}_conflict{ext if ext else '.png'}"

    try:
        visualize_block_tour_segments(
            sfc,
            repeated_tour,
            final_linearization=partial_curve,
            show=debug_show,
            save_path=conflict_save_path,
            failure_reason=failure_reason,
        )
    except Exception:
        pass
