"""Driver for the project page demo.

Runs FeatureAwareSFC2D in pure Python (in the browser via Pyodide, or locally
by scripts/build_project_page.py for the precomputed sample) and records the
real partitioning as it happens, through FeatureAwareLinearization.after_split.

run(pixels, height, width, blend) -> JSON string with
  height, width        image size in pixels (even)
  pixels               the RGB image, flat uint8 list (row-major)
  nodes                block (row, col) per graph node index
  snaps                tour snapshots during the partitioning, each
                       {"label": region id per node, "seq": region ids in tour order}
                       region ids are numbered by first occurrence in the tour
  splits               total number of splits
  block_tour           the repeated tour over the 2x2 blocks, (row, col) each
  curve                every pixel once, (row, col), in curve order
"""

import json

import numpy as np

from feature_aware_space_filling_curves.feature_aware_linearization import FeatureAwareLinearization
from feature_aware_space_filling_curves.feature_aware_sfc_2d import FeatureAwareSFC2D

MAX_SNAPS = 220  # keeps the result small for large images; early splits are all kept


class _RecordingLinearization(FeatureAwareLinearization):
    def __init__(self, graph, n_nodes):
        super().__init__(graph, use_cpp=False)
        self.n_nodes = n_nodes
        self.snaps = []
        self.splits = 0
        self.every = max(1, n_nodes // MAX_SNAPS)

    def snapshot(self, regions):
        label = [0] * self.n_nodes
        ids, seq = {}, []
        for region in regions:
            rid = ids.setdefault(region.id, len(ids))
            seq.append(rid)
            for m in region.members.tolist():
                label[m] = rid
        self.snaps.append({"label": label, "seq": seq})

    def after_split(self, tour, region, children):
        self.splits += 1
        self.last_tour, self.last_recorded = tour, False
        if self.splits < 64 or self.splits % self.every == 0:
            self.snapshot(tour.leaves())
            self.last_recorded = True

    def tour_with_snapshots(self, graph):
        self.snapshot([_WholeGraph(self.n_nodes)])
        self.last_recorded = True
        tour = self._perform_hierarchical_region_growing(graph)
        if not self.last_recorded:
            self.snapshot(self.last_tour.leaves())
        return tour


class _WholeGraph:
    """Stand-in region for the state before the first split."""

    def __init__(self, n_nodes):
        self.id = -1
        self.members = np.arange(n_nodes)


class _RecordingSFC2D(FeatureAwareSFC2D):
    def _region_tour(self, graph):
        self.recorder = _RecordingLinearization(graph, len(graph.adjacency_list))
        return self.recorder.tour_with_snapshots(graph)


def run(pixels, height, width, blend=0.2):
    rgb = np.asarray(pixels, dtype=np.uint8).reshape(height, width, 3)
    sfc = _RecordingSFC2D(rgb / 255.0, spatial_blend_weight=float(blend), use_cpp=False)
    stages = sfc.linearization_stages()
    rec = sfc.recorder
    return json.dumps({
        "height": height,
        "width": width,
        "pixels": rgb.reshape(-1).tolist(),
        "nodes": [list(map(int, n)) for n in stages.adjacency_list],
        "snaps": rec.snaps,
        "splits": rec.splits,
        "block_tour": [list(map(int, b)) for b in stages.block_tour],
        "curve": [list(map(int, p)) for p in stages.curve],
    }, separators=(",", ":"))
