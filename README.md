# Feature-Aware Space-Filling Curves

[Interactive Demo](https://m-schmitz-code.github.io/feature_aware_space_filling_curves/)

This repository contains the implementation of *Feature-Aware Space-Filling Curves* and *Feature-Aware Linearizations*.

Both methods turn spatial data into a one-dimensional ordering that keeps features together: connected regions of similar values occupy contiguous segments of the ordering.

| Method | Input | Property |
|---|---|---|
| **Feature-aware linearization (FAL)** | Any connected neighborhood graph with one feature vector per node | Every region of the hierarchy is one contiguous segment; jumps are possible |
| **Feature-aware space-filling curve (FA-SFC)** | 2D and 3D grids with even side lengths | No jumps: consecutive elements are always neighbors (including diagonals) |

The implementation is in Python, with optional C++ extensions that compute the same result faster.

![Explanation figure](replicability_stamp/explanation_figure.png)

## Requirements

- Python 3.12 or newer
- [Poetry](https://python-poetry.org/) 2.2 or newer
- Optional, for the C++ extensions: a C++17 compiler

All Python dependencies are installed by Poetry.

## Installation

```bash
git clone https://github.com/Marius1308/feature_aware_space_filling_curves.git
cd feature_aware_space_filling_curves
poetry install
```

This is all you need to run everything in Python.

To build the optional C++ extensions:

```bash
poetry run python scripts/build_cpp.py
```

To run the tests (the C++ tests are skipped if the extensions are not built):

```bash
poetry run pytest
```

## Usage

Run your scripts with `poetry run python your_script.py`.

### Feature-Aware Space-Filling Curves

`linearize()` returns the row-major index of every element, in curve order.

```python
import numpy as np
from feature_aware_space_filling_curves import FeatureAwareSFC2D, FeatureAwareSFC3D

# 2D: (height, width) or (height, width, channels)
image = np.random.rand(32, 48, 3)
order = FeatureAwareSFC2D(image).linearize()
sequence = image.reshape(-1, 3)[order]

# 3D: (height, width, depth), scalar values
volume = np.random.rand(16, 16, 16)
order = FeatureAwareSFC3D(volume).linearize()
sequence = volume.reshape(-1)[order]
```

- All side lengths must be even. Crop or resize the data first if they are not.
- `spatial_blend_weight` is the parameter α of the paper, between 0 (attributes only) and 1 (position only). The default is 0.2, as in the paper.
- Everything runs in Python by default. Pass `use_cpp=True` to use the C++ extensions; if they are not built, the curves fall back to Python.

### Feature-Aware Linearizations

`FeatureAwareLinearization` works on a graph, given as a dictionary from each node to its neighbors and an array with one feature vector per node, in the order of the dictionary. The graph must be connected and undirected, so list every edge in both directions. `linearize()` returns the nodes in order.

```python
import numpy as np
from feature_aware_space_filling_curves import FeatureAwareLinearization, Graph

height, width = 16, 16
field = np.random.rand(height, width)

# Grid graph: each element is connected to its axis-aligned neighbors
adjacency = {
    (r, c): [
        (r + dr, c + dc)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= r + dr < height and 0 <= c + dc < width
    ]
    for r in range(height)
    for c in range(width)
}
features = np.array([[field[node]] for node in adjacency])

order = FeatureAwareLinearization(Graph(adjacency, features)).linearize()
sequence = [field[node] for node in order]
```

- Features are used as given. Normalize them, and append weighted positions if you want the attribute-position blending of the paper.
- Pass `use_cpp=True` to use the C++ extension. Unlike the curves, this raises an error if it is not built.

## Replicability Stamp

We applied for the [Replicability Stamp](https://www.replicabilitystamp.org/).
To reproduce one of the figures of the paper, run this after the installation:

```bash
cd replicability_stamp
poetry run python generate_explanation_figure.py
```

This regenerates `replicability_stamp/explanation_figure.png` from the image `tarrace_pixel.jpg` in the same folder. It takes no parameters and does not need the C++ extensions. Add `--help` to see the options for other images and settings.

## Citation

The paper will appear in IEEE Transactions on Visualization and Computer Graphics (TVCG). The full reference will be added here on publication.

```bibtex
@article{schmitz_feature_aware_sfc,
  title   = {Feature-Aware Space-Filling Curves},
  author  = {Schmitz, Marius and Linsen, Lars},
  journal = {IEEE Transactions on Visualization and Computer Graphics},
  note    = {to appear}
}
```

## Licence

The source code in this repository is released under the [BSD 3-Clause License](./LICENCE)
