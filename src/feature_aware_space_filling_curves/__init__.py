"""Feature-aware space-filling curves.

Modules:
  feature_aware_linearization  graph linearization by hierarchical region growing
  feature_aware_sfc_2d         no-jump space-filling curve over 2D images
  feature_aware_sfc_3d         no-jump space-filling curve over 3D volumes
  hamilton_paths               jump-free paths through excursion branches (2D and 3D)

Optional C++ speedups (build with ``python scripts/build_cpp.py``):
  feature_aware_linearization_cpp, feature_aware_sfc_cpp
"""

from .feature_aware_linearization import FeatureAwareLinearization, Graph
from .feature_aware_sfc_2d import FeatureAwareSFC2D, LinearizationStages
from .feature_aware_sfc_3d import FeatureAwareSFC3D

__all__ = ["FeatureAwareLinearization", "Graph", "FeatureAwareSFC2D", "LinearizationStages", "FeatureAwareSFC3D"]
