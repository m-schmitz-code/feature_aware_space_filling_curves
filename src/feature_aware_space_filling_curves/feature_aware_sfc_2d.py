from typing import NamedTuple

import numpy as np

from .feature_aware_linearization import FeatureAwareLinearization, Graph, cpp_available
from .hamilton_paths import (
    hamiltonian_paths,
    king_adjacent,
    kruskal_spanning_tree,
    merge_block_cycles_2d,
    tour_tree_edges,
    walk_cell_graph_2d,
)
from .sfc_2d_tables import (
    crossing_excursion_insert_positions,
    linearization_crossing,
    linearization_regular,
)
from .sfc_cpp_tables import encode_tables_2d
from . import sfc_2d_plot

try:
    # Compiled curve assembly (feature_aware_sfc_cpp.cpp, built by scripts/build_cpp.py).
    from . import feature_aware_sfc_cpp as _feature_aware_sfc_cpp
except ImportError:
    _feature_aware_sfc_cpp = None


# Block neighbour order for the branch spanning tree: up, down, left, right.
BLOCK_DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class LinearizationStages(NamedTuple):
    """Intermediate results of FeatureAwareSFC2D.linearization_stages()."""
    adjacency_list: dict   # 2x2 block (row, col) -> neighbouring blocks
    features: np.ndarray   # one feature row per block, in adjacency_list order
    block_tour: list       # repeated tour over the blocks, (row, col) each
    curve: list            # every pixel once, (row, col), in curve order


class FeatureAwareSFC2D():
    """use_cpp: assemble the pixel curve with the compiled feature_aware_sfc_cpp module
    (same curve as _assemble_curve); falls back to Python if it is not built.
    Debug visualization always uses the Python assembly."""

    def __init__(self, image_2d, spatial_blend_weight=0.2, use_cpp=False):
        image = np.asarray(image_2d, dtype=np.float32)
        if image.ndim not in (2, 3):
            raise ValueError(f"FeatureAwareSFC2D expects 2D or 3D input, got shape={image.shape}")
        self.image_2d = image

        self.height, self.width = self.image_2d.shape[:2]
        self.spatial_blend_weight = spatial_blend_weight
        self.use_cpp = bool(use_cpp)

    def _check_even(self):
        if self.height % 2 != 0 or self.width % 2 != 0:
            raise ValueError("FeatureAwareSFC2D requires even image dimensions.")

    def linearization_stages(self):
        """Run the linearization and return every stage, for inspection and
        figures: the block graph, the repeated block tour and the pixel curve
        as (row, col) tuples. Same curve as linearize(); always assembled in
        Python. Pass block_tour and curve to visualize_block_tour_segments."""
        self._check_even()
        adjacency_list, features = self._create_graph()
        block_tour = self._region_tour(Graph(adjacency_list, features))
        curve = self._assemble_curve(block_tour)
        return LinearizationStages(adjacency_list, features, block_tour, curve)

    def linearize(self, debug_visualization=False, debug_save_path=None, debug_show=False):
        self._check_even()

        adjacency_list, features = self._create_graph()
        graph = Graph(adjacency_list, features)

        repeated_tour = self._region_tour(graph)

        if self.use_cpp and _feature_aware_sfc_cpp is not None and not debug_visualization:
            curve = self._assemble_curve_cpp(repeated_tour)
            if curve is not None:
                return curve

        try:
            curve = self._assemble_curve(repeated_tour)
        except ValueError as exc:
            sfc_2d_plot.plot_partial_linearization_on_error(
                self,
                repeated_tour=repeated_tour,
                debug_save_path=debug_save_path,
                debug_show=debug_show,
                failure_reason=str(exc),
            )
            raise

        if debug_visualization:
            self.visualize_block_tour_segments(
                repeated_tour,
                final_linearization=curve,
                show=debug_show,
                save_path=debug_save_path,
            )

        linear_indices = [pos[0] * self.width + pos[1] for pos in curve]
        return np.asarray(linear_indices, dtype=np.int64)

    def _region_tour(self, graph):
        """Repeated region tour over the block graph (subclasses may swap the
        region-growing algorithm). Uses the compiled core only if use_cpp
        and it is built."""
        use_cpp = self.use_cpp and cpp_available()
        return FeatureAwareLinearization(graph, use_cpp=use_cpp)._perform_hierarchical_region_growing(graph)

    def _assemble_curve_cpp(self, repeated_tour):
        """Row-major pixel indices from feature_aware_sfc_cpp, or None to use the Python
        assembly instead (tables not encodable, or the compiled assembly
        raised: the Python path then raises the same error with its plot)."""
        tables = encode_tables_2d()
        if tables is None:
            return None
        tour = np.asarray(repeated_tour, dtype=np.int64).reshape(-1, 2)
        try:
            curve, jumps = _feature_aware_sfc_cpp.assemble_2d(tour, self.height, self.width, *tables)
        except ValueError:
            return None
        self.last_jump_count = int(jumps)
        return curve

    def _create_graph(self):
        # Create graph over 2x2 blocks
        adjacency_list = {}
        features = []
    
        block_height = self.height // 2
        block_width = self.width // 2
    
        #
        # Normalize image globally
        #
        image = self.image_2d.astype(np.float32)
    
        image = (
            image - image.min()
        ) / (
            image.max() - image.min() + 1e-8
        )
    
        image = (
            image - image.mean()
        ) / (
            image.std() + 1e-8
        )
    
        #
        # Build graph + feature vectors
        #
        for i in range(block_height):
            for j in range(block_width):
            
                node_id = (i, j)
    
                neighbors = []
    
                if i > 0:
                    neighbors.append((i - 1, j))
    
                if i < block_height - 1:
                    neighbors.append((i + 1, j))
    
                if j > 0:
                    neighbors.append((i, j - 1))
    
                if j < block_width - 1:
                    neighbors.append((i, j + 1))
    
                adjacency_list[node_id] = neighbors
    
                block = image[
                    i * 2:(i + 1) * 2,
                    j * 2:(j + 1) * 2
                ]
    
                block_feature = block.reshape(-1)
    
                spatial = np.array([
                    i / max(block_height - 1, 1),
                    j / max(block_width - 1, 1),
                ], dtype=np.float32)
    
                features.append(
                    np.concatenate([
                        block_feature,
                        spatial,
                    ])
                )
    
        features = np.asarray(features, dtype=np.float32)
    

        feature_dims = features.shape[1] - 2
    
        feature_part = features[:, :feature_dims]
        spatial_part = features[:, feature_dims:]

        feature_part = (
            feature_part
            - feature_part.mean(axis=0, keepdims=True)
        )
    
        feature_part /= (
            np.sqrt(feature_part.shape[1]) *
            (
                feature_part.std(axis=0, keepdims=True)
                + 1e-8
            )
        )
    
        #

        spatial_part = (
            spatial_part
            - spatial_part.mean(axis=0, keepdims=True)
        )
    
        spatial_part /= (
            np.sqrt(spatial_part.shape[1]) *
            (
                spatial_part.std(axis=0, keepdims=True)
                + 1e-8
            )
        )
    

        alpha = np.clip(
            self.spatial_blend_weight,
            0.0,
            1.0,
        )
    
        combined_features = np.hstack([
            np.sqrt(1.0 - alpha) * feature_part,
            np.sqrt(alpha) * spatial_part,
        ])
    
        return adjacency_list, combined_features

    def _assemble_curve(self, linearization):
        linearization_plan = self._build_linearization_plan(linearization)

        full_linearization = []
        self._partial_linearization = full_linearization  # read by the plot on error
        visited_pixels = set()
        current_pos = None
        jump_count = 0
        self.last_regular_block_io = {}
        self.last_crossing_block_io = {}

        for segment_idx, plan_segment in enumerate(linearization_plan):
            blocks = plan_segment["blocks"]
            if not blocks:
                continue

            total_next_block = self._find_next_segment_first_block(linearization_plan, segment_idx)
            total_prev_block = self._find_prev_segment_last_block(linearization_plan, segment_idx)

            if plan_segment["type"] == "regular":
                local_linearization = self._linearize_regular_blocks(
                    regular_blocks=blocks,
                    current_pos=current_pos,
                    total_prev_block=total_prev_block,
                    total_next_block=total_next_block,
                    visited_pixels=visited_pixels,
                )
            else:
                local_linearization = self._linearize_excursion_blocks(
                    excursion_blocks=blocks,
                    current_pos=current_pos,
                    total_prev_block=total_prev_block,
                    total_next_block=total_next_block,
                    visited_pixels=visited_pixels,
                )

            for pixel in local_linearization:
                if full_linearization and not self._is_valid_step(full_linearization[-1], pixel):
                    jump_count += 1
                full_linearization.append(pixel)
                visited_pixels.add(pixel)

            if full_linearization:
                current_pos = full_linearization[-1]

        if len(full_linearization) != self.height * self.width:
            for i in range(self.height):
                for j in range(self.width):
                    pixel = (i, j)
                    if pixel in visited_pixels:
                        continue
                    if full_linearization and not self._is_valid_step(full_linearization[-1], pixel):
                        jump_count += 1
                    full_linearization.append(pixel)
                    visited_pixels.add(pixel)

        self.last_jump_count = jump_count
        return full_linearization


    def _build_linearization_plan(self, linearization):
        if not linearization:
            return []

        total_counts = {}
        for block in linearization:
            total_counts[block] = total_counts.get(block, 0) + 1

        seen_counts = {block: 0 for block in total_counts}

        linearization_plan = []
        regular_blocks = []
        excursion_blocks = []
        in_excursion = False
        excursion_anchor = None

        def flush_regular():
            nonlocal regular_blocks
            if regular_blocks:
                linearization_plan.append({"type": "regular", "blocks": regular_blocks})
                regular_blocks = []

        def flush_excursion():
            nonlocal excursion_blocks
            if excursion_blocks:
                linearization_plan.append({"type": "excursion", "blocks": excursion_blocks})
                excursion_blocks = []

        for block in linearization:
            seen = seen_counts[block]
            remaining_after = total_counts[block] - seen - 1

            if not in_excursion:
                if remaining_after > 0:
                    flush_regular()
                    in_excursion = True
                    excursion_anchor = block
                    excursion_blocks.append(block)
                else:
                    regular_blocks.append(block)
            else:
                excursion_blocks.append(block)
                if block == excursion_anchor:
                    if remaining_after == 0:
                        flush_excursion()
                        in_excursion = False
                        excursion_anchor = None

            seen_counts[block] += 1

        flush_regular()
        flush_excursion()
        return linearization_plan

    def visualize_block_tour_segments(self, linearization, final_linearization=None, show=True, save_path=None,
                                      failure_reason=None, ax=None):
        """Debug plot of the block tour and pixel curve, see sfc_2d_plot.py."""
        return sfc_2d_plot.visualize_block_tour_segments(
            self, linearization, final_linearization, show, save_path, failure_reason, ax)

    def _linearize_regular_blocks(self, regular_blocks, current_pos=None, total_prev_block=None, total_next_block=None, visited_pixels=None):
        if visited_pixels is None:
            visited_pixels = set()

        linearization = []
        for i in range(len(regular_blocks)):

            block = regular_blocks[i]
            prev_block = regular_blocks[i - 1] if i > 0 else total_prev_block
            next_block = regular_blocks[i + 1] if i + 1 < len(regular_blocks) else total_next_block

            available_pixels = [p for p in self._block_pixel_map(block).values() if p not in visited_pixels]
            if not available_pixels:
                continue

            local_linearization = self._linearize_regular_block_from_table(
                block=block,
                prev_block=prev_block,
                next_block=next_block,
                visited_pixels=visited_pixels,
                current_pos=current_pos,
            )
            linearization.extend(local_linearization)
            for pixel in local_linearization:
                visited_pixels.add(pixel)
            if local_linearization:
                current_pos = local_linearization[-1]
        return linearization

    def _linearize_regular_block_from_table(self, block, prev_block, next_block, visited_pixels, current_pos):
        key = self._build_io_key(block, prev_block, next_block)
        self.last_regular_block_io[block] = {
            "prev_block": prev_block,
            "next_block": next_block,
            "io_key": key,
        }

        order = linearization_regular.get(key)
        if order is not None:
            block_pixels = self._block_pixel_map(block)
            ordered = [self._pixel_from_index(block_pixels, idx) for idx in order]
            ordered = [p for p in ordered if p not in visited_pixels]
            if ordered:
                if current_pos is not None and not self._is_valid_step(current_pos, ordered[0]):
                    reversed_ordered = list(reversed(ordered))
                    if self._is_valid_step(current_pos, reversed_ordered[0]):
                        return reversed_ordered
                return ordered

        available_pixels = [p for p in self._block_pixel_map(block).values() if p not in visited_pixels]
        if not available_pixels:
            return []

        entry_pixel = self._choose_entry_pixel(available_pixels, current_pos)
        return self._linearize_block(
            block=block,
            entry_pixel=entry_pixel,
            next_block=next_block,
            visited_pixels=visited_pixels,
        )

    def _build_io_key(self, block, prev_block, next_block):
        chars = ["x", "x", "x", "x"]  # up, right, down, left

        in_idx = self._direction_index(block, prev_block)
        out_idx = self._direction_index(block, next_block)

        if in_idx is not None:
            chars[in_idx] = "i"
        if out_idx is not None:
            if chars[out_idx] != "i":
                chars[out_idx] = "o"

        return "".join(chars)

    def _direction_index(self, block, neighbor):
        if neighbor is None:
            return None
        bi, bj = block
        ni, nj = neighbor
        if ni == bi - 1 and nj == bj:
            return 0  # up
        if ni == bi and nj == bj + 1:
            return 1  # right
        if ni == bi + 1 and nj == bj:
            return 2  # down
        if ni == bi and nj == bj - 1:
            return 3  # left
        return None

    def _pixel_from_index(self, block_pixels, idx):
        if idx == 0:
            return block_pixels["tl"]
        if idx == 1:
            return block_pixels["tr"]
        if idx == 2:
            return block_pixels["bl"]
        return block_pixels["br"]


    def _linearize_excursion_blocks(self, excursion_blocks, current_pos=None, total_prev_block=None, total_next_block=None, visited_pixels=None):
        if visited_pixels is None:
            visited_pixels = set()
        if not excursion_blocks:
            return []

        crossing_block = excursion_blocks[0]
        excursion_groups = self._extract_excursion_groups(crossing_block, excursion_blocks)
        if not excursion_groups:
            raise ValueError(f"No excursion groups detected for crossing block {crossing_block}.")

        excursion_neighbors = [self._first_adjacent_excursion_neighbor(crossing_block, group) for group in excursion_groups]
        crossing_key = self._build_crossing_ioe_key(
            block=crossing_block,
            prev_block=total_prev_block,
            excursion_blocks=excursion_neighbors,
            next_block=total_next_block,
        )

        crossing_order = linearization_crossing.get(crossing_key)
        insert_positions = crossing_excursion_insert_positions.get(crossing_key)
        if crossing_order is None or insert_positions is None:
            raise ValueError(
                f"Missing crossing lookup for key '{crossing_key}' at block {crossing_block} "
                f"(prev={total_prev_block}, excursions={excursion_neighbors}, next={total_next_block})."
            )
        if len(insert_positions) != len(excursion_groups):
            raise ValueError(
                f"Crossing insert positions for key '{crossing_key}' must match excursion count {len(excursion_groups)}, "
                f"got {insert_positions}."
            )

        block_pixels = self._block_pixel_map(crossing_block)
        crossing_path = [self._pixel_from_index(block_pixels, idx) for idx in crossing_order]
        crossing_path = [p for p in crossing_path if p not in visited_pixels]
        if not crossing_path:
            raise ValueError(
                f"Crossing table order for block {crossing_block} with key '{crossing_key}' produced no available pixels."
            )

        self.last_crossing_block_io[crossing_block] = {
            "prev_block": total_prev_block,
            "excursion_blocks": excursion_neighbors,
            "next_block": total_next_block,
            "ioe_key": crossing_key,
            "insert_indices": list(insert_positions),
        }

        local_linearization = self._assemble_crossing_with_excursions(
            crossing_block=crossing_block,
            crossing_key=crossing_key,
            crossing_path=crossing_path,
            insert_positions=insert_positions,
            excursion_groups=excursion_groups,
            current_pos=current_pos,
            visited_pixels=visited_pixels,
        )

        for pixel in local_linearization:
            if pixel in visited_pixels:
                raise ValueError(f"Pixel {pixel} already visited while assembling excursion segment at crossing {crossing_block}.")
            visited_pixels.add(pixel)

        return local_linearization

    def _assemble_crossing_with_excursions(
        self,
        crossing_block,
        crossing_key,
        crossing_path,
        insert_positions,
        excursion_groups,
        current_pos,
        visited_pixels,
    ):
        insertion_indices = [int(idx) for idx in insert_positions]
        for idx in insertion_indices:
            if idx < 0 or idx > len(crossing_path):
                raise ValueError(
                    f"Crossing insert index {idx} out of range for key '{crossing_key}' with available order length {len(crossing_path)}."
                )

        if len(set(insertion_indices)) != len(insertion_indices):
            raise ValueError(f"Duplicate insert positions for crossing key '{crossing_key}': {insertion_indices}")

        assignments = self._candidate_excursion_assignments(len(excursion_groups))
        best_path = None
        best_score = None

        for assignment in assignments:
            insertion_specs = sorted(
                ((insert_idx, excursion_groups[group_idx]) for group_idx, insert_idx in zip(assignment, insertion_indices)),
                key=lambda item: item[0],
            )

            try:
                candidate_path, candidate_score = self._build_crossing_candidate_path(
                    crossing_block=crossing_block,
                    crossing_path=crossing_path,
                    insertion_specs=insertion_specs,
                    current_pos=current_pos,
                    visited_pixels=visited_pixels,
                )
            except ValueError:
                continue

            if best_score is None or candidate_score < best_score:
                best_score = candidate_score
                best_path = candidate_path

        if best_path is None:
            raise ValueError(
                f"Failed to assemble crossing {crossing_block} for key '{crossing_key}' with insert positions {insertion_indices}."
            )
        return best_path

    def _build_crossing_candidate_path(
        self,
        crossing_block,
        crossing_path,
        insertion_specs,
        current_pos,
        visited_pixels,
    ):
        parts = []
        cursor = 0
        temp_visited = set(visited_pixels)

        for insert_idx, group_blocks in insertion_specs:
            crossing_slice = crossing_path[cursor:insert_idx]
            parts.extend(crossing_slice)

            start_ref = parts[-1] if parts else current_pos
            end_ref = crossing_path[insert_idx] if insert_idx < len(crossing_path) else None
            start_anchor_prev = parts[-2] if len(parts) >= 2 else current_pos
            end_anchor_next = crossing_path[insert_idx + 1] if insert_idx + 1 < len(crossing_path) else None

            inner_blocks = self._unique_inner_excursion_blocks(crossing_block, group_blocks)
            excursion_path = self._linearize_excursion_inner_blocks(
                crossing_block=crossing_block,
                inner_blocks=inner_blocks,
                excursion_group_blocks=group_blocks,
                start_ref=start_ref,
                end_ref=end_ref,
                start_anchor_prev=start_anchor_prev,
                end_anchor_next=end_anchor_next,
                visited_pixels=temp_visited,
            )

            for pixel in excursion_path:
                if pixel in temp_visited:
                    raise ValueError(f"Pixel {pixel} reused while evaluating excursion candidate at crossing {crossing_block}.")
                temp_visited.add(pixel)

            parts.extend(excursion_path)
            cursor = insert_idx

        parts.extend(crossing_path[cursor:])

        jump_count, jump_distance = self._path_jump_metrics(parts, current_pos)
        return parts, (jump_count, jump_distance)

    def _candidate_excursion_assignments(self, excursion_count):
        if excursion_count <= 1:
            return [tuple(range(excursion_count))]
        if excursion_count == 2:
            return [(0, 1), (1, 0)]
        raise ValueError(f"Unsupported number of excursions at crossing: {excursion_count}")

    def _path_jump_metrics(self, path, current_pos):
        if not path:
            return (0, 0.0)

        jumps = 0
        distance_sum = 0.0
        prev = current_pos
        for pixel in path:
            if prev is not None and not self._is_valid_step(prev, pixel):
                jumps += 1
                distance_sum += self._chebyshev_distance(prev, pixel)
            prev = pixel
        return jumps, distance_sum

    def _extract_excursion_groups(self, crossing_block, excursion_blocks):
        anchor_indices = [idx for idx, block in enumerate(excursion_blocks) if block == crossing_block]
        if len(anchor_indices) < 2:
            return [list(excursion_blocks)]

        groups = []
        for start_idx, end_idx in zip(anchor_indices[:-1], anchor_indices[1:]):
            sub = excursion_blocks[start_idx:end_idx + 1]
            if len(sub) >= 2:
                groups.append(sub)

        if not groups:
            groups = [list(excursion_blocks)]
        return groups

    def _first_adjacent_excursion_neighbor(self, crossing_block, excursion_group):
        for block in excursion_group[1:]:
            if block == crossing_block:
                continue
            if self._direction_index(crossing_block, block) is not None:
                return block

        for block in excursion_group[1:]:
            if block != crossing_block:
                return block
        return None

    def _unique_inner_excursion_blocks(self, crossing_block, excursion_blocks):
        inner_blocks = []
        seen_blocks = set()
        for block in excursion_blocks:
            if block == crossing_block:
                continue
            if block in seen_blocks:
                continue
            seen_blocks.add(block)
            inner_blocks.append(block)
        return inner_blocks

    def _linearize_excursion_inner_blocks(
        self,
        crossing_block,
        inner_blocks,
        excursion_group_blocks,
        start_ref,
        end_ref,
        start_anchor_prev,
        end_anchor_next,
        visited_pixels,
    ):
        if not inner_blocks:
            return []
        unique_blocks = inner_blocks

        if len(unique_blocks) == 1:
            return self._linearize_single_element_excursion(
                crossing_block=crossing_block,
                excursion_block=unique_blocks[0],
                start_ref=start_ref,
                end_ref=end_ref,
                start_anchor_prev=start_anchor_prev,
                end_anchor_next=end_anchor_next,
                visited_pixels=visited_pixels,
            )

        preferred_edges = tour_tree_edges(excursion_group_blocks, crossing_block, unique_blocks)
        tree_edges = kruskal_spanning_tree(unique_blocks, BLOCK_DIRECTIONS, preferred_edges)
        hamilton_edges = merge_block_cycles_2d(tree_edges)

        available_nodes = set()
        for block in unique_blocks:
            for pixel in self._block_pixel_map(block).values():
                if pixel not in visited_pixels:
                    available_nodes.add(pixel)
        if not available_nodes:
            return []

        adjacency = {node: set() for node in available_nodes}
        for edge in hamilton_edges:
            a, b = edge
            if a in available_nodes and b in available_nodes:
                adjacency[a].add(b)
                adjacency[b].add(a)

        local_linearization = walk_cell_graph_2d(adjacency, current_pos=start_ref)

        if not local_linearization:
            raise ValueError(f"Failed to linearize inner excursion blocks: {unique_blocks}.")

        local_linearization = self._cut_and_orient_path_between_refs(
            local_linearization,
            start_ref,
            end_ref,
            start_anchor_prev,
            end_anchor_next,
        )
        return local_linearization

    def _linearize_single_element_excursion(
        self,
        crossing_block,
        excursion_block,
        start_ref,
        end_ref,
        start_anchor_prev,
        end_anchor_next,
        visited_pixels,
    ):
        if self._direction_index(excursion_block, crossing_block) is None:
            raise ValueError(
                f"Single-element excursion block {excursion_block} is not adjacent to crossing block {crossing_block}."
            )

        available_pixels = [pixel for pixel in self._block_pixel_map(excursion_block).values() if pixel not in visited_pixels]
        if not available_pixels:
            raise ValueError(
                f"Single-element excursion block {excursion_block} has no available pixels."
            )

        candidate_paths = [path for start_pixel in available_pixels
                           for path in hamiltonian_paths(available_pixels, start_pixel, king_adjacent)]

        if not candidate_paths:
            raise ValueError(
                f"Failed to enumerate single-element excursion paths for block {excursion_block}."
            )

        best_path = None
        best_score = None
        for candidate in candidate_paths:
            score = self._ref_connection_score(
                candidate,
                start_ref,
                end_ref,
                start_anchor_prev=start_anchor_prev,
                end_anchor_next=end_anchor_next,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_path = candidate

        if best_path is None:
            raise ValueError(f"Failed to orient single-element excursion at block {excursion_block}.")

        return best_path

    def _cut_and_orient_path_between_refs(self, path, start_ref, end_ref, start_anchor_prev=None, end_anchor_next=None):
        if len(path) <= 1:
            return path

        candidates = []
        forward = list(path)
        backward = list(reversed(path))

        for oriented in (forward, backward):
            candidates.append(oriented)
            if self._is_valid_step(oriented[-1], oriented[0]):
                n = len(oriented)
                for shift in range(1, n):
                    rotated = oriented[shift:] + oriented[:shift]
                    candidates.append(rotated)

        best = None
        best_score = None
        for candidate in candidates:
            score = self._ref_connection_score(
                candidate,
                start_ref,
                end_ref,
                start_anchor_prev=start_anchor_prev,
                end_anchor_next=end_anchor_next,
            )
            if best_score is None or score < best_score:
                best_score = score
                best = candidate

        return best if best is not None else path

    def _ref_connection_score(self, path, start_ref, end_ref, start_anchor_prev=None, end_anchor_next=None):
        start_penalty = 0.0
        end_penalty = 0.0
        splice_diagonal_penalty = 0
        path_diagonal_penalty = 0
        start_alignment_penalty = 0.0
        end_alignment_penalty = 0.0
        start_turn_penalty = 0.0
        end_turn_penalty = 0.0

        if start_ref is not None:
            if self._is_valid_step(start_ref, path[0]):
                start_penalty = 0.0
                if self._is_diagonal_step(start_ref, path[0]):
                    splice_diagonal_penalty += 1
            else:
                start_penalty = 1000.0 + self._chebyshev_distance(start_ref, path[0])

            if start_anchor_prev is not None:
                start_alignment_penalty = self._direction_alignment_penalty(start_anchor_prev, start_ref, path[0])

            if len(path) >= 2:
                start_turn_penalty = self._turn_penalty(start_ref, path[0], path[1])

        if end_ref is not None:
            if self._is_valid_step(path[-1], end_ref):
                end_penalty = 0.0
                if self._is_diagonal_step(path[-1], end_ref):
                    splice_diagonal_penalty += 1
            else:
                end_penalty = 1000.0 + self._chebyshev_distance(path[-1], end_ref)

            if end_anchor_next is not None:
                end_alignment_penalty = self._direction_alignment_penalty(path[-1], end_ref, end_anchor_next)

            if len(path) >= 2:
                end_turn_penalty = self._turn_penalty(path[-2], path[-1], end_ref)

        for idx in range(len(path) - 1):
            if self._is_diagonal_step(path[idx], path[idx + 1]):
                path_diagonal_penalty += 1

        return (
            start_penalty,
            splice_diagonal_penalty,
            start_alignment_penalty,
            end_penalty,
            path_diagonal_penalty,
            end_alignment_penalty,
            start_turn_penalty,
            end_turn_penalty,
        )

    def _is_diagonal_step(self, a, b):
        return abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1

    def _direction_alignment_penalty(self, a, b, c):
        v1 = self._step_vector(a, b)
        v2 = self._step_vector(b, c)
        n1 = np.sqrt(v1[0] * v1[0] + v1[1] * v1[1])
        n2 = np.sqrt(v2[0] * v2[0] + v2[1] * v2[1])
        if n1 == 0.0 or n2 == 0.0:
            return 2.0

        cos_val = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
        cos_val = max(-1.0, min(1.0, cos_val))
        return 1.0 - cos_val

    def _turn_penalty(self, a, b, c):
        v1 = self._step_vector(a, b)
        v2 = self._step_vector(b, c)
        if v1 == (0, 0) or v2 == (0, 0):
            return 1.0

        n1 = np.sqrt(v1[0] * v1[0] + v1[1] * v1[1])
        n2 = np.sqrt(v2[0] * v2[0] + v2[1] * v2[1])
        if n1 == 0.0 or n2 == 0.0:
            return 1.0

        cos_val = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
        cos_val = max(-1.0, min(1.0, cos_val))
        return 1.0 - cos_val

    def _step_vector(self, a, b):
        return (float(b[0] - a[0]), float(b[1] - a[1]))

    def _build_crossing_ioe_key(self, block, prev_block, excursion_blocks, next_block):
        chars = ["x", "x", "x", "x"]  # up, right, down, left

        in_idx = self._direction_index(block, prev_block)
        out_idx = self._direction_index(block, next_block)

        if in_idx is not None:
            chars[in_idx] = "i"

        for excursion_block in excursion_blocks:
            exc_idx = self._direction_index(block, excursion_block)
            if exc_idx is None:
                continue
            if chars[exc_idx] != "x":
                raise ValueError(
                    f"Invalid crossing key at block {block}: excursion direction conflicts with existing marker."
                )
            chars[exc_idx] = "e"

        if out_idx is not None:
            if chars[out_idx] != "x":
                raise ValueError(
                    f"Invalid crossing key at block {block}: output direction conflicts with existing marker."
                )
            chars[out_idx] = "o"

        key = "".join(chars)
        if key.count("e") == 0:
            raise ValueError(
                f"Invalid crossing key '{key}' at block {block}: missing excursion direction."
            )
        return key

    def _linearize_block(self, block, entry_pixel, next_block, visited_pixels):
        available_pixels = [p for p in self._block_pixel_map(block).values() if p not in visited_pixels]
        if not available_pixels:
            return []

        if entry_pixel not in available_pixels:
            entry_pixel = min(available_pixels, key=lambda p: self._euclidean_distance(p, entry_pixel))

        candidate_paths = list(hamiltonian_paths(available_pixels, entry_pixel, king_adjacent))
        if not candidate_paths:
            return [entry_pixel]

        desired_exit_pixels = []
        transition_pairs = self._transition_pixel_pairs(block, next_block) if next_block is not None else []
        if transition_pairs:
            desired_exit_pixels = [a for a, _ in transition_pairs]

        next_center = None
        if next_block is not None:
            next_center = (next_block[0] * 2 + 0.5, next_block[1] * 2 + 0.5)

        best_path = None
        best_cost = None
        for path in candidate_paths:
            end_pixel = path[-1]
            if desired_exit_pixels:
                cost = min(self._euclidean_distance(end_pixel, exit_pixel) for exit_pixel in desired_exit_pixels)
            elif next_center is not None:
                cost = self._euclidean_distance(end_pixel, next_center)
            else:
                cost = 0.0

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_path = path

        return best_path if best_path is not None else [entry_pixel]

    def _choose_entry_pixel(self, available_pixels, current_pos):
        if not available_pixels:
            return None
        if current_pos is None:
            return available_pixels[0]

        contiguous_candidates = [p for p in available_pixels if self._is_valid_step(current_pos, p)]
        if contiguous_candidates:
            return min(contiguous_candidates, key=lambda p: self._chebyshev_distance(current_pos, p))

        return min(available_pixels, key=lambda p: self._chebyshev_distance(current_pos, p))

    def _find_next_segment_first_block(self, linearization_plan, current_segment_idx):
        for idx in range(current_segment_idx + 1, len(linearization_plan)):
            blocks = linearization_plan[idx]["blocks"]
            if blocks:
                return blocks[0]
        return None

    def _find_prev_segment_last_block(self, linearization_plan, current_segment_idx):
        for idx in range(current_segment_idx - 1, -1, -1):
            blocks = linearization_plan[idx]["blocks"]
            if blocks:
                return blocks[-1]
        return None

    def _transition_pixel_pairs(self, block_a, block_b):
        pa = self._block_pixel_map(block_a)
        pb = self._block_pixel_map(block_b)

        if block_b[0] == block_a[0] and block_b[1] == block_a[1] + 1:
            return [(pa["tr"], pb["tl"]), (pa["br"], pb["bl"])]
        if block_b[0] == block_a[0] and block_b[1] == block_a[1] - 1:
            return [(pa["tl"], pb["tr"]), (pa["bl"], pb["br"])]
        if block_b[0] == block_a[0] + 1 and block_b[1] == block_a[1]:
            return [(pa["bl"], pb["tl"]), (pa["br"], pb["tr"])]
        if block_b[0] == block_a[0] - 1 and block_b[1] == block_a[1]:
            return [(pa["tl"], pb["bl"]), (pa["tr"], pb["br"])]
        return []

    def _block_pixel_map(self, block):
        i, j = block
        return {
            "tl": (i * 2, j * 2),
            "tr": (i * 2, j * 2 + 1),
            "bl": (i * 2 + 1, j * 2),
            "br": (i * 2 + 1, j * 2 + 1),
        }

    def _is_valid_step(self, a, b):
        if a == b:
            return False
        return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1

    def _chebyshev_distance(self, a, b):
        return float(max(abs(a[0] - b[0]), abs(a[1] - b[1])))

    def _euclidean_distance(self, a, b):
        return float(np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2))
        