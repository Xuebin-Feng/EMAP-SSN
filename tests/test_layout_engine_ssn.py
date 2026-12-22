"""Layout_Engine_SSN: the SSNSimulationCPU/GPU physics step (all-pairs Coulomb
repulsion against an independent reference, the cutoff taper, the pair and
total force caps, per-component boundaries), component batching, progressive
placement, CPU/torch/CUDA agreement, and LAYOUT_SEED determinism of
calculate_layout, including Auto's hand-off of benchmarked batches to their
jobs."""
import hashlib
import io
import os
import platform
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
    import Layout_Engine_SSN as ssn_engine


CUDA_AVAILABLE = (
    ssn_engine.HAS_TORCH
    and ssn_engine.torch.cuda.is_available()
)


# CPU explicitly: the default "auto" benchmarks every device (and initialises
# CUDA) before the first layout.
BASE_LAYOUT_PARAMS = {
    "MAX_STEPS": 1,
    "BOX_SCALE": 1.0,
    "SIMILARITY_THRESHOLD": 0.0,
    "PACKING_GRID_SIZE": 200.0,
    "PACKING_PADDING": 50.0,
    "LAYOUT_DEVICE_SELECTION": "cpu",
}


def brute_force_repulsion_step(
    positions,
    component_labels,
    active_mask,
    box_limits,
    params,
):
    positions = positions.astype(np.float32, copy=True)
    repulsion = np.zeros_like(positions)
    active_nodes = np.flatnonzero(active_mask)
    cutoff = float(params["COULOMB_CUTOFF"])
    taper_start = cutoff * 0.8
    taper_width = max(cutoff * 0.2, 1e-9)

    for left_index, node_a in enumerate(active_nodes):
        for node_b in active_nodes[left_index + 1:]:
            if component_labels[node_a] != component_labels[node_b]:
                continue

            delta = positions[node_a] - positions[node_b]
            distance_sq = float(np.dot(delta, delta))
            if distance_sq == 0.0 or distance_sq > cutoff * cutoff:
                continue

            distance = np.sqrt(distance_sq)
            force_magnitude = params["COULOMB_K"] / max(distance, 0.5) ** 2
            pair_cap = params.get("MAX_FORCE_LIMIT", 20.0)
            if pair_cap > 0.0:
                force_magnitude = min(force_magnitude, pair_cap)
            if distance > taper_start:
                force_magnitude *= max(
                    0.0,
                    (cutoff - distance) / taper_width,
                )

            force = force_magnitude * delta / distance
            repulsion[node_a] += force
            repulsion[node_b] -= force

    total_cap = params.get("MAX_TOTAL_REPULSION_FORCE", 0.0)
    if total_cap > 0.0:
        for node in active_nodes:
            force_norm = np.linalg.norm(repulsion[node])
            if force_norm > total_cap:
                repulsion[node] *= total_cap / force_norm

    velocity = np.zeros_like(positions)
    velocity[active_mask] += repulsion[active_mask] * params["DT"]
    positions[active_mask] += velocity[active_mask] * params["DT"]
    positions[active_mask] = np.maximum(
        np.minimum(positions[active_mask], box_limits[active_mask, None]),
        -box_limits[active_mask, None],
    )
    return positions


class SegmentedBatchTests(unittest.TestCase):
    def _run_md_repulsive_pair(
        self,
        distance,
        coulomb_k,
        total_cap=0.0,
        pair_cap=1000.0,
        simulation_class=ssn_engine.SSNSimulationCPU,
    ):
        positions = np.array(
            [[-distance / 2.0, 0.0], [distance / 2.0, 0.0]],
            dtype=np.float32,
        )
        simulation = simulation_class(
            positions,
            np.zeros((0, 2), dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            100.0,
            {
                "DT": 1.0,
                "DAMPING": 0.0,
                "COULOMB_K": coulomb_k,
                "COULOMB_CUTOFF": 15.0,
                "MAX_FORCE_LIMIT": pair_cap,
                "MAX_TOTAL_REPULSION_FORCE": total_cap,
            },
        )
        before = simulation.get_pos().copy()
        simulation.step(0)
        return np.abs(simulation.get_pos()[:, 0] - before[:, 0])

    def test_ssn_engine_batch_matches_individual_components(self):
        pair = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        batch = np.vstack((pair, pair))
        no_springs = np.zeros((0, 2), dtype=np.int32)
        params = {
            "DT": 0.1,
            "DAMPING": 0.5,
            "COULOMB_K": 50.0,
            "COULOMB_CUTOFF": 15.0,
        }

        individual = ssn_engine.SSNSimulationCPU(
            pair.copy(),
            no_springs,
            np.array([0, 0], dtype=np.int32),
            100.0,
            params,
        )
        batched = ssn_engine.SSNSimulationCPU(
            batch,
            no_springs,
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.full(4, 100.0, dtype=np.float32),
            params,
        )

        individual.step(0)
        batched.step(0)

        expected = np.vstack((individual.get_pos(), individual.get_pos()))
        np.testing.assert_allclose(batched.get_pos(), expected, rtol=0.0, atol=1e-6)

    @unittest.skipUnless(ssn_engine.HAS_TORCH, "PyTorch is unavailable")
    def test_ssn_engine_torch_batch_matches_individual_components(self):
        pair = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        batch = np.vstack((pair, pair))
        no_springs = np.zeros((0, 2), dtype=np.int32)
        params = {
            "DT": 0.1,
            "DAMPING": 0.5,
            "COULOMB_K": 50.0,
            "COULOMB_CUTOFF": 15.0,
        }

        individual = ssn_engine.SSNSimulationGPU(
            pair.copy(),
            no_springs,
            np.array([0, 0], dtype=np.int32),
            100.0,
            params,
        )
        batched = ssn_engine.SSNSimulationGPU(
            batch,
            no_springs,
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.full(4, 100.0, dtype=np.float32),
            params,
        )

        individual.step(0)
        batched.step(0)

        expected = np.vstack((individual.get_pos(), individual.get_pos()))
        np.testing.assert_allclose(batched.get_pos(), expected, rtol=0.0, atol=1e-6)

    def test_ssn_engine_two_node_layout_does_not_collapse(self):
        connectivity = np.array([[0, 1, 1.0]], dtype=np.float64)

        with redirect_stdout(io.StringIO()):
            positions, box_limit = ssn_engine.calculate_layout(
                connectivity,
                2,
                dict(BASE_LAYOUT_PARAMS),
            )

        self.assertGreater(np.linalg.norm(positions[0] - positions[1]), 1.0)
        self.assertGreater(box_limit, 0.0)

    def test_component_specific_boundaries_are_applied(self):
        positions = np.array(
            [
                [2.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        )
        simulation = ssn_engine.SSNSimulationCPU(
            positions,
            np.zeros((0, 2), dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.array([1.0, 10.0], dtype=np.float32),
            {"DT": 0.1, "DAMPING": 0.5, "COULOMB_K": 0.0},
        )

        simulation.step(0)

        self.assertEqual(simulation.get_pos()[0, 0], 1.0)
        self.assertEqual(simulation.get_pos()[1, 0], 0.0)

    def test_full_cutoff_is_active_from_first_step(self):
        positions = np.array([[-7.0, 0.0], [7.0, 0.0]], dtype=np.float32)
        no_springs = np.zeros((0, 2), dtype=np.int32)
        params = {
            "DT": 1.0,
            "DAMPING": 0.0,
            "COULOMB_K": 196.0,
            "COULOMB_CUTOFF": 15.0,
            "MAX_FORCE_LIMIT": 1000.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
        }
        simulation = ssn_engine.SSNSimulationCPU(
            positions.copy(), no_springs, np.array([0, 0]), 100.0, params
        )
        simulation.step(0)

        self.assertGreater(abs(simulation.get_pos()[0, 0]), 7.0)

    def test_coulomb_force_tapers_linearly_over_outer_twenty_percent(self):
        at_taper_start = self._run_md_repulsive_pair(12.0, 12.0**2)
        halfway_through_taper = self._run_md_repulsive_pair(13.5, 13.5**2)
        at_cutoff = self._run_md_repulsive_pair(15.0, 15.0**2)

        np.testing.assert_allclose(at_taper_start, [1.0, 1.0], atol=1e-5)
        np.testing.assert_allclose(
            halfway_through_taper, [0.5, 0.5], atol=1e-5
        )
        np.testing.assert_allclose(at_cutoff, [0.0, 0.0], atol=1e-5)

    def test_accumulated_repulsion_is_capped_before_integration(self):
        displacement = self._run_md_repulsive_pair(
            distance=1.0,
            coulomb_k=100.0,
            total_cap=3.0,
        )

        np.testing.assert_allclose(displacement, [3.0, 3.0], atol=1e-5)

    def test_zero_pair_cap_disables_cap_without_disabling_repulsion(self):
        displacement = self._run_md_repulsive_pair(
            distance=1.0,
            coulomb_k=25.0,
            pair_cap=0.0,
        )
        np.testing.assert_allclose(displacement, [25.0, 25.0], atol=1e-5)

    @unittest.skipUnless(ssn_engine.HAS_TORCH, "PyTorch is unavailable")
    def test_torch_force_taper_and_caps_match_cpu(self):
        md_tapered = self._run_md_repulsive_pair(
            13.5,
            13.5**2,
            simulation_class=ssn_engine.SSNSimulationGPU,
        )
        md_capped = self._run_md_repulsive_pair(
            1.0,
            100.0,
            total_cap=3.0,
            simulation_class=ssn_engine.SSNSimulationGPU,
        )
        md_pair_uncapped = self._run_md_repulsive_pair(
            1.0,
            25.0,
            pair_cap=0.0,
            simulation_class=ssn_engine.SSNSimulationGPU,
        )
        np.testing.assert_allclose(md_tapered, [0.5, 0.5], atol=1e-5)
        np.testing.assert_allclose(md_capped, [3.0, 3.0], atol=1e-5)
        np.testing.assert_allclose(md_pair_uncapped, [25.0, 25.0], atol=1e-5)

    def test_inactive_progressive_nodes_are_frozen_and_nonrepulsive(self):
        pair = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        with_inactive = np.vstack((pair, np.array([[0.0, 0.0]], dtype=np.float32)))
        params = {
            "DT": 0.1,
            "DAMPING": 0.0,
            "COULOMB_K": 50.0,
            "COULOMB_CUTOFF": 15.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
        }
        no_springs = np.zeros((0, 2), dtype=np.int32)
        individual = ssn_engine.SSNSimulationCPU(
            pair.copy(), no_springs, np.array([0, 0]), 100.0, params
        )
        staged = ssn_engine.SSNSimulationCPU(
            with_inactive,
            no_springs,
            np.array([0, 0, 0]),
            100.0,
            params,
            active_mask=np.array([True, True, False]),
        )

        individual.step(0)
        staged.step(0)

        np.testing.assert_allclose(
            staged.get_pos()[:2], individual.get_pos(), atol=1e-6
        )
        np.testing.assert_allclose(staged.get_pos()[2], [0.0, 0.0], atol=0.0)

    def test_new_progressive_node_is_placed_near_existing_neighbor(self):
        positions = np.array(
            [[-1.0, 0.0], [1.0, 0.0], [50.0, 50.0]],
            dtype=np.float32,
        )
        previous_active = np.array([True, True, False])
        stage_edges = [(0, 1), (1, 2)]
        stage_scores = [1.0, 0.8]

        active = ssn_engine._prepare_progressive_stage(
            positions,
            stage_edges,
            stage_scores,
            previous_active,
        )

        np.testing.assert_array_equal(active, [True, True, True])
        self.assertLess(np.linalg.norm(positions[2] - positions[1]), 0.25)


class SSNLayoutPairwiseTests(unittest.TestCase):
    def _assert_torch_matches_cpu(
        self,
        positions,
        component_labels,
        params,
        *,
        active_mask=None,
        box_limits=100.0,
        device=None,
        atol=1e-5,
    ):
        no_springs = np.zeros((0, 2), dtype=np.int32)
        cpu_simulation = ssn_engine.SSNSimulationCPU(
            positions.copy(),
            no_springs,
            component_labels,
            box_limits,
            params,
            active_mask=active_mask,
        )
        torch_simulation = ssn_engine.SSNSimulationGPU(
            positions.copy(),
            no_springs,
            component_labels,
            box_limits,
            params,
            active_mask=active_mask,
            device=device,
        )

        cpu_rmsd = cpu_simulation.step(0)
        torch_rmsd = torch_simulation.step(0)

        np.testing.assert_allclose(
            torch_simulation.get_pos(),
            cpu_simulation.get_pos(),
            rtol=0.0,
            atol=atol,
        )
        self.assertAlmostEqual(cpu_rmsd, torch_rmsd, delta=atol)
        return torch_simulation

    def _assert_all_pairs_forces_match_cpu(self, device=None):
        positions = np.array(
            [
                [-2.0, 0.0],
                [2.0, 0.0],
                [20.0, 0.0],
                [-1.0, 0.0],
                [1.0, 0.0],
                [50.0, 50.0],
            ],
            dtype=np.float32,
        )
        component_labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
        active_mask = np.array([True, True, True, True, True, False])
        params = {
            "DT": 0.05,
            "DAMPING": 0.25,
            "COULOMB_K": 20.0,
            "COULOMB_CUTOFF": 5.0,
            "MAX_FORCE_LIMIT": 50.0,
            "MAX_TOTAL_REPULSION_FORCE": 10.0,
        }

        self._assert_torch_matches_cpu(
            positions,
            component_labels,
            params,
            active_mask=active_mask,
            device=device,
        )

    def _assert_near_coincident_pair_matches_cpu(self, device=None):
        positions = np.array(
            [[0.0, 0.0], [1e-12, 0.0]],
            dtype=np.float32,
        )
        params = {
            "DT": 1.0,
            "DAMPING": 0.0,
            "COULOMB_K": 50.0,
            "COULOMB_CUTOFF": 5.0,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
        }
        self._assert_torch_matches_cpu(
            positions,
            np.array([0, 0], dtype=np.int32),
            params,
            device=device,
        )

    def _assert_coincident_pair_matches_cpu(self, device=None):
        positions = np.zeros((2, 2), dtype=np.float32)
        params = {
            "DT": 1.0,
            "DAMPING": 0.0,
            "COULOMB_K": 50.0,
            "COULOMB_CUTOFF": 5.0,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
        }
        simulation = self._assert_torch_matches_cpu(
            positions,
            np.array([0, 0], dtype=np.int32),
            params,
            device=device,
        )
        self.assertTrue(np.isfinite(simulation.get_pos()).all())

    def test_pair_moved_inside_cutoff_is_used_on_next_step(self):
        positions = np.array([[-6.1, 0.0], [6.1, 0.0]], dtype=np.float32)
        simulation = ssn_engine.SSNSimulationCPU(
            positions,
            np.zeros((0, 2), dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            100.0,
            {
                "DT": 1.0,
                "DAMPING": 0.0,
                "COULOMB_K": 9.8**2,
                "COULOMB_CUTOFF": 10.0,
                "MAX_FORCE_LIMIT": 1000.0,
            },
        )

        simulation.pos[:] = np.array(
            [[-4.9, 0.0], [4.9, 0.0]], dtype=np.float32
        )
        before = simulation.pos.copy()
        simulation.step(0)

        self.assertGreater(abs(simulation.pos[0, 0]), abs(before[0, 0]))
        self.assertGreater(abs(simulation.pos[1, 0]), abs(before[1, 0]))

    def test_cpu_matches_independent_all_pairs_reference(self):
        positions = np.array(
            [
                [-2.0, 0.0],
                [2.0, 0.0],
                [8.0, 0.0],
                [0.0, 0.0],
                [1.0, 0.0],
                [50.0, 50.0],
            ],
            dtype=np.float32,
        )
        component_labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
        active_mask = np.array([True, True, True, True, True, False])
        box_limits = np.full(len(positions), 100.0, dtype=np.float32)
        params = {
            "DT": 0.05,
            "DAMPING": 0.25,
            "COULOMB_K": 20.0,
            "COULOMB_CUTOFF": 5.0,
            "MAX_FORCE_LIMIT": 50.0,
            "MAX_TOTAL_REPULSION_FORCE": 10.0,
        }
        expected = brute_force_repulsion_step(
            positions,
            component_labels,
            active_mask,
            box_limits,
            params,
        )
        simulation = ssn_engine.SSNSimulationCPU(
            positions.copy(),
            np.zeros((0, 2), dtype=np.int32),
            component_labels,
            box_limits,
            params,
            active_mask=active_mask,
        )

        simulation.step(0)

        np.testing.assert_allclose(
            simulation.get_pos(), expected, rtol=0.0, atol=1e-6
        )

    @unittest.skipUnless(ssn_engine.HAS_TORCH, "PyTorch is unavailable")
    def test_torch_all_pairs_forces_match_cpu(self):
        self._assert_all_pairs_forces_match_cpu()

    @unittest.skipUnless(ssn_engine.HAS_TORCH, "PyTorch is unavailable")
    def test_torch_near_coincident_pair_matches_cpu(self):
        self._assert_near_coincident_pair_matches_cpu()

    @unittest.skipUnless(ssn_engine.HAS_TORCH, "PyTorch is unavailable")
    def test_torch_coincident_pair_matches_cpu(self):
        self._assert_coincident_pair_matches_cpu()

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA is unavailable")
    def test_cuda_all_pairs_forces_match_cpu(self):
        self._assert_all_pairs_forces_match_cpu(
            device=ssn_engine.torch.device("cuda")
        )

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA is unavailable")
    def test_cuda_near_coincident_pair_matches_cpu(self):
        self._assert_near_coincident_pair_matches_cpu(
            device=ssn_engine.torch.device("cuda")
        )

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA is unavailable")
    def test_cuda_coincident_pair_matches_cpu(self):
        self._assert_coincident_pair_matches_cpu(
            device=ssn_engine.torch.device("cuda")
        )

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA is unavailable")
    def test_cuda_boundary_collision_matches_cpu(self):
        positions = np.array([[0.9, 0.0], [-0.9, 0.0]], dtype=np.float32)
        velocities = np.array([[1.0, 2.0], [-1.0, -2.0]], dtype=np.float32)
        labels = np.array([0, 0], dtype=np.int32)
        params = {
            "DT": 0.2,
            "DAMPING": 0.0,
            "COULOMB_K": 0.0,
            "COULOMB_CUTOFF": 5.0,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
        }
        no_springs = np.zeros((0, 2), dtype=np.int32)
        cpu_simulation = ssn_engine.SSNSimulationCPU(
            positions.copy(), no_springs, labels, 1.0, params
        )
        cuda_simulation = ssn_engine.SSNSimulationGPU(
            positions.copy(),
            no_springs,
            labels,
            1.0,
            params,
            device=ssn_engine.torch.device("cuda"),
        )
        cpu_simulation.vel[:] = velocities
        cuda_simulation.vel.copy_(
            ssn_engine.torch.tensor(
                velocities,
                dtype=ssn_engine.torch.float32,
                device=cuda_simulation.device,
            )
        )

        cpu_rmsd = cpu_simulation.step(0)
        cuda_rmsd = cuda_simulation.step(0)

        np.testing.assert_allclose(
            cuda_simulation.get_pos(),
            cpu_simulation.get_pos(),
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            cuda_simulation.vel.cpu().numpy(),
            cpu_simulation.vel,
            rtol=0.0,
            atol=1e-6,
        )
        self.assertAlmostEqual(cpu_rmsd, cuda_rmsd, delta=1e-6)


class DeterministicLayoutTests(unittest.TestCase):
    """LAYOUT_SEED must make calculate_layout reproducible run to run."""

    NODES = 24

    def _connectivity(self):
        edges = []
        for base, size in ((0, 12), (12, 12)):
            for offset in range(size):
                edges.append((base + offset, base + (offset + 1) % size))
        return np.array([(u, v, 1.0) for u, v in edges], dtype=np.float64)

    def _layout(self, *, seed=0, dimensions=2, **extra):
        params = {
            **BASE_LAYOUT_PARAMS,
            "MAX_STEPS": 25,
            "LAYOUT_DEVICE_SELECTION": "cpu",
            "LAYOUT_SEED": seed,
            **extra,
        }
        if dimensions != 2:
            params["LAYOUT_DIMENSIONS"] = dimensions
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            positions, _ = ssn_engine.calculate_layout(
                self._connectivity(), self.NODES, params
            )
        return np.asarray(positions)

    def test_fixed_seed_is_reproducible_in_2d(self):
        first = self._layout(seed=0)
        second = self._layout(seed=0)
        self.assertEqual(first.shape, (self.NODES, 2))
        np.testing.assert_array_equal(first, second)

    def test_fixed_seed_is_reproducible_in_3d(self):
        first = self._layout(seed=0, dimensions=3)
        second = self._layout(seed=0, dimensions=3)
        self.assertEqual(first.shape, (self.NODES, 3))
        np.testing.assert_array_equal(first, second)

    def test_fixed_seed_is_reproducible_on_equal_score_cliques(self):
        edges = []
        node = 0
        for _ in range(20):
            for a in range(node, node + 5):
                for b in range(a + 1, node + 5):
                    edges.append((a, b, 100.0))
            node += 5
        connectivity = np.array(edges, dtype=np.float64)
        devices = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
        for device in devices:
            for dimensions in (2, 3):
                with self.subTest(device=device, dimensions=dimensions):
                    params = {
                        **BASE_LAYOUT_PARAMS,
                        "MAX_STEPS": 25,
                        "LAYOUT_DEVICE_SELECTION": device,
                        "LAYOUT_SEED": 42,
                        "LAYOUT_DIMENSIONS": dimensions,
                    }
                    runs = []
                    for _ in range(3):
                        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                            positions, _ = ssn_engine.calculate_layout(
                                connectivity, node, params
                            )
                        runs.append(np.asarray(positions))
                    for later in runs[1:]:
                        np.testing.assert_array_equal(later, runs[0])

    def test_3d_layouts_pack_into_voxels_with_the_chosen_geometry(self):
        for geometry in ("Square", "Circle"):
            with mock.patch.object(
                ssn_engine, "pack_components_to_voxels",
                wraps=ssn_engine.pack_components_to_voxels,
            ) as packer:
                self._layout(dimensions=3, PACKING_GEOMETRY=geometry)
            packer.assert_called_once()
            self.assertEqual(packer.call_args.args[3:], (200.0, 50.0, geometry))

    def test_distinct_seeds_produce_distinct_layouts(self):
        self.assertFalse(
            np.array_equal(self._layout(seed=0), self._layout(seed=7))
        )

    def test_null_seed_opts_out_of_reproducibility(self):
        first = self._layout(seed=None)
        second = self._layout(seed=None)
        self.assertTrue(np.isfinite(first).all())
        self.assertFalse(np.array_equal(first, second))

    def test_negative_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            self._layout(seed=-1)

    def test_three_dimensional_kernel_reduces_to_the_two_dimensional_one(self):
        """With z pinned to zero the 3D kernel must match the 2D kernel."""
        rng = np.random.default_rng(7)
        count = 16
        positions_2d = (rng.random((count, 2)).astype(np.float32) - 0.5) * 20.0
        positions_3d = np.zeros((count, 3), dtype=np.float32)
        positions_3d[:, :2] = positions_2d
        springs = np.array(
            [(index, (index * 3 + 1) % count) for index in range(count)],
            dtype=np.int32,
        )
        labels = np.zeros(count, dtype=np.int32)
        mask = np.ones(count, dtype=np.bool_)
        limits = np.full(count, 20.0, dtype=np.float32)
        params = {
            "DT": 0.005,
            "DAMPING": 0.9,
            "SPRING_K": 5.0,
            "COULOMB_K": 10.0,
            "MAX_FORCE_LIMIT": 20.0,
            "MAX_TOTAL_REPULSION_FORCE": 0.0,
            "COULOMB_CUTOFF": 30.0,
        }

        sim_2d = ssn_engine.SSNSimulationCPU(
            positions_2d, springs, labels, limits, params, active_mask=mask,
        )
        sim_3d = ssn_engine.SSNSimulationCPU(
            positions_3d, springs, labels, limits, params, active_mask=mask,
        )
        for step in range(10):
            rmsd_2d = sim_2d.step(step)
            rmsd_3d = sim_3d.step(step)
        positions_2d = sim_2d.get_pos()
        positions_3d = sim_3d.get_pos()

        # Bit-identity of the two kernels is not something the product relies on
        # (2D and 3D caches are separate): it only held on x86. On arm64 the two
        # code shapes fuse multiply-adds differently and differ by about 1e-8, so
        # x and y are compared to a tight tolerance there; x86-64 keeps the exact check.
        if platform.machine().lower() in {"amd64", "x86_64"}:
            np.testing.assert_array_equal(positions_3d[:, :2], positions_2d)
            self.assertEqual(rmsd_2d, rmsd_3d)
        else:
            np.testing.assert_allclose(
                positions_3d[:, :2], positions_2d, rtol=1e-5, atol=1e-5
            )
            self.assertAlmostEqual(float(rmsd_2d), float(rmsd_3d), places=5)
        np.testing.assert_array_equal(
            positions_3d[:, 2], np.zeros(count, dtype=np.float32)
        )


class BenchmarkHandOffTests(unittest.TestCase):
    """Auto prepares one job per size class to benchmark the devices, then
    hands that batch and the job's random stream to the job, so each spectral
    layout is solved once and the layout equals a run without the benchmark."""

    PARAMS = {
        **BASE_LAYOUT_PARAMS,
        "MAX_STEPS": 40,
        "RMSD_WINDOW": 10,
        "LAYOUT_SEED": 5,
    }

    @staticmethod
    def _connectivity():
        """Components of 2,200 nodes (massive: its progressive stages place
        new nodes with the job's stream), 700 and 600 (two medium jobs, only
        the first benchmarked) and six of 60 (one small batch). Each is made
        of clusters joined by three links, which keeps the spectral solve quick."""
        rng = np.random.default_rng(11)
        blocks = []
        start = 0
        for size, clusters in ((2200, 4), (700, 2), (600, 2)) + ((60, 1),) * 6:
            groups = np.array_split(np.arange(start, start + size), clusters)
            for group in groups:
                blocks.append(np.column_stack((group, np.roll(group, -1))))
                blocks.append(rng.choice(group, size=(2 * len(group), 2)))
            for left, right in zip(groups, groups[1:]):
                blocks.append(np.column_stack((rng.choice(left, 3), rng.choice(right, 3))))
            start += size
        edges = np.vstack(blocks)
        edges = edges[edges[:, 0] != edges[:, 1]]
        scores = rng.uniform(0.3, 1.0, len(edges))
        return np.column_stack((edges, scores)), start

    @staticmethod
    def _candidate(spec):
        torch = ssn_engine.torch
        if spec == "cpu":
            return ssn_engine.Layout_Hardware.DeviceCandidate(
                "cpu", "CPU", torch.device("cpu"), "cpu")
        return ssn_engine.Layout_Hardware.DeviceCandidate(
            spec, "GPU", torch.device(spec), "cuda", 0, True)

    @staticmethod
    def _hidden_accelerators():
        """The benchmark snapshots every visible accelerator's random state,
        which would create a CUDA/XPU context in the CPU-only runs."""
        stack = ExitStack()
        torch = ssn_engine.torch
        for backend in (torch.cuda, torch.xpu, torch.backends.mps):
            stack.enter_context(
                mock.patch.object(backend, "is_available", return_value=False))
        return stack

    def _layout(self, selection, candidate):
        connectivity, n_nodes = self._connectivity()
        output = io.StringIO()
        with mock.patch.object(
            ssn_engine.Layout_Hardware, "get_available_devices", return_value=[candidate]
        ), redirect_stdout(output), redirect_stderr(io.StringIO()):
            positions, _ = ssn_engine.calculate_layout(
                connectivity, n_nodes,
                {**self.PARAMS, "LAYOUT_DEVICE_SELECTION": selection},
            )
        return np.ascontiguousarray(positions), output.getvalue()

    def _assert_hand_off_keeps_the_layout(self, candidate):
        # A manual device skips the benchmark, so every job prepares itself.
        without, _ = self._layout(candidate.spec, candidate)
        handed_off, log = self._layout("auto", candidate)
        self.assertIn("SSN layout benchmark (massive, 2200 nodes", log)
        np.testing.assert_array_equal(handed_off, without)
        self.assertEqual(
            hashlib.sha256(handed_off.tobytes()).hexdigest(),
            hashlib.sha256(without.tobytes()).hexdigest(),
        )

    def test_hand_off_keeps_the_seeded_cpu_layout(self):
        with self._hidden_accelerators():
            self._assert_hand_off_keeps_the_layout(self._candidate("cpu"))

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA is not available")
    def test_hand_off_keeps_the_seeded_cuda_layout(self):
        self._assert_hand_off_keeps_the_layout(self._candidate("cuda:0"))

    def test_each_job_is_prepared_and_its_spectral_layout_solved_once(self):
        from utilities import Spectral_Start

        hardware = ssn_engine.Layout_Hardware
        prepare, solve = hardware.prepare_layout_batch, Spectral_Start.spectral_axes
        prepared_jobs, solved = [], []

        def counted_prepare(batch_components, *args, **kwargs):
            prepared_jobs.append(tuple(int(component[0]) for component in batch_components))
            return prepare(batch_components, *args, **kwargs)

        def counted_solve(local_edges, scores, node_count, *args, **kwargs):
            solved.append(node_count)
            return solve(local_edges, scores, node_count, *args, **kwargs)

        with self._hidden_accelerators(), mock.patch.object(
            hardware, "prepare_layout_batch", side_effect=counted_prepare
        ), mock.patch.object(Spectral_Start, "spectral_axes", side_effect=counted_solve):
            _, log = self._layout("auto", self._candidate("cpu"))

        self.assertEqual(len(prepared_jobs), 4)
        self.assertEqual(len(set(prepared_jobs)), 4)
        self.assertEqual(sorted(solved), [60] * 6 + [600, 700, 2200])
        self.assertEqual(log.count("Calculating Spectral Layout for sub-component"), 9)


class CPUSpatialGridKernelTests(unittest.TestCase):
    """Exact O(N) contiguous cell-grid repulsion and CPU layout kernel caching."""

    def test_cpu_spatial_grid_matches_serial_bit_for_bit_2d_and_3d(self):
        from numba import jit
        from tests.layout_fixtures import _serial_kernel_2d, _serial_kernel_3d

        for dims, ser_fn in ((2, _serial_kernel_2d), (3, _serial_kernel_3d)):
            ser = jit(nopython=True, fastmath=True)(ser_fn)
            rng = np.random.default_rng(900 + dims)
            n = 1200
            box = 320.0 if dims == 2 else 210.0
            pos = rng.uniform(-box * 0.5, box * 0.5, (n, dims)).astype(np.float32)
            # Include a dense hotspot cluster inside the sparse layout to test hybrid node fallback!
            pos[:260] = rng.normal(0.0, 2.0, (260, dims)).astype(np.float32)
            vel = rng.normal(0.0, 1.0, (n, dims)).astype(np.float32)
            edges = np.column_stack((np.arange(n, dtype=np.int32), (np.arange(n, dtype=np.int32) + 1) % n))
            comp = np.zeros(n, dtype=np.int32)
            active = np.ones(n, dtype=np.bool_)
            active_nodes = np.arange(n, dtype=np.int32)
            limits = np.full(n, box, dtype=np.float32)
            params = {
                "DT": 0.01, "DAMPING": 0.85, "SPRING_K": 4.0,
                "COULOMB_K": 12.0, "MAX_FORCE_LIMIT": 20.0,
                "MAX_TOTAL_REPULSION_FORCE": 18.0, "COULOMB_CUTOFF": 25.0,
            }

            p_ref, v_ref = pos.copy(), vel.copy()
            r_ref = ser(p_ref, v_ref, edges, comp, active, active_nodes, limits, 0.01, 0.85, 4.0, 12.0, 20.0, 18.0, 25.0)
            sim = ssn_engine.SSNSimulationCPU(pos.copy(), edges, comp, limits, params, active_mask=active)
            sim.vel[:] = vel
            r_opt = sim.step(0)
            np.testing.assert_array_equal(p_ref, sim.pos)
            np.testing.assert_array_equal(v_ref, sim.vel)
            self.assertEqual(r_ref, r_opt)

    def test_cpu_spatial_grid_nonfinite_and_boundary_positions_2d_and_3d(self):
        from numba import jit
        from tests.layout_fixtures import _serial_kernel_2d, _serial_kernel_3d
        from utilities import Layout_CPU_Kernels as cpu_k
        from utilities import Numba_Threads

        for dims, ser_fn, acc_fn in (
            (2, _serial_kernel_2d, cpu_k.accumulate_repulsion_grouped_2d),
            (3, _serial_kernel_3d, cpu_k.accumulate_repulsion_grouped_3d),
        ):
            with self.subTest(dims=dims):
                ser = jit(nopython=True, fastmath=True)(ser_fn)
                rng = np.random.default_rng(1400 + dims)
                n = 600
                cutoff = 10.0
                h = cutoff * 1.0001
                pos = rng.uniform(0.0, 10.0 * h, (n, dims)).astype(np.float32)
                # Force exact min/max boundary coordinates aligned to integer multiples of h.
                pos[0, :] = np.float32(0.0)
                pos[1, :] = np.float32(10.0 * h)
                pos[2, :] = np.nextafter(np.float32(10.0 * h), np.float32(0.0))
                vel = np.zeros((n, dims), dtype=np.float32)
                edges = np.zeros((0, 2), dtype=np.int32)
                comp = np.zeros(n, dtype=np.int32)
                active = np.ones(n, dtype=np.bool_)
                active_nodes = np.arange(n, dtype=np.int32)
                limits = np.full(n, 500.0, dtype=np.float32)
                params = {
                    "DT": 0.01, "DAMPING": 0.85, "SPRING_K": 4.0,
                    "COULOMB_K": 12.0, "MAX_FORCE_LIMIT": 20.0,
                    "MAX_TOTAL_REPULSION_FORCE": 18.0, "COULOMB_CUTOFF": cutoff,
                }

                p_ref, v_ref = pos.copy(), vel.copy()
                r_ref = ser(p_ref, v_ref, edges, comp, active, active_nodes, limits, 0.01, 0.85, 4.0, 12.0, 20.0, 18.0, cutoff)
                sim = ssn_engine.SSNSimulationCPU(pos.copy(), edges, comp, limits, params, active_mask=active)
                r_opt = sim.step(0)
                np.testing.assert_array_equal(p_ref, sim.pos)
                np.testing.assert_array_equal(v_ref, sim.vel)
                self.assertEqual(r_ref, r_opt)

                # Non-finite coordinates at start, middle, and end of an m >= 512 run must
                # safely bypass grid construction without heap OOB or crash.
                members, run_starts, run_ends = cpu_k.group_active_nodes(comp, active_nodes)
                n_threads = Numba_Threads.numba.config.NUMBA_NUM_THREADS if cpu_k.NUMBA_AVAILABLE else 1
                for bad_idx, bad_val in ((0, np.nan), (n // 2, np.inf), (n - 1, -np.inf)):
                    pos_bad = pos.copy()
                    pos_bad[bad_idx, 0] = np.float32(bad_val)
                    acc = np.zeros_like(pos_bad)
                    rep = np.zeros_like(pos_bad)
                    run_pos = np.empty((n, dims), dtype=pos_bad.dtype)
                    acc_fn(
                        pos_bad, acc, rep, run_pos, members, run_starts, run_ends, n_threads,
                        12.0, 20.0, 18.0, cutoff,
                    )
                    # Also exercise through the fastmath=True outer physics kernel.
                    sim_bad = ssn_engine.SSNSimulationCPU(
                        pos_bad.copy(), edges, comp, limits, params, active_mask=active
                    )
                    sim_bad.step(0)

    def test_cpu_layout_module_alias_and_readonly_cache_fallback(self):
        from utilities import Layout_CPU_Kernels as cpu_k

        self.assertIs(sys.modules["Layout_CPU_Kernels"], sys.modules["utilities.Layout_CPU_Kernels"])
        if not cpu_k.NUMBA_AVAILABLE:
            self.skipTest("Numba required")
        calls = []

        def fake_jit(*args, **kwargs):
            calls.append(kwargs.get("cache"))
            if kwargs.get("cache"):
                def fail(fn):
                    raise RuntimeError("cannot cache function 'sample': no locator available")
                return fail
            return lambda fn: fn

        with mock.patch.object(cpu_k, "jit", side_effect=fake_jit):
            fn = cpu_k._compile_cached(lambda x: x + 1)
        self.assertEqual(calls, [True, False])
        self.assertEqual(fn(2), 3)


class TupleConnectivityAndSingletonPackingTests(unittest.TestCase):
    def test_tuple_connectivity_matches_ndarray_bit_for_bit_2d_and_3d(self):
        rng = np.random.default_rng(77)
        edges = np.array(
            [(i, (i + 1) % 10) for i in range(10)]
            + [(10 + i, 10 + (i + 1) % 12) for i in range(12)]
            + [(0, 4), (2, 7), (10, 15), (12, 19)],
            dtype=np.int32,
        )
        n_nodes = 25  # includes 3 isolated singletons (22, 23, 24)
        base_scores = rng.uniform(0.5, 5.0, size=len(edges))

        for dims in (2, 3):
            for score_dtype in (np.float32, np.float64):
                with self.subTest(dims=dims, score_dtype=score_dtype.__name__):
                    scores = base_scores.astype(score_dtype)
                    conn_arr = np.column_stack((edges, scores))
                    params = {
                        **BASE_LAYOUT_PARAMS,
                        "MAX_STEPS": 20,
                        "LAYOUT_SEED": 42,
                        "LAYOUT_DIMENSIONS": dims,
                    }
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        pos_arr, box_arr = ssn_engine.calculate_layout(conn_arr, n_nodes, params)
                        pos_tup, box_tup = ssn_engine.calculate_layout((edges, scores), n_nodes, params)
                    np.testing.assert_array_equal(pos_tup, pos_arr)
                    self.assertEqual(box_tup, box_arr)

        # Empty tuple matches empty ndarray; mismatched lengths raise ValueError.
        empty_arr = np.empty((0, 3), dtype=np.float64)
        empty_tup = (np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.float32))
        params_empty = {**BASE_LAYOUT_PARAMS, "LAYOUT_SEED": 42}
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            p_arr, b_arr = ssn_engine.calculate_layout(empty_arr, 6, params_empty)
            p_tup, b_tup = ssn_engine.calculate_layout(empty_tup, 6, params_empty)
        np.testing.assert_array_equal(p_tup, p_arr)
        self.assertEqual(b_tup, b_arr)
        with self.assertRaises(ValueError):
            ssn_engine._unpack_connectivity((edges, base_scores[:-1]))

    def test_singleton_packing_determinism_and_separation_2d_and_3d(self):
        rng = np.random.default_rng(1234)
        # Two 4-node components plus 25 isolated singletons.
        n_nodes = 33
        edges = np.array([[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [6, 7]], dtype=np.int32)
        singleton_ids = np.arange(8, n_nodes)

        for dims, pack_fn in (
            (2, ssn_engine.pack_components_to_grid),
            (3, ssn_engine.pack_components_to_voxels),
        ):
            pos = rng.uniform(-100.0, 100.0, size=(n_nodes, dims)).astype(np.float32)
            for geom in ("Square", "Circle"):
                with self.subTest(dims=dims, geometry=geom):
                    with redirect_stdout(io.StringIO()):
                        pos1, box1 = pack_fn(pos.copy(), edges, n_nodes, 20.0, 10.0, geom)
                        pos2, box2 = pack_fn(pos.copy(), edges, n_nodes, 20.0, 10.0, geom)
                    np.testing.assert_array_equal(pos1, pos2)
                    self.assertEqual(box1, box2)
                    self.assertTrue(np.isfinite(pos1).all())

                    # Every singleton lands on its own distinct cell (no aliasing from shared template).
                    s_pos = pos1[singleton_ids]
                    diffs = s_pos[:, None, :] - s_pos[None, :, :]
                    dists = np.linalg.norm(diffs, axis=-1)
                    np.fill_diagonal(dists, np.inf)
                    self.assertGreaterEqual(float(dists.min()), 20.0 - 1e-4)

            # All-singletons network (0 edges) is also deterministic and non-overlapping.
            all_single_pos = rng.uniform(-50.0, 50.0, size=(20, dims)).astype(np.float32)
            empty_edges = np.empty((0, 2), dtype=np.int32)
            with redirect_stdout(io.StringIO()):
                p_a, b_a = pack_fn(all_single_pos.copy(), empty_edges, 20, 20.0, 10.0, "Square")
                p_b, b_b = pack_fn(all_single_pos.copy(), empty_edges, 20, 20.0, 10.0, "Square")
            np.testing.assert_array_equal(p_a, p_b)
            self.assertEqual(b_a, b_b)
            diffs = p_a[:, None, :] - p_a[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1)
            np.fill_diagonal(dists, np.inf)
            self.assertGreaterEqual(float(dists.min()), 20.0 - 1e-4)


if __name__ == "__main__":
    unittest.main()
