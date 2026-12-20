"""Cache_Manifest: cache selection from settings, manifest identity and
compatibility hashing, canonical cache-folder names, network metadata and
schema validation, manifest discovery, cache paths, HDF5 cache validation,
and the Viewer reloading a generated cache only when its manifest binds it."""
import json
import os
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import Cache_Manifest
from desktop.Viewer_State import resolve_selected_cache
from tests.layout_fixtures import (  # noqa: E402
    HeadlessSettingsFixture,
    make_compatibility,
    make_manifest,
    settings_document,
    write_inputs,
)


def write_network(path, model_name, network_type="alignment"):
    """An empty network with the datasets ``network_type`` requires."""
    required = {
        "alignment": ("seq_lens", "i", "j", "l_score", "l_len", "g_score", "g_len"),
        "blast": ("i", "j", "score"),
    }[network_type]
    with h5py.File(path, "w") as network:
        network.attrs["model_name"] = model_name
        network.create_dataset("headers", data=[b"A"])
        for dataset in required:
            network.create_dataset(dataset, data=[])


class CacheSelectionTests(unittest.TestCase):
    def test_default_and_legacy_cache_paths_preserve_canonical_naming(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            network_path = root / "network.h5"
            with h5py.File(network_path, "w") as network:
                network.attrs["model_name"] = "model"
                network.create_dataset("headers", data=[b"A"])
                network.create_dataset("seq_lens", data=[1])
                for dataset in (
                    "i",
                    "j",
                    "l_score",
                    "l_len",
                    "g_score",
                    "g_len",
                ):
                    network.create_dataset(dataset, data=[])

            settings = SimpleNamespace(
                SAVED_LAYOUT_DIR=str(root / "layouts"),
                TARGET_CACHE_PATH=None,
                TARGET_CACHE_FILE=None,
                NODE_FASTA_FILE=str(root / "set.fasta"),
                SEQUENCES_FILE="",
                INPUT_HDF5=str(network_path),
                ALIGNMENT_SCORE="global",
                NORM_MODE="alignment_length",
                UMAP_MODE=False,
                UMAP_NEIGHBORS=15,
                TOP_EDGE_PERCENT=None,
                SIMILARITY_THRESHOLD=0.4,
            )

            cache_path = resolve_selected_cache(settings)
            self.assertEqual(
                pathlib.Path(cache_path).name,
                "version_00.h5",
            )
            self.assertEqual(
                pathlib.Path(cache_path).parent.name,
                "set_[model]_SSN",
            )
            self.assertFalse(settings.INPUT_IS_EVALUE)

            settings.TARGET_CACHE_FILE = "saved_layout.h5"
            legacy_path = resolve_selected_cache(settings)
            self.assertEqual(pathlib.Path(legacy_path).name, "saved_layout.h5")

            # LAYOUT_DIMENSIONS selects the generator's "_3D" folder, and the
            # keyword overrides it, which is how opt_vr finds the 2D fallback.
            settings.TARGET_CACHE_FILE = None
            settings.LAYOUT_DIMENSIONS = 3
            self.assertEqual(
                pathlib.Path(resolve_selected_cache(settings)).parent.name,
                "set_[model]_SSN_3D",
            )
            self.assertEqual(
                pathlib.Path(
                    resolve_selected_cache(settings, layout_dimensions=2)
                ).parent.name,
                "set_[model]_SSN",
            )

    def test_explicit_relative_path_resolves_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            settings = SimpleNamespace(
                SAVED_LAYOUT_DIR=str(root / "layouts"),
                TARGET_CACHE_PATH="chosen/layout.h5",
            )
            cache_path = resolve_selected_cache(settings)
            self.assertEqual(
                pathlib.Path(cache_path),
                root / "layouts" / "chosen" / "layout.h5",
            )

            settings.TARGET_CACHE_PATH = "../escape.h5"
            with self.assertRaises(Cache_Manifest.CacheManifestError):
                resolve_selected_cache(settings)


class ManifestIdentityTests(unittest.TestCase):
    def test_v2_workspace_manifest_rejects_legacy_v1_and_accepts_v2(self):
        current = make_compatibility(umap_mode=True)
        self.assertEqual(
            current,
            {
                "sequence_sha256": "a" * 64,
                "network_sha256": "b" * 64,
                "layout_mode": "umap",
            },
        )
        manifest = make_manifest(current)
        self.assertEqual(manifest["schema_version"], Cache_Manifest.WORKSPACE_MANIFEST_SCHEMA_VERSION)
        self.assertEqual(Cache_Manifest.validate_manifest(manifest, current), manifest)
        for bad_version in (None, 1, "2"):
            legacy = dict(manifest)
            if bad_version is None:
                legacy.pop("schema_version", None)
            else:
                legacy["schema_version"] = bad_version
            with self.assertRaises(Cache_Manifest.CacheManifestError):
                Cache_Manifest.validate_manifest(legacy, current)

    def test_physics_compatibility_has_strict_v2_three_field_key(self):
        expected = {
            "sequence_sha256": "a" * 64,
            "network_sha256": "b" * 64,
            "layout_mode": "physics",
        }
        self.assertEqual(make_compatibility(), expected)

    def test_file_hash_uses_contents_not_name_or_location(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            first = pathlib.Path(temp_dir) / "first.bin"
            second_dir = pathlib.Path(temp_dir) / "elsewhere"
            second_dir.mkdir()
            second = second_dir / "renamed.bin"
            first.write_bytes(b"identical bytes")
            second.write_bytes(b"identical bytes")

            self.assertEqual(
                Cache_Manifest.calculate_file_sha256(first),
                Cache_Manifest.calculate_file_sha256(second),
            )
            second.write_bytes(b"changed bytes")
            self.assertNotEqual(
                Cache_Manifest.calculate_file_sha256(first),
                Cache_Manifest.calculate_file_sha256(second),
            )

    def test_manifest_id_excludes_informational_fields(self):
        compatibility = make_compatibility()
        first = make_manifest(compatibility, "first.fasta", "first.h5")
        second = make_manifest(compatibility, "renamed.fasta", "renamed.h5")

        self.assertEqual(first["manifest_id"], second["manifest_id"])
        self.assertNotEqual(first["created_at_utc"], "")
        self.assertEqual(first["schema_version"], 2)

    def test_workspace_identity_collapses_edge_filters_and_separates_layout_modes(self):
        threshold = make_compatibility(similarity_threshold=0.4)
        different_threshold = make_compatibility(similarity_threshold=0.5)
        top_percent = make_compatibility(top_edge_percent=1.0)
        umap = make_compatibility(
            umap_mode=True,
            umap_neighbors=25,
            top_edge_percent=2.0,
            similarity_threshold=0.8,
        )
        same_umap = make_compatibility(
            umap_mode=True,
            umap_neighbors=10,
            top_edge_percent=None,
            similarity_threshold=0.1,
        )
        pacmap = make_compatibility(
            umap_mode=True,
            layout_method="pacmap",
            pacmap_neighbors=10,
        )

        # In v2 workspaces, all SSN edge filters share one folder identity; UMAP/PaCMAP are separate.
        self.assertEqual(
            Cache_Manifest.calculate_manifest_id(threshold),
            Cache_Manifest.calculate_manifest_id(different_threshold),
        )
        self.assertEqual(threshold, top_percent)
        self.assertEqual(umap, same_umap)
        self.assertNotEqual(
            Cache_Manifest.calculate_manifest_id(threshold),
            Cache_Manifest.calculate_manifest_id(umap),
        )
        self.assertNotEqual(
            Cache_Manifest.calculate_manifest_id(umap),
            Cache_Manifest.calculate_manifest_id(pacmap),
        )

    def test_blast_ignores_alignment_score_and_normalization(self):
        first = Cache_Manifest.build_compatibility(
            "a" * 64,
            "b" * 64,
            "blast",
            alignment_score="global",
            normalization="alignment_length",
            similarity_threshold=10,
        )
        second = Cache_Manifest.build_compatibility(
            "a" * 64,
            "b" * 64,
            "blast",
            alignment_score="local",
            normalization="longer_sequence",
            similarity_threshold=10.0,
        )
        self.assertEqual(first, second)

    def test_canonical_name_uses_authoritative_network_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            network_path = pathlib.Path(temp_dir) / "example_[wrong]_network.h5"
            with h5py.File(network_path, "w") as network:
                network.attrs["model_name"] = "model"
                network.create_dataset("headers", data=[b"Alpha"])
                network.create_dataset("seq_lens", data=[1])
                for dataset in (
                    "i",
                    "j",
                    "l_score",
                    "l_len",
                    "g_score",
                    "g_len",
                ):
                    network.create_dataset(dataset, data=[])

            name = Cache_Manifest.build_canonical_cache_name(
                "Input_Files/Sequence_Sets/example.fasta",
                network_path,
                "alignment",
                alignment_score="global",
                normalization="alignment_length",
                umap_mode=False,
                top_edge_percent=None,
                similarity_threshold=0.4,
            )
        self.assertEqual(
            name,
            "example_[model]_SSN",
        )

    def test_next_cache_version_filename_uses_simple_numbering(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = pathlib.Path(temp_dir)
            self.assertEqual(
                Cache_Manifest.next_cache_version_filename(folder),
                "version_00.h5",
            )
            (folder / "version_00.h5").touch()
            (folder / "VERSION_03.H5").touch()
            (folder / "old-folder_ver.99.h5").touch()
            (folder / "version_notes.h5").touch()
            self.assertEqual(
                Cache_Manifest.next_cache_version_filename(folder),
                "version_04.h5",
            )

    def test_version_gaps_and_occupied_directory_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            (root / "version_03.h5").write_bytes(b"cache")
            (root / "version_04.h5").mkdir()
            self.assertEqual(Cache_Manifest.next_cache_version_filename(root), "version_05.h5")

    def test_default_folder_adds_identity_suffix_for_canonical_collision(self):
        current_compatibility = make_compatibility()
        current_manifest = make_manifest(current_compatibility)
        incompatible_manifest = make_manifest(
            make_compatibility(sequence_hash="c" * 64)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            canonical = root / "readable-cache-name"
            Cache_Manifest.write_manifest_atomic(canonical, incompatible_manifest)

            resolved = pathlib.Path(
                Cache_Manifest.resolve_default_cache_folder(
                    root, canonical.name, current_compatibility
                )
            )
            expected_suffix = current_manifest["manifest_id"][:8]
            self.assertEqual(
                resolved.name, f"{canonical.name}_[{expected_suffix}]"
            )
            self.assertEqual(
                Cache_Manifest.read_manifest(canonical)["manifest_id"],
                incompatible_manifest["manifest_id"],
            )

            Cache_Manifest.write_manifest_atomic(resolved, current_manifest)
            self.assertEqual(
                pathlib.Path(
                    Cache_Manifest.resolve_default_cache_folder(
                        root, canonical.name, current_compatibility
                    )
                ),
                resolved,
            )


class DefaultFolderLeftoverTests(unittest.TestCase):
    """A folder with no manifest is free unless it holds something that is the user's."""

    def resolve(self, root, allowed=()):
        return pathlib.Path(
            Cache_Manifest.resolve_default_cache_folder(
                root, "name", make_compatibility(), allowed_names=allowed
            )
        )

    def test_folders_holding_only_leftovers_and_staged_files_are_reused(self):
        cases = {
            "empty": [],
            "finder": [".DS_Store"],
            "apple double": ["._set.fasta", ".DS_Store"],
            "explorer": ["Thumbs.db", "DESKTOP.INI"],
            "interrupted run": ["set.fasta", ".cache.h5.abc.partial"],
        }
        for label, names in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as temp_dir:
                root = pathlib.Path(temp_dir)
                (root / "name").mkdir()
                for name in names:
                    (root / "name" / name).write_text("x", encoding="utf-8")
                self.assertEqual(self.resolve(root, ("set.fasta",)), root / "name")

    def test_folders_with_data_a_manifest_or_a_subfolder_stay_taken(self):
        for names in (["notes.txt"], ["version_00.h5", ".DS_Store"], ["set.fasta"], ["cache_manifest.json"]):
            with self.subTest(names), tempfile.TemporaryDirectory() as temp_dir:
                root = pathlib.Path(temp_dir)
                (root / "name").mkdir()
                for name in names:
                    (root / "name" / name).write_text("x", encoding="utf-8")
                self.assertNotEqual(self.resolve(root), root / "name")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            (root / "name" / "inner").mkdir(parents=True)
            self.assertNotEqual(self.resolve(root), root / "name")


class ManifestDiscoveryTests(unittest.TestCase):
    def test_zero_one_renamed_and_duplicate_matches(self):
        compatibility = make_compatibility()
        manifest = make_manifest(compatibility)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            self.assertEqual(
                Cache_Manifest.find_matching_manifest_folders(root, compatibility),
                [],
            )

            renamed = root / "user-renamed-folder"
            Cache_Manifest.write_manifest_atomic(renamed, manifest)
            matches = Cache_Manifest.find_matching_manifest_folders(
                root, compatibility
            )
            self.assertEqual([pathlib.Path(item["folder"]).name for item in matches], ["user-renamed-folder"])

            duplicate = root / "another-copy"
            Cache_Manifest.write_manifest_atomic(duplicate, manifest)
            matches = Cache_Manifest.find_matching_manifest_folders(
                root, compatibility
            )
            self.assertEqual(len(matches), 2)

    def test_nested_malformed_and_mismatching_manifests_are_ignored(self):
        compatibility = make_compatibility()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            nested = root / "outer" / "nested"
            Cache_Manifest.write_manifest_atomic(
                nested, make_manifest(compatibility)
            )
            malformed = root / "malformed"
            malformed.mkdir()
            (malformed / Cache_Manifest.MANIFEST_FILENAME).write_text(
                "{not json", encoding="utf-8"
            )
            mismatch = root / "mismatch"
            Cache_Manifest.write_manifest_atomic(
                mismatch,
                make_manifest(make_compatibility(network_hash="c" * 64)),
            )

            self.assertEqual(
                Cache_Manifest.find_matching_manifest_folders(root, compatibility),
                [],
            )

    def test_manifest_tampering_is_rejected(self):
        manifest = make_manifest(make_compatibility())
        manifest["compatibility"]["layout_mode"] = "umap"
        with self.assertRaisesRegex(
            Cache_Manifest.CacheManifestError, "Manifest ID"
        ):
            Cache_Manifest.validate_manifest(manifest)


class CanonicalCacheNameTests(unittest.TestCase):
    """build_canonical_cache_name / build_workspace_folder_name produces
    ``<sequence_stem>_[<network_label>]_<SSN|UMAP|PaCMAP>[_3D]``."""

    def canonical_name(self, model_name, network_type="alignment",
                       sequence_path="d/my set.fasta", **settings):
        with tempfile.TemporaryDirectory() as temp_dir:
            network_path = pathlib.Path(temp_dir) / "network.h5"
            write_network(network_path, model_name, network_type)
            return Cache_Manifest.build_canonical_cache_name(
                sequence_path, network_path, network_type, **settings
            )

    def test_alignment_name_uses_sanitized_model_label_and_ssn_tag(self):
        self.assertEqual(
            self.canonical_name(
                "esm/c:300m", alignment_score="local",
                normalization="average_sequence", top_edge_percent=12.5,
                similarity_threshold=0.3,
            ),
            "my set_[esm_c_300m]_SSN",
        )

    def test_umap_and_pacmap_names_use_method_and_3d_tags(self):
        self.assertEqual(
            self.canonical_name(
                "esm/c:300m", alignment_score="local",
                normalization="average_sequence", umap_mode=True,
                umap_neighbors=15, top_edge_percent=12.5,
                similarity_threshold=0.3,
            ),
            "my set_[esm_c_300m]_UMAP",
        )
        self.assertEqual(
            self.canonical_name(
                "esm/c:300m", umap_mode=True, layout_method="pacmap",
                pacmap_neighbors=10,
            ),
            "my set_[esm_c_300m]_PaCMAP",
        )
        self.assertEqual(
            self.canonical_name(
                "esm/c:300m", umap_mode=True, layout_method="pacmap",
                layout_dimensions=3,
            ),
            "my set_[esm_c_300m]_PaCMAP_3D",
        )

    def test_blast_name_uses_workspace_ssn_tag_regardless_of_threshold(self):
        for threshold in (1e-5, 10, None, "", "None"):
            with self.subTest(threshold=threshold):
                self.assertEqual(
                    self.canonical_name(
                        "BLAST", "blast", sequence_path="set.fasta",
                        alignment_score="global",
                        normalization="alignment_length",
                        similarity_threshold=threshold,
                    ),
                    "set_[BLAST]_SSN",
                )


def write_blast_network(path, search_program=None, score_kind=None):
    """An empty BLAST network, with search_program and score_kind recorded when given."""
    write_network(path, "BLAST", "blast")
    with h5py.File(path, "a") as network:
        if search_program is not None:
            network.attrs["search_program"] = search_program
        if score_kind is not None:
            network.attrs["score_kind"] = score_kind


class DiamondCacheLabelTests(unittest.TestCase):
    """Imported DIAMOND networks keep model_name BLAST but name their caches [DIAMOND]."""

    def name(self, search_program, *, legacy=False, network_type="blast"):
        with tempfile.TemporaryDirectory() as temp_dir:
            network_path = pathlib.Path(temp_dir) / "network.h5"
            if network_type == "blast":
                write_blast_network(network_path, search_program)
            else:
                write_network(network_path, "esm2", "alignment")
                with h5py.File(network_path, "a") as network:
                    network.attrs["search_program"] = search_program
            return Cache_Manifest.build_canonical_cache_name(
                "set.fasta", network_path, network_type, similarity_threshold=10,
                legacy_model_label=legacy,
            )

    def test_only_a_recorded_diamond_search_changes_the_label(self):
        # h5py reads plain bytes back as str; only fixed-length strings stay bytes.
        for program, label in (
            ("DIAMOND", "DIAMOND"), (np.bytes_(b"DIAMOND"), "DIAMOND"), (" DIAMOND ", "DIAMOND"),
            ("BLASTP", "BLAST"), ("Unknown", "BLAST"), (None, "BLAST"),
            ("diamond", "BLAST"), (np.int64(7), "BLAST"),
        ):
            with self.subTest(program=program):
                self.assertEqual(self.name(program), f"set_[{label}]_SSN")

    def test_legacy_label_and_alignment_networks_keep_the_model_name(self):
        self.assertEqual(self.name("DIAMOND", legacy=True), "set_[BLAST]_SSN")
        self.assertEqual(self.name("DIAMOND", network_type="alignment"), "set_[esm2]_SSN")

    def test_label_helper_reads_paths_and_open_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            network_path = pathlib.Path(temp_dir) / "network.h5"
            write_blast_network(network_path, "DIAMOND")
            self.assertEqual(Cache_Manifest.network_name_label(network_path), "DIAMOND")
            with h5py.File(network_path, "r") as network:
                self.assertEqual(Cache_Manifest.network_name_label(network), "DIAMOND")
            write_network(network_path, "esm/c:300m")
            self.assertEqual(Cache_Manifest.network_name_label(network_path), "esm_c_300m")

    def test_label_matches_what_the_importer_records(self):
        from utilities.BLAST_Tabular import DIAMOND_PROGRAM, SearchHeader
        self.assertEqual(Cache_Manifest.DIAMOND_SEARCH_PROGRAM, DIAMOND_PROGRAM)
        self.assertEqual(SearchHeader(program=DIAMOND_PROGRAM).network_tag, "DIAMOND")

    def test_selection_by_name_resolves_diamond_workspace_folder(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            write_blast_network(root / "network.h5", "DIAMOND")
            layouts = root / "layouts"
            settings = SimpleNamespace(
                SAVED_LAYOUT_DIR=str(layouts), TARGET_CACHE_PATH=None, TARGET_CACHE_FILE=None,
                NODE_FASTA_FILE=str(root / "set.fasta"), SEQUENCES_FILE="", INPUT_HDF5=str(root / "network.h5"),
                ALIGNMENT_SCORE="global", NORM_MODE="alignment_length", UMAP_MODE=False, UMAP_NEIGHBORS=15,
                TOP_EDGE_PERCENT=None, SIMILARITY_THRESHOLD=10.0,
            )

            def folder(**kwargs):
                return pathlib.Path(resolve_selected_cache(settings, **kwargs)).parent.name

            self.assertEqual(folder(), "set_[DIAMOND]_SSN")
            self.assertEqual(folder(layout_dimensions=3), "set_[DIAMOND]_SSN_3D")


class DiamondCacheReuseTests(HeadlessSettingsFixture, unittest.TestCase):
    """A layout job finds compatible v2 workspace folders by manifest, whatever their folder is called."""

    def test_new_diamond_caches_get_the_label_and_renamed_folders_are_reused(self):
        write_inputs(self.root)
        network = self.root / "network.h5"
        network.unlink()
        with h5py.File(network, "w") as handle:
            handle.attrs["model_name"] = "BLAST"
            handle.attrs["search_program"] = "DIAMOND"
            handle.create_dataset("headers", data=np.asarray(["Alpha_Beta", "Gamma_Delta"], dtype=object),
                                  dtype=h5py.string_dtype("utf-8"))
            handle.create_dataset("i", data=np.asarray([0], dtype=np.uint16))
            handle.create_dataset("j", data=np.asarray([1], dtype=np.uint16))
            handle.create_dataset("score", data=np.asarray([50.0], dtype=np.float32))
        document = settings_document(self.root)
        document["output"]["CACHE_NAME_MODE"] = "auto"

        first = pathlib.Path(self.generate(document).cache_path)
        self.assertEqual(first.parent.name, "set_[DIAMOND]_SSN")

        # Renaming a v2 workspace folder preserves its manifest match.
        renamed = first.parent.with_name("set_[BLAST]_SSN")
        first.parent.rename(renamed)
        second = pathlib.Path(self.generate(document).cache_path)
        self.assertEqual(second, renamed / "version_01.h5")
        self.assertFalse(first.parent.exists())

    def test_efi_networks_get_their_own_label_and_name_their_kind_in_the_manifest(self):
        write_inputs(self.root)
        network = self.root / "network.h5"
        network.unlink()
        with h5py.File(network, "w") as handle:
            handle.attrs["model_name"] = "BLAST"
            handle.attrs["score_kind"] = "efi_alignment_score"
            handle.create_dataset("headers", data=np.asarray(["Alpha_Beta", "Gamma_Delta"], dtype=object),
                                  dtype=h5py.string_dtype("utf-8"))
            handle.create_dataset("i", data=np.asarray([0], dtype=np.uint16))
            handle.create_dataset("j", data=np.asarray([1], dtype=np.uint16))
            handle.create_dataset("score", data=np.asarray([25.3], dtype=np.float32))
        document = settings_document(self.root)
        document["output"]["CACHE_NAME_MODE"] = "auto"

        cache = pathlib.Path(self.generate(document).cache_path)

        self.assertEqual(cache.parent.name, "set_[BLAST-EFI]_SSN")
        manifest = Cache_Manifest.read_manifest(cache.parent)
        self.assertEqual(manifest["score_kind"], "efi_alignment_score")
        self.assertEqual(manifest["network_type"], "blast")


class NetworkMetadataTests(unittest.TestCase):
    """model_name selects the network type, and the type the required datasets."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "network.h5"

    def test_model_name_must_be_present_nonblank_utf8_text(self):
        # A fixed-length string attribute reads back as bytes. h5py decodes a
        # variable-length one with surrogateescape, so its invalid UTF-8 reads
        # back as lone surrogates (b"\xff" as "\udcff") rather than failing.
        for model_name, message in ((None, "missing the required root attribute 'model_name'"),
                                    ("  ", "blank required root attribute 'model_name'"),
                                    (np.bytes_(b"\xff"), "'model_name' attribute that is not valid UTF-8"),
                                    (7, "non-text 'model_name' attribute")):
            with self.subTest(model_name=model_name):
                write_network(self.path, "model")
                with h5py.File(self.path, "a") as network:
                    del network.attrs["model_name"]
                    if model_name is not None:
                        network.attrs["model_name"] = model_name
                with self.assertRaisesRegex(Cache_Manifest.NetworkMetadataError, message):
                    Cache_Manifest.read_network_metadata(self.path)
        with self.subTest(model_name="variable-length b'\\xff'"):
            write_network(self.path, "model")
            with h5py.File(self.path, "a") as network:
                network.attrs.create("model_name", b"\xff", dtype=h5py.string_dtype(encoding="utf-8"))
            with h5py.File(self.path, "r") as network:
                self.assertEqual(network.attrs["model_name"], "\udcff")
                for source in (self.path, network):
                    with self.assertRaisesRegex(Cache_Manifest.NetworkMetadataError,
                                                "'model_name' attribute that is not valid UTF-8"):
                        Cache_Manifest.read_network_metadata(source)

    def test_blast_model_name_is_trimmed_and_case_insensitive(self):
        write_network(self.path, " Blast ", "blast")
        metadata = Cache_Manifest.validate_network_schema(self.path, "blast")
        self.assertEqual(metadata, Cache_Manifest.NetworkMetadata("Blast", "blast"))
        write_network(self.path, "blast-like model")
        self.assertEqual(
            Cache_Manifest.validate_network_schema(self.path).network_type, "alignment"
        )

    def test_missing_datasets_of_the_declared_type_are_listed(self):
        write_network(self.path, "model")
        with h5py.File(self.path, "a") as network:
            del network["l_len"]
        with self.assertRaisesRegex(
            Cache_Manifest.NetworkMetadataError,
            r"model_name='model' \(alignment\) but is missing required dataset\(s\): l_len\.",
        ):
            Cache_Manifest.validate_network_schema(self.path)

    def test_expected_type_must_match_the_declared_type(self):
        write_network(self.path, "model")
        with self.assertRaisesRegex(
            Cache_Manifest.NetworkMetadataError,
            "declares network type 'alignment' through model_name='model', "
            "not the expected type 'blast'",
        ):
            Cache_Manifest.validate_network_schema(self.path, "blast")


class EfiScoreKindTests(unittest.TestCase):
    """A network of EFI alignment scores says so in score_kind; E-value ones need not."""

    EFI = "efi_alignment_score"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.path = self.root / "network.h5"

    def test_metadata_reads_the_score_kind_and_defaults_to_evalue(self):
        for kind, expected in (
            (None, "evalue"), ("evalue", "evalue"), (self.EFI, self.EFI),
            (f" {self.EFI} ", self.EFI), (np.bytes_(self.EFI.encode()), self.EFI),
        ):
            with self.subTest(kind=kind):
                write_blast_network(self.path, score_kind=kind)
                metadata = Cache_Manifest.read_network_metadata(self.path)
                self.assertEqual(metadata.score_kind, expected)
                self.assertEqual(metadata.network_type, "blast")
        write_blast_network(self.path)
        with h5py.File(self.path, "r") as network:
            self.assertEqual(
                Cache_Manifest.validate_network_schema(network).score_kind, "evalue"
            )
        # An embedding network has no score kind, whatever its attributes say.
        write_network(self.path, "esm2")
        with h5py.File(self.path, "a") as network:
            network.attrs["score_kind"] = self.EFI
        self.assertEqual(Cache_Manifest.read_network_metadata(self.path).score_kind, "evalue")

    def test_an_unsupported_score_kind_is_refused_by_name(self):
        write_blast_network(self.path, score_kind="bit_score")
        with self.assertRaisesRegex(
            Cache_Manifest.NetworkMetadataError,
            r"unsupported 'score_kind' attribute 'bit_score'; expected one of "
            r"evalue, efi_alignment_score",
        ):
            Cache_Manifest.read_network_metadata(self.path)

    def test_kinds_match_what_the_tools_record(self):
        from utilities import BLAST_Tabular

        self.assertEqual(Cache_Manifest.SCORE_KIND_EVALUE, BLAST_Tabular.SCORE_METRIC_EVALUE)
        self.assertEqual(Cache_Manifest.SCORE_KIND_EFI, BLAST_Tabular.SCORE_METRIC_EFI)
        self.assertEqual(Cache_Manifest.SCORE_KINDS, BLAST_Tabular.SCORE_METRICS)

    def label(self, search_program=None, score_kind=None, **kwargs):
        write_blast_network(self.path, search_program, score_kind)
        return Cache_Manifest.network_name_label(self.path, **kwargs)

    def test_efi_networks_add_efi_to_the_label_and_evalue_labels_are_unchanged(self):
        self.assertEqual(self.label(), "BLAST")
        self.assertEqual(self.label("DIAMOND"), "DIAMOND")
        self.assertEqual(self.label("BLASTP", "evalue"), "BLAST")
        self.assertEqual(self.label(score_kind=self.EFI), "BLAST-EFI")
        self.assertEqual(self.label("DIAMOND", self.EFI), "DIAMOND-EFI")
        self.assertEqual(self.label("BLASTP", self.EFI), "BLAST-EFI")
        write_blast_network(self.path, "DIAMOND", self.EFI)
        with h5py.File(self.path, "r") as network:
            self.assertEqual(Cache_Manifest.network_name_label(network), "DIAMOND-EFI")
        write_network(self.path, "esm/c:300m")
        self.assertEqual(Cache_Manifest.network_name_label(self.path), "esm_c_300m")

    def test_canonical_names_follow_the_label_and_efi_has_no_legacy_name(self):
        def name(*, legacy=False, **kwargs):
            write_blast_network(self.path, **kwargs)
            return Cache_Manifest.build_canonical_cache_name(
                "set.fasta", self.path, "blast", similarity_threshold=10,
                legacy_model_label=legacy,
            )

        self.assertEqual(name(), "set_[BLAST]_SSN")
        self.assertEqual(name(search_program="DIAMOND"), "set_[DIAMOND]_SSN")
        self.assertEqual(name(score_kind=self.EFI), "set_[BLAST-EFI]_SSN")
        self.assertEqual(
            name(search_program="DIAMOND", score_kind=self.EFI), "set_[DIAMOND-EFI]_SSN"
        )
        # The E-value fallback to the model_name label must never reach an E-value folder.
        self.assertEqual(name(legacy=True), "set_[BLAST]_SSN")
        self.assertEqual(
            name(legacy=True, search_program="DIAMOND", score_kind=self.EFI),
            "set_[BLAST-EFI]_SSN",
        )

    def test_v2_workspace_identities_are_keyed_strictly_by_hashes_and_layout_mode(self):
        physics_compat = Cache_Manifest.build_workspace_compatibility(
            "a" * 64, "b" * 64, umap_mode=False, layout_dimensions=2
        )
        umap_compat = Cache_Manifest.build_workspace_compatibility(
            "a" * 64, "b" * 64, umap_mode=True, layout_method="umap", layout_dimensions=2
        )
        pacmap_compat = Cache_Manifest.build_workspace_compatibility(
            "a" * 64, "b" * 64, umap_mode=True, layout_method="pacmap", layout_dimensions=2
        )
        self.assertEqual(
            Cache_Manifest.build_compatibility(
                "a" * 64, "b" * 64, "blast", similarity_threshold=10
            ),
            physics_compat,
        )
        self.assertEqual(
            Cache_Manifest.build_compatibility(
                "a" * 64, "b" * 64, "alignment", alignment_score="global",
                normalization="alignment_length", top_edge_percent=12.5,
            ),
            physics_compat,
        )
        self.assertEqual(
            Cache_Manifest.build_compatibility(
                "a" * 64, "b" * 64, "blast", umap_mode=True, umap_neighbors=15
            ),
            umap_compat,
        )
        self.assertEqual(
            len({
                Cache_Manifest.calculate_manifest_id(physics_compat),
                Cache_Manifest.calculate_manifest_id(umap_compat),
                Cache_Manifest.calculate_manifest_id(pacmap_compat),
            }),
            3,
        )

    def test_efi_score_kind_is_validated_and_stored_on_manifest(self):
        with self.assertRaisesRegex(Cache_Manifest.CacheManifestError, "Unsupported score kind"):
            Cache_Manifest.build_compatibility("a" * 64, "b" * 64, "blast", score_kind="bits")
        compat = Cache_Manifest.build_workspace_compatibility("a" * 64, "b" * 64)
        manifest = Cache_Manifest.build_workspace_manifest(
            {"basename": "set.fasta", "size_bytes": 10, "sha256": "a" * 64},
            {"basename": "net.h5", "size_bytes": 20, "sha256": "b" * 64},
            compat,
            network_type="blast",
            score_kind=self.EFI,
        )
        self.assertEqual(manifest["score_kind"], self.EFI)
        self.assertEqual(Cache_Manifest.validate_manifest(manifest, compat), manifest)

    def test_manifest_for_files_takes_the_kind_from_the_network(self):
        sequence = self.root / "set.fasta"
        sequence.write_text(">A\nAAAA\n", encoding="utf-8")
        for kind, expected in ((None, "evalue"), ("evalue", "evalue"), (self.EFI, self.EFI)):
            with self.subTest(kind=kind):
                write_blast_network(self.path, score_kind=kind)
                manifest = Cache_Manifest.build_manifest_for_files(
                    sequence, self.path, similarity_threshold=10
                )
                self.assertEqual(manifest["score_kind"], expected)
                self.assertEqual(manifest["network_type"], "blast")

    def test_selection_by_name_finds_efi_folders_and_never_an_evalue_one(self):
        write_blast_network(self.path, "DIAMOND", self.EFI)
        layouts = self.root / "layouts"
        settings = SimpleNamespace(
            SAVED_LAYOUT_DIR=str(layouts), TARGET_CACHE_PATH=None, TARGET_CACHE_FILE=None,
            NODE_FASTA_FILE=str(self.root / "set.fasta"), SEQUENCES_FILE="", INPUT_HDF5=str(self.path),
            ALIGNMENT_SCORE="global", NORM_MODE="alignment_length", UMAP_MODE=False, UMAP_NEIGHBORS=15,
            TOP_EDGE_PERCENT=None, SIMILARITY_THRESHOLD=10.0,
        )

        def folder():
            return pathlib.Path(resolve_selected_cache(settings)).parent.name

        self.assertEqual(folder(), "set_[DIAMOND-EFI]_SSN")
        # The folders of the E-value network of the same set are not this network's.
        (layouts / "set_[BLAST]_SSN").mkdir(parents=True)
        (layouts / "set_[DIAMOND]_SSN").mkdir()
        self.assertEqual(folder(), "set_[DIAMOND-EFI]_SSN")


class CachePathAndHdf5Tests(unittest.TestCase):
    def test_node_render_order_requires_complete_integer_permutation(self):
        np.testing.assert_array_equal(
            Cache_Manifest.validate_node_render_order([2, 0, 1], 3),
            [2, 0, 1],
        )
        for invalid in ([0, 0, 2], [0, 1, 3], [0, 1], [0.0, 1.0, 2.0]):
            with self.subTest(invalid=invalid), self.assertRaises(
                Cache_Manifest.CacheManifestError
            ):
                Cache_Manifest.validate_node_render_order(invalid, 3)

    def test_relative_cache_path_round_trip_and_traversal_rejection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            folder = root / "cache-folder"
            folder.mkdir()
            relative = Cache_Manifest.relative_cache_path(
                root, folder, "layout.h5"
            )
            self.assertEqual(
                pathlib.Path(
                    Cache_Manifest.resolve_relative_cache_path(root, relative)
                ),
                folder / "layout.h5",
            )
            for unsafe in ("../layout.h5", "folder/../layout.h5", "layout.h5"):
                with self.assertRaises(Cache_Manifest.CacheManifestError):
                    Cache_Manifest.resolve_relative_cache_path(root, unsafe)

    def test_valid_cache_requires_binding_headers_and_finite_positions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = pathlib.Path(temp_dir) / "layout.h5"
            headers = ["A", "B"]
            with h5py.File(cache_path, "w") as cache:
                cache.attrs["cache_manifest_id"] = "d" * 64
                cache.create_dataset(
                    "headers",
                    data=np.asarray(headers, dtype=object),
                    dtype=h5py.string_dtype("utf-8"),
                )
                cache.create_dataset(
                    "positions", data=np.asarray([[0.0, 1.0], [2.0, 3.0]])
                )

            with h5py.File(cache_path, "r") as cache:
                cached_headers, positions = Cache_Manifest.validate_cache_hdf5(
                    cache, headers, "d" * 64
                )
            self.assertEqual(cached_headers, headers)
            self.assertEqual(positions.shape, (2, 2))

            with h5py.File(cache_path, "r+") as cache:
                cache["positions"][1, 0] = np.nan
            with h5py.File(cache_path, "r") as cache:
                with self.assertRaisesRegex(
                    Cache_Manifest.CacheManifestError, "invalid coordinates"
                ):
                    Cache_Manifest.validate_cache_hdf5(
                        cache, headers, "d" * 64
                    )

    def test_legacy_and_wrong_header_cache_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = pathlib.Path(temp_dir) / "layout.h5"
            with h5py.File(cache_path, "w") as cache:
                cache.create_dataset(
                    "headers",
                    data=np.asarray(["B", "A"], dtype=object),
                    dtype=h5py.string_dtype("utf-8"),
                )
                cache.create_dataset("positions", data=np.zeros((2, 2)))
            with h5py.File(cache_path, "r") as cache:
                with self.assertRaisesRegex(
                    Cache_Manifest.CacheManifestError, "folder manifest"
                ):
                    Cache_Manifest.validate_cache_hdf5(
                        cache, ["A", "B"], "d" * 64
                    )

            with h5py.File(cache_path, "r+") as cache:
                cache.attrs["cache_manifest_id"] = "d" * 64
            with h5py.File(cache_path, "r") as cache:
                with self.assertRaisesRegex(
                    Cache_Manifest.CacheManifestError, "node order"
                ):
                    Cache_Manifest.validate_cache_hdf5(
                        cache, ["A", "B"], "d" * 64
                    )


class ViewerCacheIntegrationTests(unittest.TestCase):
    def test_new_cache_and_manifest_are_reloaded_only_when_bound(self):
        import Layout_Engine_SSN as layout_engine
        import EMAPSSN_Viewer

        with tempfile.TemporaryDirectory() as temp_dir:
            fasta_path = pathlib.Path(temp_dir) / "set.fasta"
            network_path = pathlib.Path(temp_dir) / "network_[model]_network.h5"
            layout_root = pathlib.Path(temp_dir) / "layouts"
            relative_cache = os.path.join("target", "layout.h5")
            fasta_path.write_text(
                ">Alpha??__Beta\nAA\n>Gamma##Delta\nCC\n",
                encoding="utf-8",
            )
            with h5py.File(network_path, "w") as network:
                string_dtype = h5py.string_dtype("utf-8")
                network.attrs["model_name"] = "model"
                network.create_dataset(
                    "headers",
                    data=np.asarray(
                        ["Alpha_Beta", "Gamma_Delta"], dtype=object
                    ),
                    dtype=string_dtype,
                )
                network.create_dataset("i", data=np.asarray([0], dtype=np.uint16))
                network.create_dataset("j", data=np.asarray([1], dtype=np.uint16))
                network.create_dataset(
                    "seq_lens", data=np.asarray([2, 2], dtype=np.uint16)
                )
                for name in ("g_score", "l_score"):
                    network.create_dataset(
                        name, data=np.asarray([10], dtype=np.float32)
                    )
                for name in ("g_len", "l_len"):
                    network.create_dataset(
                        name, data=np.asarray([2], dtype=np.uint16)
                    )

            settings = {
                "SAVED_LAYOUT_DIR": str(layout_root),
                "TARGET_CACHE_PATH": relative_cache,
                "TARGET_CACHE_MODE": "existing",
                "NODE_FASTA_FILE": str(fasta_path),
                "SEQUENCES_FILE": str(fasta_path),
                "INPUT_HDF5": str(network_path),
                "ALIGNMENT_REFERENCE": "",
                "MSA_FILE": "",
                "ALIGNMENT_SCORE": "global",
                "NORM_MODE": "alignment_length",
                "UMAP_MODE": False,
                "UMAP_NEIGHBORS": 15,
                "TOP_EDGE_PERCENT": None,
                "SIMILARITY_THRESHOLD": 0.1,
                "BOX_SCALE": 2.0,
            }
            expected_positions = np.asarray(
                [[0.0, 0.0], [1.0, 1.0]], dtype=np.float32
            )
            preexisting_cache_folder = layout_root / "target"
            preexisting_cache_folder.mkdir(parents=True)
            (preexisting_cache_folder / fasta_path.name).write_bytes(
                fasta_path.read_bytes()
            )
            from Layout_Cache_Generator import LayoutGenerationSettings, generate_layout_cache
            from types import SimpleNamespace
            gen_settings = LayoutGenerationSettings.from_namespace(
                SimpleNamespace(**settings),
                cache_filename="layout.h5",
                target_cache_path=str(layout_root / "target" / "layout.h5"),
            )
            with mock.patch.object(
                layout_engine,
                "calculate_layout",
                return_value=(expected_positions, 10.0),
            ):
                generate_layout_cache(gen_settings)

            # load_and_simulate also sets CACHE_MANIFEST_ID and INPUT_IS_EVALUE.
            with mock.patch.multiple(EMAPSSN_Viewer.cfg, create=True, CACHE_MANIFEST_ID=None,
                                     INPUT_IS_EVALUE=False, **settings):
                created = EMAPSSN_Viewer.MainViewer.__new__(EMAPSSN_Viewer.MainViewer)
                created.load_and_simulate()

            self.assertEqual(
                created.full_headers, ["Alpha_Beta", "Gamma_Delta"]
            )
            self.assertEqual(created.sequences_map["Alpha_Beta"], "AA")
            np.testing.assert_array_equal(created.node_render_order, [0, 1])

            cache_path = layout_root / "target" / "layout.h5"
            manifest_path = (
                layout_root / "target" / Cache_Manifest.MANIFEST_FILENAME
            )
            self.assertTrue(cache_path.exists())
            self.assertTrue(manifest_path.exists())
            fasta_backup_path = layout_root / "target" / fasta_path.name
            self.assertTrue(fasta_backup_path.exists())
            self.assertEqual(
                fasta_backup_path.read_text(encoding="utf-8"),
                ">Alpha_Beta\nAA\n>Gamma_Delta\nCC\n",
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            with h5py.File(cache_path, "r") as cache:
                self.assertEqual(
                    cache.attrs["cache_manifest_id"], manifest["manifest_id"]
                )

            with h5py.File(cache_path, "r+") as cache:
                cache.create_dataset(
                    "node_render_order", data=np.asarray([1, 0], dtype=np.int32)
                )

            # load_and_simulate also sets CACHE_MANIFEST_ID and INPUT_IS_EVALUE.
            with mock.patch.multiple(EMAPSSN_Viewer.cfg, create=True, CACHE_MANIFEST_ID=None,
                                     INPUT_IS_EVALUE=False, **settings):
                loaded = EMAPSSN_Viewer.MainViewer.__new__(EMAPSSN_Viewer.MainViewer)
                loaded.load_and_simulate()
            np.testing.assert_allclose(loaded.pos, expected_positions)
            np.testing.assert_array_equal(loaded.node_render_order, [1, 0])


class WorkspaceManifestV2Tests(unittest.TestCase):
    """v2 workspace compatibility, folder naming, collision disambiguation, and v1 isolation."""

    def test_resolve_layout_mode_all_six_modes_and_validation(self):
        self.assertEqual(Cache_Manifest.resolve_layout_mode(False, "umap", 2), "physics")
        self.assertEqual(Cache_Manifest.resolve_layout_mode(False, "pacmap", 2), "physics")
        self.assertEqual(Cache_Manifest.resolve_layout_mode(True, "umap", 2), "umap")
        self.assertEqual(Cache_Manifest.resolve_layout_mode(True, "pacmap", 2), "pacmap")
        self.assertEqual(Cache_Manifest.resolve_layout_mode(False, "umap", 3), "physics_3d")
        self.assertEqual(Cache_Manifest.resolve_layout_mode(True, "umap", 3), "umap_3d")
        self.assertEqual(Cache_Manifest.resolve_layout_mode(True, "pacmap", 3), "pacmap_3d")
        with self.assertRaises(Cache_Manifest.CacheManifestError):
            Cache_Manifest.resolve_layout_mode(False, "umap", 4)
        with self.assertRaises(Cache_Manifest.CacheManifestError):
            Cache_Manifest.resolve_layout_mode(False, "umap", True)
        with self.assertRaises(Cache_Manifest.CacheManifestError):
            Cache_Manifest.resolve_layout_mode(True, "tsne", 2)

    def test_workspace_folder_naming_covers_all_methods_dims_and_network_types(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            cases = (
                ("ankh_large", "alignment", None, None, False, "umap", 2, "seq_[ankh_large]_SSN"),
                ("ankh_large", "alignment", None, None, True, "umap", 2, "seq_[ankh_large]_UMAP"),
                ("ankh_large", "alignment", None, None, True, "pacmap", 2, "seq_[ankh_large]_PaCMAP"),
                ("ankh_large", "alignment", None, None, False, "umap", 3, "seq_[ankh_large]_SSN_3D"),
                ("ankh_large", "alignment", None, None, True, "umap", 3, "seq_[ankh_large]_UMAP_3D"),
                ("ankh_large", "alignment", None, None, True, "pacmap", 3, "seq_[ankh_large]_PaCMAP_3D"),
                ("BLAST", "blast", None, None, False, "umap", 2, "seq_[BLAST]_SSN"),
                ("BLAST", "blast", "DIAMOND", None, True, "umap", 2, "seq_[DIAMOND]_UMAP"),
                ("BLAST", "blast", None, "efi_alignment_score", False, "umap", 2, "seq_[BLAST-EFI]_SSN"),
                ("BLAST", "blast", "DIAMOND", "efi_alignment_score", True, "pacmap", 3, "seq_[DIAMOND-EFI]_PaCMAP_3D"),
            )
            for idx, (model, net_type, prog, kind, umap_mode, method, dims, expected) in enumerate(cases):
                with self.subTest(expected=expected):
                    net_path = root / f"net_{idx}.h5"
                    if net_type == "blast":
                        write_blast_network(net_path, search_program=prog, score_kind=kind)
                    else:
                        write_network(net_path, model, "alignment")
                    actual = Cache_Manifest.build_workspace_folder_name(
                        "seq.fasta", net_path, umap_mode=umap_mode, layout_method=method, layout_dimensions=dims
                    )
                    self.assertEqual(actual, expected)

    def test_legacy_v1_folders_are_never_matched_or_overwritten(self):
        compat = Cache_Manifest.build_workspace_compatibility("a" * 64, "b" * 64, umap_mode=False)
        v2_manifest = make_manifest(compat)
        # Legacy v1 manifests lacked schema_version (or had schema_version == 1) and extra keys.
        v1_compat = {
            "sequence_sha256": "a" * 64,
            "network_sha256": "b" * 64,
            "network_type": "alignment",
            "alignment_score": "global",
            "normalization": "alignment_length",
            "layout_mode": "physics",
            "edge_filter": {"mode": "similarity_threshold", "value": 0.4},
        }
        v1_no_ver = {
            "manifest_id": Cache_Manifest.calculate_manifest_id(v1_compat),
            "created_at_utc": "2026-01-01T00:00:00Z",
            "inputs": {
                "sequence": {"basename": "set.fasta", "size_bytes": 10, "sha256": "a" * 64},
                "network": {"basename": "net.h5", "size_bytes": 20, "sha256": "b" * 64},
            },
            "compatibility": v1_compat,
        }
        v1_explicit = {**v1_no_ver, "schema_version": 1}

        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            legacy_a = root / "set_[model]_SSN"
            legacy_b = root / "legacy_v1_explicit"
            legacy_a.mkdir()
            legacy_b.mkdir()
            (legacy_a / Cache_Manifest.MANIFEST_FILENAME).write_text(json.dumps(v1_no_ver), encoding="utf-8")
            (legacy_b / Cache_Manifest.MANIFEST_FILENAME).write_text(json.dumps(v1_explicit), encoding="utf-8")
            before_a = (legacy_a / Cache_Manifest.MANIFEST_FILENAME).read_bytes()

            # Discovery strictly skips all v1 folders.
            self.assertEqual(Cache_Manifest.find_matching_workspace_folders(root, compat), [])
            self.assertEqual(Cache_Manifest.find_matching_manifest_folders(root, compat), [])

            # Resolving default folder disambiguates instead of touching the legacy v1 folder.
            resolved = pathlib.Path(
                Cache_Manifest.resolve_default_cache_folder(root, "set_[model]_SSN", compat)
            )
            self.assertEqual(resolved.name, f"set_[model]_SSN_[{v2_manifest['manifest_id'][:8]}]")
            Cache_Manifest.ensure_manifest(resolved, v2_manifest)
            self.assertEqual((legacy_a / Cache_Manifest.MANIFEST_FILENAME).read_bytes(), before_a)

            matches = Cache_Manifest.find_matching_workspace_folders(root, compat)
            self.assertEqual([pathlib.Path(m["folder"]) for m in matches], [resolved])
            # ensure_manifest is idempotent on matching v2 folder and rejects incompatible manifest.
            self.assertEqual(Cache_Manifest.ensure_manifest(resolved, v2_manifest)["manifest_id"], v2_manifest["manifest_id"])
            other = make_manifest(Cache_Manifest.build_workspace_compatibility("a" * 64, "b" * 64, umap_mode=True))
            with self.assertRaises(Cache_Manifest.CacheManifestError):
                Cache_Manifest.ensure_manifest(resolved, other)


class SessionConfigAndInspectionTests(unittest.TestCase):
    """Self-describing session_config_json, constant-time inspect_layout_cache, and list_workspace_caches."""

    def test_build_session_config_includes_tab1_tab2_and_excludes_tab3_tab4(self):
        from desktop.Viewer_State import (
            DIRECTORY_PROFILE_DEFAULTS,
            PHYSICS_PROFILE_DEFAULTS,
            VISUAL_PROFILE_DEFAULTS,
        )

        self.assertEqual(
            set(Cache_Manifest.SESSION_PHYSICS_KEYS),
            {*PHYSICS_PROFILE_DEFAULTS.keys(), "LAYOUT_SEED"},
        )
        noisy_physics = {
            **PHYSICS_PROFILE_DEFAULTS,
            "SPRING_K": 12.5,
            "PACKING_GEOMETRY": "Circle",
            "LAYOUT_SEED": 99,
            # Inject Tab 3 & Tab 4 keys that MUST be stripped:
            "NODE_SIZE": 20,
            "BACKGROUND_COLOR": "#000000",
            "FASTA_DIR": "/tmp/fastas",
            "SAVED_LAYOUT_DIR": "/tmp/layouts",
        }
        sc = Cache_Manifest.build_session_config(
            layout_dimensions=2,
            layout_method="ssn",
            network_file="Input_Files/Networks_EValues/set_[ankh_large]_network.h5",
            network_sha256="b" * 64,
            network_label="ankh_large",
            network_type="alignment",
            msa_file="Input_Files/Multiple_Alignments/aln.h5",
            embedding_file="Embeddings/emb.h5",
            alignment_score="local",
            normalization="shorter_sequence",
            alignment_reference_id="XP_001",
            alignment_offset=9,
            top_edge_percent=10.0,
            similarity_threshold=0.5,  # cleared when top_edge_percent is active
            min_occupancy_percent=15.0,
            physics=noisy_physics,
            node_count=100,
            edge_count=500,
            has_clusters=True,
            has_groups=False,
        )
        self.assertEqual(sc["schema_version"], Cache_Manifest.SESSION_CONFIG_SCHEMA_VERSION)
        self.assertEqual(sc["layout_method"], "ssn")
        self.assertEqual(sc["top_edge_percent"], 10.0)
        self.assertIsNone(sc["similarity_threshold"])
        self.assertEqual(sc["alignment_score"], "local")
        self.assertEqual(sc["normalization"], "shorter_sequence")
        self.assertEqual(sc["alignment_reference_id"], "XP_001")
        self.assertEqual(sc["alignment_offset"], 9)
        self.assertEqual(sc["physics"]["SPRING_K"], 12.5)
        self.assertEqual(sc["physics"]["PACKING_GEOMETRY"], "Circle")
        self.assertEqual(sc["physics"]["LAYOUT_SEED"], 99)
        self.assertEqual(set(sc["physics"].keys()), set(Cache_Manifest.SESSION_PHYSICS_KEYS))
        serialized = json.dumps(sc)
        for forbidden in (*VISUAL_PROFILE_DEFAULTS.keys(), *DIRECTORY_PROFILE_DEFAULTS.keys()):
            self.assertNotIn(forbidden, serialized)

        # BLAST clears alignment_score/normalization; UMAP/PaCMAP clear SSN cutoffs.
        blast_sc = Cache_Manifest.build_session_config(
            network_type="blast", network_label="BLAST", alignment_score="local",
            normalization="shorter_sequence", similarity_threshold=1e-20,
        )
        self.assertIsNone(blast_sc["alignment_score"])
        self.assertIsNone(blast_sc["normalization"])
        self.assertEqual(Cache_Manifest.format_session_summary_label(blast_sc), "BLAST · Score 1e-20")

        umap_sc = Cache_Manifest.build_session_config(
            network_type="blast", umap_mode=True, layout_method="umap", umap_neighbors=15, top_edge_percent=10.0,
        )
        self.assertIsNone(umap_sc["top_edge_percent"])
        self.assertIsNone(umap_sc["similarity_threshold"])
        self.assertEqual(Cache_Manifest.format_session_summary_label(umap_sc), "UMAP k=15")

        pacmap_sc = Cache_Manifest.build_session_config(
            network_type="blast", umap_mode=True, layout_method="pacmap", pacmap_neighbors=10,
        )
        self.assertEqual(Cache_Manifest.format_session_summary_label(pacmap_sc), "PaCMAP k=10")
        self.assertEqual(Cache_Manifest.format_session_summary_label(sc), "local · Shorter Seq · Top 10%")

    def test_inspect_layout_cache_never_reads_datasets_and_checks_input_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            msa_dir = root / "Input_Files" / "Multiple_Alignments"
            embed_dir = root / "Embeddings"
            net_dir = root / "Input_Files" / "Networks_EValues"
            msa_dir.mkdir(parents=True)
            embed_dir.mkdir(parents=True)
            net_dir.mkdir(parents=True)
            (msa_dir / "aln.h5").write_bytes(b"msa")
            (net_dir / "net.h5").write_bytes(b"net")

            sc = Cache_Manifest.build_session_config(
                layout_dimensions=2,
                layout_method="ssn",
                network_file="Input_Files/Networks_EValues/net.h5",
                network_sha256="b" * 64,
                network_label="ankh_large",
                network_type="alignment",
                msa_file="$input_file$/Multiple_Alignments/aln.h5",
                embedding_file="missing_emb.h5",
                alignment_score="local",
                normalization="shorter_sequence",
                top_edge_percent=10.0,
                node_count=4,
                edge_count=6,
                has_clusters=True,
                has_groups=True,
            )
            cache_path = root / "version_00.h5"
            with h5py.File(cache_path, "w") as hf:
                hf.attrs["cache_manifest_id"] = "c" * 64
                Cache_Manifest.write_cache_session_config_attrs(hf, sc, layout_dimensions=2)
                hf.create_dataset("headers", data=[b"A", b"B", b"C", b"D"])
                hf.create_dataset("positions", data=np.zeros((4, 2), dtype=np.float32))
                hf.create_dataset("connectivity", data=np.zeros((6, 2), dtype=np.int32))
                hf.create_dataset("edge_scores", data=np.ones(6, dtype=np.float32))
                hf.create_dataset("colors", data=np.ones((4, 4), dtype=np.float32))
                hf.create_dataset("cluster_labels", data=np.array([0, 0, 1, 1], dtype=np.int32))
                hf.create_dataset("group_labels", data=json.dumps([["g1"], [], [], []]))

            directories = {
                "INPUT_FILE_DIR": str(root / "Input_Files"),
                "MSA_DIR": str(msa_dir),
                "EMBED_DIR": str(embed_dir),
                "HDF5_DIR": str(net_dir),
            }
            # Strictly forbid any Dataset.__getitem__ array read during constant-time inspection!
            with mock.patch.object(
                h5py.Dataset,
                "__getitem__",
                side_effect=AssertionError("inspect_layout_cache must never read dataset arrays"),
            ):
                info = Cache_Manifest.inspect_layout_cache(
                    cache_path, project_root=root, directories=directories
                )

            self.assertEqual(info["filename"], "version_00.h5")
            self.assertEqual(info["manifest_id"], "c" * 64)
            self.assertEqual(info["layout_dimensions"], 2)
            self.assertEqual(info["node_count"], 4)
            self.assertEqual(info["edge_count"], 6)
            self.assertTrue(info["has_clusters"])
            self.assertTrue(info["has_groups"])
            self.assertIs(info["msa_exists"], True)
            self.assertIs(info["embedding_exists"], False)
            self.assertIs(info["network_exists"], True)
            self.assertEqual(info["summary_label"], "local · Shorter Seq · Top 10%")
            self.assertEqual(Cache_Manifest.read_cache_session_config(cache_path), sc)

    def test_list_workspace_caches_sorts_newest_first_and_skips_reserved_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = pathlib.Path(temp_dir)
            (folder / "metadata.h5").write_bytes(b"reserved")
            (folder / "notes.txt").write_text("ignore", encoding="utf-8")
            older = folder / "version_00.h5"
            newer = folder / "custom.h5"
            for path, top in ((older, 5.0), (newer, 10.0)):
                with h5py.File(path, "w") as hf:
                    sc = Cache_Manifest.build_session_config(
                        alignment_score="local", normalization="shorter_sequence", top_edge_percent=top,
                    )
                    Cache_Manifest.write_cache_session_config_attrs(hf, sc, layout_dimensions=2)
                    hf.create_dataset("positions", data=np.zeros((2, 2), dtype=np.float32))
            os.utime(older, ns=(1_000_000_000, 1_000_000_000))
            os.utime(newer, ns=(2_000_000_000, 2_000_000_000))

            listed = Cache_Manifest.list_workspace_caches(folder)
            self.assertEqual([item["filename"] for item in listed], ["custom.h5", "version_00.h5"])
            self.assertEqual(listed[0]["summary_label"], "local · Shorter Seq · Top 10%")
            self.assertEqual(listed[1]["summary_label"], "local · Shorter Seq · Top 5%")


class ViewerStateOverrideHelpersTests(unittest.TestCase):
    """Auto-fill mapping, override diff detection, edge-config diffing, and provenance overrides."""

    def test_session_config_autofill_and_override_diff_detection(self):
        from desktop.Viewer_State import (
            compute_cache_overrides,
            edge_settings_differ_from_session,
            extract_viewer_overrides_payload,
            session_config_to_viewer_settings,
        )

        sc = Cache_Manifest.build_session_config(
            layout_method="ssn",
            network_type="alignment",
            msa_file="Input_Files/Multiple_Alignments/aln.h5",
            alignment_score="local",
            normalization="shorter_sequence",
            alignment_reference_id="XP_1",
            alignment_offset=4,
            top_edge_percent=10.0,
            min_occupancy_percent=12.0,
            physics={"SPRING_K": 6.0, "PACKING_GEOMETRY": "Square", "LAYOUT_SEED": 42},
        )
        autofilled = session_config_to_viewer_settings(sc)
        self.assertEqual(autofilled["ALIGNMENT_SCORE"], "local")
        self.assertEqual(autofilled["NORM_MODE"], "shorter_sequence")
        self.assertEqual(autofilled["TOP_EDGE_PERCENT"], 10.0)
        self.assertIsNone(autofilled["SIMILARITY_THRESHOLD"])
        self.assertEqual(autofilled["SPRING_K"], 6.0)
        self.assertNotIn("NODE_SIZE", autofilled)
        self.assertNotIn("SAVED_LAYOUT_DIR", autofilled)

        # Identical values report zero overrides.
        self.assertEqual(compute_cache_overrides(autofilled, sc), {})
        self.assertFalse(edge_settings_differ_from_session(sc, autofilled))

        # Edit Tab 1 & Tab 2 fields and check override detection + launch payload.
        edited = dict(autofilled)
        edited["TOP_EDGE_PERCENT"] = None
        edited["SIMILARITY_THRESHOLD"] = 0.55
        edited["SPRING_K"] = 14.0
        edited["ALIGNMENT_OFFSET"] = 9
        diff = compute_cache_overrides(edited, sc)
        self.assertEqual(set(diff.keys()), {"TOP_EDGE_PERCENT", "SIMILARITY_THRESHOLD", "SPRING_K", "ALIGNMENT_OFFSET"})
        self.assertTrue(edge_settings_differ_from_session(sc, edited))

        payload = extract_viewer_overrides_payload(edited, sc)
        self.assertEqual(payload, {"TOP_EDGE_PERCENT": None, "SIMILARITY_THRESHOLD": 0.55, "SPRING_K": 14.0})

    def test_cross_pc_and_cross_os_path_resolution_and_missing_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            input_dir = root / "OneDrive_Local" / "Input_Files"
            msa_dir = input_dir / "Multiple_Alignments"
            net_dir = input_dir / "Networks_EValues"
            embed_dir = root / "OneDrive_Local" / "Embeddings"
            msa_dir.mkdir(parents=True)
            net_dir.mkdir(parents=True)
            embed_dir.mkdir(parents=True)
            local_msa = msa_dir / "family_aln_sparse.h5"
            local_embed = embed_dir / "family_ankh_embeddings.h5"
            local_net = net_dir / "family_network.h5"
            local_msa.write_bytes(b"msa")
            local_embed.write_bytes(b"emb")
            local_net.write_bytes(b"net")

            # Use Windows-style aliased subdirs to verify alias expansion with both slash styles.
            directories = {
                "INPUT_FILE_DIR": str(input_dir),
                "MSA_DIR": "$input_file$\\Multiple_Alignments",
                "HDF5_DIR": "$input_file$\\Networks_EValues",
                "EMBED_DIR": str(embed_dir),
            }

            # 1. Cross-PC Windows drive-letter mismatch (D:\OtherPC\... -> local E:\... / temp dir).
            win_msa = r"D:\OtherPC\OneDrive\Input_Files\Multiple_Alignments\family_aln_sparse.h5"
            win_embed = "D:/OtherPC/OneDrive/Embeddings/family_ankh_embeddings.h5"
            win_net = r"D:\OtherPC\OneDrive\Input_Files\Networks_EValues\family_network.h5"
            self.assertEqual(
                pathlib.Path(
                    Cache_Manifest.resolve_saved_input_path(
                        win_msa, default_dir_key="MSA_DIR", project_root=root, directories=directories
                    )
                ),
                local_msa.resolve(),
            )
            self.assertEqual(
                pathlib.Path(
                    Cache_Manifest.resolve_saved_input_path(
                        win_embed, default_dir_key="EMBED_DIR", project_root=root, directories=directories
                    )
                ),
                local_embed.resolve(),
            )
            self.assertEqual(
                pathlib.Path(
                    Cache_Manifest.resolve_saved_input_path(
                        win_net, default_dir_key="HDF5_DIR", project_root=root, directories=directories
                    )
                ),
                local_net.resolve(),
            )

            # 2. Cross-OS POSIX path on Windows AND Windows path on simulated POSIX host.
            posix_msa = "/Users/alice/OneDrive/Input_Files/Multiple_Alignments/family_aln_sparse.h5"
            posix_embed = "/Users/alice/OneDrive/Embeddings/family_ankh_embeddings.h5"
            self.assertEqual(
                pathlib.Path(
                    Cache_Manifest.resolve_saved_input_path(
                        posix_msa, default_dir_key="MSA_DIR", project_root=root, directories=directories
                    )
                ),
                local_msa.resolve(),
            )
            self.assertEqual(
                pathlib.Path(
                    Cache_Manifest.resolve_saved_input_path(
                        posix_embed, default_dir_key="EMBED_DIR", project_root=root, directories=directories
                    )
                ),
                local_embed.resolve(),
            )
            # Simulate a POSIX host where os.path.isabs('D:\\...') is False.
            real_isabs = os.path.isabs
            with mock.patch(
                "Cache_Manifest.os.path.isabs",
                side_effect=lambda p: False if str(p).startswith(("D:\\", "D:/")) else real_isabs(p),
            ):
                resolved_on_posix = Cache_Manifest.resolve_saved_input_path(
                    win_embed, default_dir_key="EMBED_DIR", project_root=root, directories=directories
                )
                self.assertEqual(pathlib.Path(resolved_on_posix), local_embed.resolve())
                missing_on_posix = Cache_Manifest.resolve_saved_input_path(
                    r"D:\OtherPC\Embeddings\genuinely_missing.h5",
                    default_dir_key="EMBED_DIR",
                    project_root=root,
                    directories=directories,
                )
                self.assertEqual(missing_on_posix, r"D:\OtherPC\Embeddings\genuinely_missing.h5")

            # 3. inspect_layout_cache reports exists=True for cross-PC files present locally,
            #    and exists=False for genuinely missing files (no false positives!).
            cache_present = root / "version_01.h5"
            sc_present = Cache_Manifest.build_session_config(
                layout_dimensions=2,
                layout_method="umap",
                network_file=win_net,
                msa_file=win_msa,
                embedding_file=win_embed,
            )
            with h5py.File(cache_present, "w") as hf:
                hf.attrs["cache_manifest_id"] = "c" * 64
                Cache_Manifest.write_cache_session_config_attrs(hf, sc_present, layout_dimensions=2)
                hf.create_dataset("positions", data=np.zeros((2, 2), dtype=np.float32))
            info_present = Cache_Manifest.inspect_layout_cache(
                cache_present, project_root=root, directories=directories
            )
            self.assertIs(info_present["msa_exists"], True)
            self.assertIs(info_present["embedding_exists"], True)
            self.assertIs(info_present["network_exists"], True)

            cache_missing = root / "version_missing.h5"
            sc_missing = Cache_Manifest.build_session_config(
                layout_dimensions=2,
                layout_method="umap",
                network_file=r"D:\OtherPC\Networks_EValues\deleted_net.h5",
                msa_file="/Users/alice/Multiple_Alignments/deleted_msa.h5",
                embedding_file="$embedding$/deleted_emb.h5",
            )
            with h5py.File(cache_missing, "w") as hf:
                hf.attrs["cache_manifest_id"] = "c" * 64
                Cache_Manifest.write_cache_session_config_attrs(hf, sc_missing, layout_dimensions=2)
                hf.create_dataset("positions", data=np.zeros((2, 2), dtype=np.float32))
            info_missing = Cache_Manifest.inspect_layout_cache(
                cache_missing, project_root=root, directories=directories
            )
            self.assertIs(info_missing["msa_exists"], False)
            self.assertIs(info_missing["embedding_exists"], False)
            self.assertIs(info_missing["network_exists"], False)

    def test_compute_cache_overrides_cross_pc_and_cross_os_equivalence(self):
        from desktop.Viewer_State import (
            compute_cache_overrides,
            session_config_to_viewer_settings,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            input_dir = root / "LocalPC" / "Input_Files"
            msa_dir = input_dir / "Multiple_Alignments"
            embed_dir = root / "LocalPC" / "Embeddings"
            alt_embed_dir = root / "AltEmbeddings"
            msa_dir.mkdir(parents=True)
            embed_dir.mkdir(parents=True)
            alt_embed_dir.mkdir(parents=True)
            local_msa = msa_dir / "family_aln.h5"
            local_embed = embed_dir / "family_emb.h5"
            alt_embed = alt_embed_dir / "family_emb.h5"
            local_msa.write_bytes(b"msa")
            local_embed.write_bytes(b"emb1")
            alt_embed.write_bytes(b"emb2")

            directories = {
                "INPUT_FILE_DIR": str(input_dir),
                "MSA_DIR": "$input_file$/Multiple_Alignments",
                "EMBED_DIR": str(embed_dir),
            }

            # Cache saved on another PC with raw D:\ and /Users/ paths.
            sc = Cache_Manifest.build_session_config(
                layout_method="umap",
                network_type="alignment",
                msa_file=r"D:\OtherPC\OneDrive\Input_Files\Multiple_Alignments\family_aln.h5",
                embedding_file="/Users/alice/OneDrive/Embeddings/family_emb.h5",
                alignment_score="global",
                normalization="alignment_length",
                umap_neighbors=15,
                umap_min_dist=0.1,
            )
            mapped = session_config_to_viewer_settings(
                sc, project_root=root, directories=directories
            )
            self.assertEqual(pathlib.Path(mapped["MSA_FILE"]), local_msa.resolve())
            self.assertEqual(pathlib.Path(mapped["EMBED_FILE"]), local_embed.resolve())

            # Config selects the local aliased MSA and local EMBED_DIR file -> ZERO false overrides!
            current = dict(mapped)
            current["MSA_FILE"] = "$input_file$/Multiple_Alignments/family_aln.h5"
            current["EMBED_FILE"] = str(local_embed).replace("\\", "/")
            self.assertEqual(
                compute_cache_overrides(current, sc, project_root=root, directories=directories),
                {},
            )

            # Selecting a different file or clearing the file DOES register an override.
            changed = dict(current)
            changed["EMBED_FILE"] = ""
            diff = compute_cache_overrides(changed, sc, project_root=root, directories=directories)
            self.assertEqual(set(diff.keys()), {"EMBED_FILE"})

            # Two genuinely distinct existing files with the same basename still register an override.
            sc_distinct = Cache_Manifest.build_session_config(
                layout_method="umap",
                network_type="alignment",
                msa_file="$input_file$/Multiple_Alignments/family_aln.h5",
                embedding_file=str(alt_embed),
                alignment_score="global",
                normalization="alignment_length",
                umap_neighbors=15,
                umap_min_dist=0.1,
            )
            diff_distinct = compute_cache_overrides(
                current, sc_distinct, project_root=root, directories=directories
            )
            self.assertEqual(set(diff_distinct.keys()), {"EMBED_FILE"})

            # Cross-PC genuinely missing file auto-filled into local MSA_DIR: no contradictory override,
            # while inspect_layout_cache still flags it missing.
            sc_missing = Cache_Manifest.build_session_config(
                layout_method="umap",
                network_type="alignment",
                msa_file=r"D:\OtherPC\Multiple_Alignments\absent_msa.h5",
                embedding_file="",
                alignment_score="global",
                normalization="alignment_length",
                umap_neighbors=15,
                umap_min_dist=0.1,
            )
            current_missing = session_config_to_viewer_settings(
                sc_missing, project_root=root, directories=directories
            )
            current_missing["MSA_FILE"] = "$input_file$/Multiple_Alignments/absent_msa.h5"
            self.assertEqual(
                compute_cache_overrides(
                    current_missing, sc_missing, project_root=root, directories=directories
                ),
                {},
            )


if __name__ == "__main__":
    unittest.main()
