# Copyright 2026 Xuebin Feng
# Author affiliation: University of Toronto
# SPDX-License-Identifier: Apache-2.0

"""Bounded, JSON-ready, read-only inspection of an EMAP-SSN Viewer."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import sys
import threading
import time
import uuid

import numpy as np

from desktop.Viewer_State import capture_cutoff_snapshot


class ViewerInspectionError(ValueError):
    """Raised when a bounded Viewer query is invalid."""


# The inspection actions the store answers itself; a plugin's snapshot part declares the others
# (web_ui.Plugin_Manager.WebPluginRegistry.register_snapshot_part).
INSPECTION_ACTIONS = frozenset({
    'get_summary', 'create_subset', 'get_residue_distribution', 'read_value', 'describe_fields', 'query_nodes',
    'summarize_subset',
})


def declared_parts(viewer):
    """The snapshot parts the Viewer's plugins declared, by name: {} for a Viewer without a registry."""
    registry = getattr(viewer, 'web_plugin_registry', None)
    return registry.snapshot_parts() if registry is not None else {}


def json_value(value):
    """Convert common scientific Python values into strict JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [json_value(item) for item in sorted(value, key=str)]
    if isinstance(value, Sequence):
        return [json_value(item) for item in value]

    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return json_value(item_method())
        except (TypeError, ValueError):
            pass
    list_method = getattr(value, "tolist", None)
    if callable(list_method):
        try:
            return json_value(list_method())
        except (TypeError, ValueError):
            pass
    return str(value)


def record_value(value):
    """Strict JSON without silently conflating non-finite measurements with null."""
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return {'nonfinite': 'NaN' if math.isnan(value) else 'Infinity' if value > 0 else '-Infinity'}
    return json_value(value)


def english_window_title(viewer):
    """The title MCP reports for the Viewer's window, or None without a window.

    It is English in every language: the window shows its title translated,
    and keeps the English one as inspection_window_title.
    """
    if getattr(viewer, "main_window", None) is None:
        return None
    return getattr(viewer, "inspection_window_title", None)


def embedding_overview(viewer, node_count):
    """What a snapshot reports about the Viewer's optional embedding (Embedding_Manager).

    available is whether commands that need it can run: a file is loaded and
    covers at least one node. Only the manifest is described; no vectors are read.
    """
    embedding = getattr(viewer, 'embedding', None)
    loaded = getattr(embedding, 'source', None) is not None
    mapping = np.asarray(getattr(embedding, 'viewer_to_emb', ()) if loaded else (), dtype=int)
    mapped = int((mapping >= 0).sum()) if mapping.shape == (node_count,) else 0
    failure = getattr(embedding, 'load_failure', None)
    return {
        'available': loaded and mapped > 0,
        'file': json_value(getattr(embedding, 'embed_file', None) or None),
        'model': json_value(getattr(embedding, 'model_name', None)),
        'dimension': json_value(getattr(embedding, 'width', None)),
        'saving_mode': json_value(getattr(embedding, 'saving_mode', None)),
        'mapped_nodes': mapped,
        'unmapped_nodes': node_count - mapped,
        'sequence_mismatches': len(getattr(embedding, 'mismatched_headers', ()) or ()) if loaded else 0,
        'load_failure': None if failure is None else str(failure),
    }


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def size_of(value):
    # Conservative accounting, including object-array referents and repeated strings.
    if isinstance(value, np.ndarray):
        return sys.getsizeof(value) + value.nbytes + (sum(size_of(x) for x in value.flat) if value.dtype.hasobject else 0)
    if isinstance(value, dict):
        return sys.getsizeof(value) + sum(size_of(k) + size_of(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return sys.getsizeof(value) + sum(size_of(x) for x in value)
    return sys.getsizeof(value)


class SnapshotStore:
    def __init__(self, max_bytes=256 * 1024**2, ttl=900, clock=time.monotonic):
        self.max_bytes, self.ttl, self.clock = max_bytes, ttl, clock
        self.items = OrderedDict()
        self.lock = threading.RLock()

    def capture(self, service, include_visual=False, include_alignment=False, parts=None):
        """Freeze the Viewer into a snapshot; ``parts`` is {part name: options} for the plugin parts it holds too."""
        # Called exclusively through the owning Qt thread.
        v = service._viewer
        declared = declared_parts(v)
        parts = dict(parts or {})
        for name in parts:
            if name not in declared:
                raise ViewerInspectionError(f'Unknown snapshot part: {name}')
        n = service._node_count()
        source = {'headers': getattr(v, 'full_headers', ()),
                  'metadata': {k: {'type': entry['type'], 'values': entry['values']} for k, entry in service._metadata().items()},
                  'visible': getattr(v, 'visible_mask', [True] * n),
                  'selected': service._selected_indices(n),
                  'clusters': getattr(v, 'cluster_labels', None), 'groups': getattr(v, 'group_labels', None)}
        source['inputs'] = service._input_paths()
        if include_visual:
            source['visual'] = {k: getattr(v, a, None) for k, a in {'position': 'pos', 'color': 'current_colors', 'size': 'current_sizes'}.items()}
        estimate = size_of(source) + n * 64 + 16384
        frozen_alignment = None
        if include_alignment:
            from desktop.Alignment_Snapshot import freeze_alignment, alignment_bytes
            try:
                frozen_alignment = freeze_alignment(v, self.max_bytes - estimate)
            except ValueError as error:
                raise ViewerInspectionError(str(error)) from error
            estimate += alignment_bytes(frozen_alignment)
        frozen_parts = {}
        for name, options in parts.items():
            try:
                frozen = declared[name].capture(v, dict(options), max(0, self.max_bytes - estimate))
            except ValueError as error:
                raise ViewerInspectionError(str(error)) from error
            charge = size_of(frozen)
            if estimate + charge > self.max_bytes:
                raise ViewerInspectionError(f'The {name} part exceeds the inspection memory budget.')
            frozen_parts[name] = frozen
            estimate += charge
        with self.lock:
            self._expire()
            if estimate > self.max_bytes:
                raise ViewerInspectionError('Snapshot exceeds inspection memory budget; reduce metadata before capturing.')
            while self.items and (len(self.items) >= 2 or sum(s['bytes'] for s in self.items.values()) + estimate > self.max_bytes):
                idle = next((key for key, item in self.items.items() if not item['active']), None)
                if idle is None:
                    raise ViewerInspectionError('Inspection snapshots are busy; retry capture when idle.')
                del self.items[idle]
            data = deepcopy(source)
            if frozen_alignment is not None:
                data['alignment_data'] = frozen_alignment
            alignment = getattr(v, 'alignment', None)
            mapping = getattr(alignment, 'viewer_to_aln', ())
            cutoff_snap = capture_cutoff_snapshot(v)
            from desktop.Viewer_State import knn_topology_layout, layout_method, PHYSICS_PROFILE_DEFAULTS
            cfg_obj = service._configuration
            active_mode = ('pacmap' if layout_method(cfg_obj) == 'pacmap' else 'umap') if knn_topology_layout(cfg_obj) else 'ssn'
            network_settings = {
                'layout_mode': active_mode,
                **{k: json_value(getattr(cfg_obj, k, None)) for k in (
                    'ALIGNMENT_SCORE', 'NORM_MODE', 'INPUT_IS_EVALUE',
                    'TOP_EDGE_PERCENT', 'SIMILARITY_THRESHOLD',
                    'UMAP_MODE', 'LAYOUT_METHOD', 'UMAP_NEIGHBORS', 'UMAP_MIN_DIST',
                    'PACMAP_NEIGHBORS', 'LAYOUT_SEED',
                )},
            }
            if active_mode == 'ssn':
                phys_getter = getattr(v, '_current_physics_settings_dict', None)
                phys_map = phys_getter() if callable(phys_getter) else {
                    k: getattr(cfg_obj, k, default) for k, default in PHYSICS_PROFILE_DEFAULTS.items()
                }
                network_settings['physics'] = {
                    k: json_value(phys_map.get(k)) for k in (
                        'LAYOUT_DEVICE_SELECTION', 'SPRING_K', 'COULOMB_K', 'COULOMB_CUTOFF',
                        'DAMPING', 'AUTO_DT', 'DT', 'RMSD_WINDOW', 'PACKING_GEOMETRY', 'PACKING_GRID_SIZE',
                    )
                }
            data['overview'] = {'session_id': getattr(v, 'inspection_session_id', None),
                'captured_at': datetime.now(timezone.utc).isoformat(), 'node_count': n,
                'inputs': data.pop('inputs'), 'loaded_edge_count': len(getattr(v, 'edges', ())),
                'window_title': english_window_title(v), 'window': service.window_state(),
                'active_threshold': json_value(getattr(v, 'current_slider_threshold', getattr(cfg_obj, 'SIMILARITY_THRESHOLD', None))),
                'slider_cutoff_active': cutoff_snap.active,
                'effective_edge_count': cutoff_snap.effective_edge_count,
                'threshold_comparison': '>= on viewer edge_scores',
                'visible_node_count': sum(bool(x) for x in data['visible']), 'selected_node_count': len(data['selected']),
                'sequence_available': bool(getattr(v, 'sequences_map', None)),
                'alignment': {'available': getattr(alignment, 'aln', None) is not None,
                              'mapped_nodes': sum(int(x) >= 0 for x in mapping),
                              'unmapped_nodes': n - sum(int(x) >= 0 for x in mapping),
                              'reference': json_value(getattr(alignment, 'resolved_ref_full', None)),
                              'requested_reference': json_value(getattr(v, 'active_reference', None)),
                              'offset': getattr(v, 'alignment_offset', 0)},
                'metadata_column_count': len(data['metadata']), 'provenance': {'status': 'unavailable'},
                'clustering_parameters': json_value(getattr(v, 'last_cluster_params', None)),
                'last_cluster_cutoff': json_value(getattr(v, 'last_cluster_cutoff', None)),
                'network_settings': network_settings,
                'capabilities': ['describe_fields', 'create_subset', 'summarize_subset', 'query_nodes', 'read_value']}
            from Viewer_Visual_State import visual_overview
            data['overview'].update(visual_overview(v, service._configuration))
            data['parts'] = frozen_parts
            data['overview']['parts'] = {}
            queries = {}
            labels = {}
            for name, part in declared.items():
                try:
                    shown = json_value(part.overview(v))
                except Exception as error:
                    shown = {'error': str(error)[:200]}
                if name in frozen_parts:
                    shown = dict(shown, captured=json_value(frozen_parts[name].get('summary')))
                    data['overview']['capabilities'].append(part.capability)
                    queries.update({query: (handler, frozen_parts[name]) for query, handler in part.queries.items()})
                    labels.update({namespace: (resolve, frozen_parts[name]) for namespace, resolve in part.labels.items()})
                else:
                    queries.update({query: (None, part.switch) for query in part.queries})
                    labels.update({namespace: (None, part.switch) for namespace in part.labels})
                data['overview']['parts'][name] = shown
            data['overview']['visual_fields_available'] = list(data.get('visual', {}))
            data['overview']['alignment']['captured'] = include_alignment
            data['overview']['embedding'] = embedding_overview(v, n)
            data['overview']['capabilities'] += ['get_residue_distribution', 'node_projection_v1', 'alignment_snapshots_v1', 'embedding_input_v1']
            if alignment is not None:
                data['overview']['inputs']['msa'] = json_value(getattr(alignment, 'msa_file', None))
            embedding = getattr(v, 'embedding', None)
            if getattr(embedding, 'embed_file', None) is not None:
                data['overview']['inputs']['embedding'] = json_value(embedding.embed_file)
            sid = uuid.uuid4().hex
            self.items[sid] = {'data': data, 'bytes': estimate, 'touched': self.clock(), 'subsets': data.setdefault('subsets', {}), 'active': 0, 'lock': threading.Lock(),
                               'queries': queries, 'labels': labels}
            return sid

    def _expire(self):
        for key in list(self.items):
            if not self.items[key]['active'] and self.clock() - self.items[key]['touched'] >= self.ttl:
                del self.items[key]

    def execute(self, action, snapshot_id, **args):
        with self.lock:
            self._expire()
            if snapshot_id not in self.items:
                raise ViewerInspectionError('Snapshot expired, evicted, or belongs to another Viewer; refresh with get_summary.')
            s = self.items[snapshot_id]
            s['touched'] = self.clock()
            self.items.move_to_end(snapshot_id)
            s['active'] += 1
        try:
            with s['lock']:
                return self._execute(s, action, snapshot_id, **args)
        finally:
            with self.lock:
                s['active'] -= 1
                s['touched'] = self.clock()

    @staticmethod
    def _label_providers(s, d):
        """The label namespaces plugins declared, resolved against this snapshot: {namespace: resolve(value)}.

        A namespace whose part the snapshot did not capture refuses, naming the argument that asks for the part.
        """
        providers = {}
        for namespace, (resolve, held) in s['labels'].items():
            if resolve is None:
                def refuse(value, namespace=namespace, switch=held):
                    raise ViewerInspectionError(f'Recapture get_summary with {switch}=true for #{namespace}:...# labels')
                providers[namespace] = refuse
            else:
                providers[namespace] = lambda value, resolve=resolve, held=held: resolve(held, d, value)
        return providers

    def _execute(self, s, action, sid, **args):
        budget = args.pop('max_bytes', 16384)
        if type(budget) is not int or not 1024 <= budget <= 65536:
            raise ViewerInspectionError('max_bytes must be 1024..65536')
        d = s['data']; n = d['overview']['node_count']
        base = {'snapshot_id': sid, 'population_size': n, 'exact': True}
        subset = args.pop('subset_id', None)
        if subset is not None and subset not in s['subsets']:
            raise ViewerInspectionError('Unknown subset for this snapshot')
        indices = s['subsets'][subset] if subset else range(n)
        base.update(subset_id=subset, matched_count=len(indices))
        if action == 'get_summary':
            result = dict(base, **d['overview'], complete=True)
            result['clusters'] = {'available': d['clusters'] is not None, 'noise_count': int(sum(x == -1 for x in d['clusters'])) if d['clusters'] is not None else 0,
                                  'count': len(set(d['clusters']) - {-1}) if d['clusters'] is not None else 0}
            result['groups'] = {'available': d['groups'] is not None, 'count': len({g for row in d['groups'] for g in row}) if d['groups'] is not None else 0}
            result['metadata_preview'] = [{'name': c, 'type': e['type']} for c, e in list(d['metadata'].items())[:5]]
            from utilities.Cache_Metadata import read_cache_metadata
            provenance = read_cache_metadata(result['inputs'].get('layout_cache'))
            result['provenance'] = {k: provenance.get(k) for k in ('status', 'cache_filename')}
            result['provenance']['cache_manifest_id'] = provenance.get('attributes', {}).get('cache_manifest_id')
            result['provenance']['generation_parameters'] = provenance.get('generation_parameters')
            result['provenance']['network_compatibility'] = (provenance.get('folder_manifest') or {}).get('compatibility')
            return self._fit(result, budget)
        if action == 'create_subset':
            scope = args.pop('scope'); expression = args.pop('expression', None)
            if scope not in ('all', 'visible', 'selected'):
                raise ViewerInspectionError('Invalid scope')
            if len(s['subsets']) >= 32:
                raise ViewerInspectionError('Snapshot subset limit reached; refresh snapshot')
            mask = np.ones(n, dtype=bool)
            if scope == 'visible': mask = np.asarray(d['visible'], dtype=bool).copy()
            if scope == 'selected':
                mask[:] = False; mask[d['selected']] = True
            if expression:
                import Command_Engine as ce
                tree = ce.parse_selection_expression(expression)
                def check(node):
                    if hasattr(node, 'kind') and node.kind not in ('string', 'metadata', 'label', 'selection', 'aa', 'aa_group'):
                        raise ViewerInspectionError('File predicates are not supported by read-only inspection')
                    if getattr(node, 'kind', None) in ('aa', 'aa_group') and 'alignment_data' not in d:
                        raise ViewerInspectionError('Recapture get_summary with include_alignment=true for residue predicates')
                    for key in ('operand', 'left', 'right'):
                        if hasattr(node, key): check(getattr(node, key))
                check(tree)
                selected = np.zeros(n, dtype=bool); selected[d['selected']] = True
                alignment = None; mapping = None; valid = None
                if 'alignment_data' in d:
                    from desktop.Alignment_Snapshot import adapter
                    alignment = adapter(d['alignment_data'])
                    mapping = d['alignment_data']['mapping']
                    valid = np.flatnonzero(mapping >= 0)
                try:
                    mask &= ce.evaluate_selection_expression(tree, mapping, valid, d['headers'], d['clusters'], d['groups'], alignment=alignment, metadata=d['metadata'], selection_mask=selected,
                                                             label_providers=self._label_providers(s, d))
                except ce.SelectionExpressionError as error:
                    raise ViewerInspectionError(str(error)) from error
            members = np.flatnonzero(mask)
            with self.lock:
                charge = size_of(members) + 256
                if sum(x['bytes'] for x in self.items.values()) + charge > self.max_bytes:
                    raise ViewerInspectionError('Subset exceeds snapshot memory budget')
                key = uuid.uuid4().hex; s['subsets'][key] = members; s['bytes'] += charge
            return self._fit(dict(base, subset_id=key, matched_count=len(members), complete=True), budget)
        if action == 'get_residue_distribution':
            from desktop.Alignment_Snapshot import distribution_rows
            if 'alignment_data' not in d:
                raise ViewerInspectionError('Recapture get_summary with include_alignment=true for residue distributions')
            alignment = d['alignment_data']
            positions = args.get('positions')
            if not isinstance(positions, list) or not 1 <= len(positions) <= 100 or any(not isinstance(p, str) or p not in alignment['labels'] for p in positions):
                raise ViewerInspectionError('positions must contain 1..100 known explicit displayed position labels')
            positions = list(dict.fromkeys(positions))
            group_by = args.get('group_by', 'none')
            if group_by not in ('none', 'cluster', 'group'):
                raise ViewerInspectionError('group_by must be none, cluster or group')
            if group_by != 'none' and d['clusters' if group_by == 'cluster' else 'groups'] is None:
                raise ViewerInspectionError('Requested membership data is unavailable in this snapshot')
            base.update(alignment={k: alignment[k] for k in ('reference', 'requested_reference', 'offset', 'msa')},
                        denominator_semantics='Mapped network nodes, including gaps; unmapped nodes excluded.',
                        overlapping_membership=group_by == 'group')
            return self._page(base, distribution_rows(alignment, indices, positions, group_by, d['clusters'], d['groups']), action, args, budget)
        if action == 'read_value':
            index = args['index']; field = args['field']; column = args.get('column')
            if not 0 <= index < n: raise ViewerInspectionError('Node index out of range')
            if field == 'node_id': value = str(d['headers'][index])
            elif field == 'groups': value = json_value(d['groups'][index]) if d['groups'] is not None else []
            elif field == 'metadata' and column in d['metadata']: value = record_value(d['metadata'][column]['values'][index])
            else: raise ViewerInspectionError('Unknown value field or metadata column')
            member_index = args.get('member_index')
            if member_index is not None:
                if field != 'groups' or not 0 <= member_index < len(value):
                    raise ViewerInspectionError('Group member_index out of range or used with another field')
                value = value[member_index]
            # JSON text slices also recover oversized individual membership strings exactly.
            text = encoded(value).decode('utf-8'); offset = args.get('offset', 0)
            if offset < 0: raise ViewerInspectionError('Negative offset')
            end = min(len(text), offset + args.get('limit', 2048))
            while True:
                result = dict(base, encoding='json_text', offset=offset, next_offset=end, total_characters=len(text), text=text[offset:end], complete=end >= len(text))
                if len(encoded(result)) <= budget: return result
                end = offset + (end-offset)//2
                if end == offset: raise ViewerInspectionError('Response budget too small')
        if action in s['queries']:
            handler, held = s['queries'][action]
            if handler is None:
                raise ViewerInspectionError(f'Recapture get_summary with {held}=true for {action}')
            return self._page(base, handler(held, d, indices, {k: v for k, v in args.items() if k not in ('cursor', 'limit')}), action, args, budget)
        columns = args.get('columns') or []
        if any(c not in d['metadata'] for c in columns): raise ViewerInspectionError('Unknown metadata column')
        if action == 'describe_fields':
            rows = ({'name': name, 'type': entry['type'], **self._counts(entry, range(n)), 'provenance': 'unavailable'} for name, entry in d['metadata'].items())
        elif action == 'query_nodes':
            fields = args.get('fields')
            allowed = {'index', 'node_id', 'visible', 'selected', 'cluster', 'groups', 'metadata', 'visual'}
            if fields is not None:
                if not isinstance(fields, list) or not fields or any(not isinstance(f, str) or f not in allowed for f in fields) or len(set(fields)) != len(fields):
                    raise ViewerInspectionError('fields must be a nonempty list of unique supported row fields')
                if (columns and 'metadata' not in fields) or (args.get('visual_fields') and 'visual' not in fields):
                    raise ViewerInspectionError('fields excludes a requested metadata or visual container')
            visual_fields = args.get('visual_fields') or []
            if any(f not in d.get('visual', {}) for f in visual_fields):
                raise ViewerInspectionError('Refresh get_summary with include_visual=true before requesting visual fields')
            def records():
                selected = set(d['selected'])
                for i in indices:
                    i = int(i)
                    yield {'index': i, 'node_id': json_value(d['headers'][i]), 'visible': bool(d['visible'][i]), 'selected': i in selected,
                           'cluster': json_value(d['clusters'][i]) if d['clusters'] is not None else None,
                           'groups': json_value(d['groups'][i]) if d['groups'] is not None else [],
                           'metadata': {c: record_value(d['metadata'][c]['values'][i]) for c in columns},
                           **({'visual': {f: json_value(d['visual'][f][i]) if d['visual'][f] is not None else None for f in visual_fields}} if visual_fields else {})}
            rows = records()
        elif action == 'summarize_subset':
            rows = self._summary_rows(d, indices, columns)
        else: raise ViewerInspectionError('Unknown inspection action')
        return self._page(base, rows, action, args, budget)

    def _summary_rows(self, data, indices, columns):
        """Stream result rows; only exact counters and one column's values are temporary."""
        for column in columns:
            entry = data['metadata'][column]
            stats = self._counts(entry, indices)
            if entry['type'] == 'number':
                values = [float(entry['values'][i]) for i in indices
                          if self._classify(entry['values'][i], True) == 'valid']
                quantiles = np.quantile(values, [0, .25, .5, .75, 1]).tolist() if values else None
                yield {'kind': 'metadata_summary', 'field': column, **stats, 'quantiles': quantiles}
                continue
            counts, representatives = Counter(), {}
            for index in indices:
                value = entry['values'][index]
                if self._classify(value, False) == 'valid':
                    value = str(value)
                    counts[value] += 1
                    representatives.setdefault(value, int(index))
            ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            yield {'kind': 'metadata_summary', 'field': column, **stats,
                   'distinct_count': len(counts), 'top_categories': ordered[:10],
                   'other_count': sum(count for _, count in ordered[10:])}
            for value, count in ordered:
                yield {'kind': 'metadata_category', 'field': column, 'category': value, 'count': count,
                       'value_reference': {'index': representatives[value], 'field': 'metadata', 'column': column}}
        for field in ('clusters', 'groups'):
            values = data[field]
            if values is None:
                continue
            counts, representatives = Counter(), {}
            for index in indices:
                memberships = json_value(values[index]) if field == 'groups' else [values[index]]
                for member_index, value in enumerate(memberships):
                    key = str(value)
                    counts[key] += 1
                    representatives.setdefault(key, (int(index), member_index))
            for value, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
                row = {'kind': 'membership', 'field': field, 'category': value, 'count': count,
                       'noise': field == 'clusters' and value == '-1'}
                if field == 'groups':
                    index, member_index = representatives[value]
                    row['value_reference'] = {'index': index, 'field': 'groups', 'member_index': member_index}
                yield row

    @staticmethod
    def _classify(v, numeric):
        if v is None or (isinstance(v, str) and not v.strip()): return 'missing'
        if numeric:
            try:
                x = float(v)
                return 'missing' if math.isnan(x) else 'valid' if math.isfinite(x) else 'invalid'
            except (ValueError, TypeError): return 'invalid'
        return 'valid'

    def _counts(self, entry, indices):
        counts = Counter(self._classify(entry['values'][i], entry['type'] == 'number') for i in indices)
        return {k + '_count': counts[k] for k in ('valid', 'missing', 'invalid')}

    def _fit(self, result, budget):
        if len(encoded(result)) > budget:
            raise ViewerInspectionError('Response exceeds byte budget; request fewer fields or a larger max_bytes')
        return result

    def _page(self, base, rows, action, args, budget):
        cursor = args.get('cursor'); limit = args.get('limit', 25)
        if type(limit) is not int or not 1 <= limit <= 500: raise ViewerInspectionError('limit must be 1..500')
        signature = hashlib.sha256(encoded([base['snapshot_id'], base['subset_id'], action, {k:v for k,v in args.items() if k not in ('cursor', 'limit')}])).hexdigest()[:20]
        offset = 0
        if cursor:
            try:
                sig, position = cursor.split(':'); offset = int(position)
                if sig != signature or offset < 0: raise ValueError()
            except (ValueError, AttributeError): raise ViewerInspectionError('Invalid cursor for this snapshot/query')
        result = dict(base, rows=[], returned_count=0, complete=True, next_cursor=None)
        first = 0
        about = getattr(rows, 'about', None)
        if about:
            # A read's own small fixed facts, such as what its rows assume, ride on every page.
            result['about'] = dict(about)
        if hasattr(rows, 'rows_from'):
            # A source of rows that can begin at a row without making the ones before it.
            rows, first = rows.rows_from(offset), offset
        for position, row in enumerate(rows, first):
            if position < offset: continue
            candidate = deepcopy(row)
            if action == 'query_nodes':
                for field in ('node_id', 'groups'):
                    if (args.get('fields') is None or field in args['fields']) and len(encoded(candidate[field])) > budget // 4: candidate[field] = {'omitted': True, 'read_value': {'index': row['index'], 'field': field}}
                for c, value in candidate['metadata'].items():
                    if len(encoded(value)) > budget // 4: candidate['metadata'][c] = {'omitted': True, 'read_value': {'index': row['index'], 'field': 'metadata', 'column': c}}
                if args.get('fields') is not None:
                    if 'visual' in args['fields'] and 'visual' not in candidate:
                        candidate['visual'] = {}
                    candidate = {field: candidate[field] for field in args['fields']}
            if action == 'summarize_subset':
                if 'top_categories' in candidate and len(encoded(candidate['top_categories'])) > budget // 4:
                    candidate['top_categories'] = {'omitted': True, 'retrieve': 'Continue the category-count rows for this field.'}
                if 'value_reference' in candidate:
                    reference = candidate.pop('value_reference')
                    if len(encoded(candidate['category'])) > budget // 4:
                        candidate['category'] = {'omitted': True, 'read_value': reference}
            result['rows'].append(candidate); result['returned_count'] += 1
            result.update(complete=False, next_cursor=f'{signature}:{position+1}')
            if len(encoded(result)) > budget or result['returned_count'] > limit:
                result['rows'].pop(); result['returned_count'] -= 1
                result['next_cursor'] = f'{signature}:{position}'
                if not result['rows']: raise ViewerInspectionError('One row exceeds response budget; request fewer columns or larger max_bytes')
                return self._fit(result, budget)
        result.update(complete=True, next_cursor=None)
        return self._fit(result, budget)


class ViewerInspectionService:
    """Produce immutable snapshots without changing Viewer state."""

    def __init__(self, viewer, configuration=None):
        self._viewer = viewer
        self._configuration = configuration
        self.snapshots = SnapshotStore()

    def capture_snapshot(self, include_visual=False, include_alignment=False, parts=None):
        return self.snapshots.capture(self, include_visual, include_alignment, parts)

    def command_action(self, action, arguments):
        from Viewer_Command_Portal import get_portal
        from Viewer_Visual_State import capture_view
        portal = get_portal(self._viewer)
        handlers = {'execute_commands': portal.submit, 'get_command_request': portal.get,
                    'list_command_requests': portal.list_requests,
                    'read_command_output': portal.read_output,
                    'capture_view': lambda request_id=None: capture_view(self._viewer, request_id),
                    'get_command_catalog': command_catalog}
        if action not in handlers:
            raise ValueError('Unknown Viewer command portal action')
        return handlers[action](**arguments)

    def window_state(self):
        """The Viewer window's mode and on-screen state (desktop.Viewer_Window), or None without a controller."""
        control = getattr(self._viewer, "window_control", None)
        return control.state() if control is not None else None

    def window_action(self, action):
        """Show or hide the Viewer window, or read its state; run on the Qt thread."""
        from desktop.Viewer_Window import WindowUnavailable
        control = getattr(self._viewer, "window_control", None)
        if control is None:
            raise ViewerInspectionError("This Viewer has no window to show or hide.")
        try:
            if action == "show":
                return control.show()
            if action == "hide":
                return control.hide()
            if action == "state":
                return control.state()
        except WindowUnavailable as error:
            raise ViewerInspectionError(str(error)) from error
        raise ViewerInspectionError("Unknown window action: expected show, hide or state.")

    def _node_count(self):
        viewer = self._viewer
        count = getattr(viewer, "n_nodes", None)
        if count is not None:
            return max(0, int(count))
        return len(getattr(viewer, "full_headers", ()))

    def _visible_count(self, node_count):
        """How many of the first ``node_count`` nodes are visible; a node past the end of the mask is not."""
        values = getattr(self._viewer, "visible_mask", None)
        if values is None:
            return node_count
        if isinstance(values, np.ndarray):
            return int(np.count_nonzero(values[:node_count]))
        return sum(bool(value) for value in values[:node_count])

    def _edge_count(self):
        try:
            return len(getattr(self._viewer, "edges", ()))
        except TypeError:
            return 0

    def _shown_edge_count(self):
        """How many edges the edge layer draws now (the threshold's, or the selection's): the count it kept, no scan."""
        layer = getattr(self._viewer, "edge_layer", None)
        shown = getattr(layer, "drawn_edge_count", None)
        return 0 if shown is None else max(0, int(shown))

    def _selected_indices(self, node_count):
        selected = getattr(self._viewer, "selected_indices", ()) or ()
        normalized = set()
        for value in selected:
            try:
                index = int(value)
            except (TypeError, ValueError):
                continue
            if 0 <= index < node_count:
                normalized.add(index)
        return sorted(normalized)

    def _metadata(self):
        metadata = getattr(self._viewer, "metadata", {})
        return metadata if isinstance(metadata, Mapping) else {}

    def _input_paths(self):
        configuration = self._configuration
        if configuration is None:
            return {}
        layout_cache = getattr(configuration, "TARGET_CACHE_PATH", None)
        if layout_cache is None:
            layout_cache = getattr(configuration, "TARGET_CACHE_FILE", None)
        return {
            "node_fasta": json_value(
                getattr(configuration, "NODE_FASTA_FILE", None)
            ),
            "network_hdf5": json_value(getattr(configuration, "INPUT_HDF5", None)),
            "msa": json_value(getattr(configuration, "MSA_FILE", None)),
            "embedding": json_value(getattr(configuration, "EMBED_FILE", None)),
            "layout_cache": json_value(layout_cache),
        }

    def _base_directories(self):
        """The folders the aliases stand for ($input_file$ and the rest), as the settings hold them, by setting key."""
        from desktop.Viewer_State import ALIASES
        configuration = self._configuration
        values = {key: getattr(configuration, key, None) for key in ALIASES.values()}
        return {key: str(value) for key, value in values.items() if value}

    def session_overview(self):
        """The counts, input files and base folders the Viewer's info card shows.

        The card writes each file under the base folder it is in
        (desktop.Viewer_State.alias_form), so the overview carries the base
        folders and the project root with the files. It is read while the card
        is open, after every threshold step and visibility change, so it costs
        no more than a count over the visibility mask: the edge counts are the
        lengths the Viewer already holds.
        """
        node_count = self._node_count()
        cutoff_snap = capture_cutoff_snapshot(self._viewer)
        return {
            "node_count": node_count,
            "visible_node_count": self._visible_count(node_count),
            "edge_count": self._edge_count(),
            "shown_edge_count": self._shown_edge_count(),
            "slider_cutoff_active": cutoff_snap.active,
            "effective_edge_count": cutoff_snap.effective_edge_count,
            "last_cluster_cutoff": json_value(getattr(self._viewer, "last_cluster_cutoff", None)),
            "inputs": self._input_paths(),
            "directories": self._base_directories(),
            "project_root": str(getattr(self._configuration, "PROJECT_ROOT", "") or ""),
        }

    def get_summary(self):
        """Return a compact description of the current Viewer state."""
        viewer = self._viewer
        node_count = self._node_count()
        selected = self._selected_indices(node_count)
        metadata = self._metadata()
        edge_count = self._edge_count()

        clusters = getattr(viewer, "cluster_labels", None)
        cluster_values = set()
        if clusters is not None:
            for value in clusters:
                normalized = json_value(value)
                if normalized is not None:
                    cluster_values.add(str(normalized))

        groups = getattr(viewer, "group_labels", None)
        group_names = set()
        if groups is not None:
            for memberships in groups:
                if memberships:
                    group_names.update(str(name) for name in memberships)

        threshold = getattr(viewer, "current_slider_threshold", None)
        if threshold is None and self._configuration is not None:
            threshold = getattr(self._configuration, "SIMILARITY_THRESHOLD", None)
        cutoff_snap = capture_cutoff_snapshot(viewer)

        return {
            "inputs": self._input_paths(),
            "session_id": getattr(viewer, "inspection_session_id", None),
            "session_alias": getattr(viewer, "inspection_session_alias", None),
            "window_title": english_window_title(viewer),
            "window": self.window_state(),
            "node_count": node_count,
            "edge_count": edge_count,
            "visible_node_count": self._visible_count(node_count),
            "selected_node_count": len(selected),
            "active_threshold": json_value(threshold),
            "slider_cutoff_active": cutoff_snap.active,
            "effective_edge_count": cutoff_snap.effective_edge_count,
            "last_cluster_cutoff": json_value(getattr(viewer, "last_cluster_cutoff", None)),
            "metadata_columns": [
                {
                    "name": str(name),
                    "type": json_value(
                        entry.get("type") if isinstance(entry, Mapping) else None
                    ),
                }
                for name, entry in metadata.items()
            ],
            "clusters": {
                "available": clusters is not None,
                "count": len(cluster_values),
            },
            "groups": {
                "available": groups is not None,
                "count": len(group_names),
            },
        }


__all__ = [
    "SnapshotStore",
    "ViewerInspectionError",
    "ViewerInspectionService",
    "encoded",
    "english_window_title",
    "json_value",
    "record_value",
    "size_of",
]


def _command_syntax(help_text, command):
    """Extract literal command signatures from usage sections, without guessing."""
    import re
    signatures = []
    in_usage = False
    usage_indent = 0
    for line in help_text.splitlines():
        # An alternative form is written "or: <command> ...".
        stripped = re.sub(r'^or:\s+', '', line.strip())
        indent = len(line) - len(line.lstrip())
        heading = re.match(r'^Usage\s*:?(?:\s+|$)(.*)$', stripped)
        if heading:
            in_usage = True
            usage_indent = indent
            stripped = heading.group(1).strip()
        elif (in_usage and stripped and indent <= usage_indent and
              not re.match(r'^' + re.escape(command) + r'(?:\s|$)', stripped)):
            in_usage = False
        if in_usage and re.match(r'^' + re.escape(command) + r'(?:\s|$)', stripped):
            if stripped not in signatures:
                signatures.append(stripped)
    return signatures


def _string_literals(function, *, whole_fstrings):
    """The string literals in `function`, each f-string read whole or not at all.

    The literal parts of an f-string are separate Constant nodes, so reading
    only constants keeps the part before its first placeholder and loses the
    rest: `meta`'s help stopped at "the metadata directory:". With
    `whole_fstrings` an f-string is rendered in full, its placeholders as
    <expression> because braces mean a metadata predicate here; without it,
    f-strings - runtime message templates in a `run` - are skipped.
    """
    import ast
    parts_of_fstrings = set()
    texts = []
    # ast.walk is breadth-first, so an f-string comes before its parts.
    for node in ast.walk(function):
        if isinstance(node, ast.JoinedStr):
            rendered = []
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    rendered.append(value.value)
                    parts_of_fstrings.add(id(value))
                elif isinstance(value, ast.FormattedValue):
                    rendered.append("<" + ast.unparse(value.value) + ">")
            if whole_fstrings:
                texts.append("".join(rendered))
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
              and id(node) not in parts_of_fstrings):
            texts.append(node.value)
    return texts


# Calls through which a command module hands work on that ends after its command has returned: a file job for
# the background scheduler (enqueue), a worker or script tracked to its end (track_worker, ScriptTracker,
# TypedScriptRun), or a process of its own (Popen).
_BACKGROUND_STARTERS = frozenset({'enqueue', 'track_worker', 'ScriptTracker', 'TypedScriptRun', 'Popen'})


def _starts_background_work(tree):
    """Whether a command module starts work that goes on after its command has returned, read from its source.

    A command split into the steps the command queue runs (plan, start, compute, apply) says so with a plan
    class whose `heavy` is true: that step computes on the queue's worker thread. The others start a file job,
    a worker or a script through one of the _BACKGROUND_STARTERS.
    """
    import ast
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            if (function.attr if isinstance(function, ast.Attribute) else getattr(function, 'id', None)) in _BACKGROUND_STARTERS:
                return True
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (any(isinstance(target, ast.Name) and target.id == 'heavy' for target in targets)
                    and isinstance(node.value, ast.Constant) and node.value.value is True):
                return True
    return False


def _module_summary(name, tree, help_text):
    """A command module's own description: its docstring's first line, else the help's Description or Usage line."""
    import ast
    import re
    docstring = ast.get_docstring(tree)
    if docstring and docstring.strip():
        return docstring.strip().splitlines()[0].strip()
    for pattern in (r'^\s*Description\s*:\s*(.+)$', r'^\s*Usage\s*:\s*(.+)$'):
        found = re.search(pattern, help_text, re.MULTILINE)
        if found and found.group(1).strip():
            return found.group(1).strip()
    return f"The {name} command; its module declares no description."


def command_catalog_entry(path, detailed=False, aliases=()):
    """The catalog entry of the command module at ``path``, read from its source without running it; None if it has no run().

    What the module declares about itself (desktop.Command_Metadata: CATALOG_ENTRY, AGENT_POLICY) is read from its
    source. A module that declares no catalog entry, such as a plugin dropped into the folder, gets cautious
    defaults built from the module itself (default_command_metadata) and is marked metadata_declared=False; one
    that declares no policy waits for approval in an Agent reply. background_work is read from every module's
    source, never from a table. ``detailed`` adds the help text.
    """
    import ast
    from pathlib import Path
    from desktop.Command_Metadata import catalog_entry, default_command_metadata, read_declarations
    path = Path(path)
    tree = ast.parse(path.read_text(encoding='utf-8'))
    declared = read_declarations(tree)
    if not declared.has_run:
        return None
    help_text = []
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in {'print_help', 'run'}:
            for text in _string_literals(fn, whole_fstrings=fn.name == 'print_help'):
                if 'Usage:' in text or 'Usage\n' in text:
                    help_text.append(text)
    help_text = '\n'.join(dict.fromkeys(help_text))
    metadata_declared = declared.catalog_entry is not None
    metadata = (catalog_entry(declared) if metadata_declared
                else default_command_metadata(_module_summary(path.stem, tree, help_text), declared.agent_policy))
    return {'command': path.stem, 'summary': metadata['summary'], 'arguments': metadata['arguments'],
            'requires': metadata['requires'], 'agent_policy': metadata['agent_policy'],
            'writes_files': metadata['writes_files'], 'opens_interface': metadata['opens_interface'],
            'background_work': bool(metadata.get('background_work', False)) or _starts_background_work(tree),
            'syntax': _command_syntax(help_text, path.stem),
            'help': help_text if detailed else None,
            'aliases': list(aliases),
            **({} if metadata_declared else {'metadata_declared': False})}


def core_command_catalog_entry(name, declared, tree, detailed=False, aliases=()):
    """The catalog entry of built-in core command ``name``, read via AST from ``Core_Commands.py`` without importing it."""
    import ast
    from desktop.Command_Metadata import catalog_entry, default_command_metadata
    help_fn_name = f'_print_help_{name}'
    run_fn_name = f'_run_{name}'
    help_text = []
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in {help_fn_name, run_fn_name}:
            for text in _string_literals(fn, whole_fstrings=fn.name == help_fn_name):
                if 'Usage:' in text or 'Usage\n' in text:
                    help_text.append(text)
    help_text = '\n'.join(dict.fromkeys(help_text))
    metadata_declared = declared.catalog_entry is not None
    metadata = (catalog_entry(declared) if metadata_declared
                else default_command_metadata(_module_summary(name, tree, help_text), declared.agent_policy))
    return {'command': name, 'summary': metadata['summary'], 'arguments': metadata['arguments'],
            'requires': metadata['requires'], 'agent_policy': metadata['agent_policy'],
            'writes_files': metadata['writes_files'], 'opens_interface': metadata['opens_interface'],
            'background_work': bool(metadata.get('background_work', False)),
            'syntax': _command_syntax(help_text, name),
            'help': help_text if detailed else None,
            'aliases': list(aliases),
            **({} if metadata_declared else {'metadata_declared': False})}


def command_catalog(command=None, commands_dir=None, include_core=None):
    """Read help text from built-in core commands and plugin command modules without executing handlers.

    Each built-in core command (in ``src/Core_Commands.py``) and each plugin module in ``src/commands``
    (or ``commands_dir``) is one entry, described by what it declares in ``desktop.Command_Metadata``'s terms.
    A module that declares no catalog entry gets cautious defaults and is marked ``metadata_declared=False``.
    """
    import ast
    from pathlib import Path
    from desktop.Command_Metadata import COMMANDS_DIR, CORE_COMMANDS_PATH, _include_core, alias_map, core_declarations
    root = Path(commands_dir) if commands_dir is not None else COMMANDS_DIR
    use_core = _include_core(None if commands_dir is None else [root], include_core)
    aliases = alias_map([root], include_core=use_core)
    # The command asked for may be named by one of its aliases, which a command declares (ALIASES).
    if command is not None:
        command = aliases.canonical.get(command.lower(), command)
    entries_by_name = {}
    if use_core and CORE_COMMANDS_PATH.is_file():
        core_tree = ast.parse(CORE_COMMANDS_PATH.read_text(encoding='utf-8'), filename=str(CORE_COMMANDS_PATH))
        for name, declared in core_declarations().items():
            if command is not None and name != command:
                continue
            entries_by_name[name] = core_command_catalog_entry(
                name, declared, core_tree, detailed=command is not None, aliases=aliases.by_command.get(name, ()))
    for path in sorted(root.glob('*.py')):
        if path.stem.startswith('_') or (command is not None and path.stem != command) or path.stem in entries_by_name:
            continue
        found = command_catalog_entry(path, detailed=command is not None, aliases=aliases.by_command.get(path.stem, ()))
        if found is not None:
            entries_by_name[path.stem] = found
    entries = [entries_by_name[name] for name in sorted(entries_by_name)]
    if command is not None and not entries:
        raise ValueError('Unknown command')
    return {'commands': entries, 'note': 'Only existing Viewer commands; effects depend on arguments. Model-generated agent calls are blocked. Read detailed help without executing commands: emapssn_viewer_data(action="get_command_catalog", arguments={"command":"reset"}).'}
