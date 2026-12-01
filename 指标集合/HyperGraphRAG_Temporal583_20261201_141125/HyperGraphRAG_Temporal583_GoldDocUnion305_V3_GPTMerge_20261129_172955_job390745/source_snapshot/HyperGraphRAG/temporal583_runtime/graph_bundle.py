"""Versioned, independently copied native graph bundles; no models or network."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def verify_version(version):
    version = Path(version).resolve()
    manifest = read_json(version / 'build_manifest.json')
    required = {'kv_store_full_docs.json', 'kv_store_text_chunks.json',
                'graph_chunk_entity_relation.graphml', 'vdb_entities.json',
                'vdb_hyperedges.json', 'vdb_chunks.json', 'storage_expected.json'}
    if set(manifest.get('index_sha256', {})) != required:
        raise ValueError('Missing native index checksums')
    for name, expected in manifest['index_sha256'].items():
        if file_sha(version / 'index' / name) != expected:
            raise ValueError('Native index checksum mismatch: ' + name)
    if file_sha(version / 'inputs/source_chunks.jsonl') != manifest['source_mapping_sha256']:
        raise ValueError('Source mapping checksum mismatch')
    return manifest


def publish_version(bundle, version):
    """Switch one pointer after verification; old graph versions remain intact."""
    bundle = Path(bundle).resolve()
    version = Path(version).resolve()
    version.relative_to(bundle / 'versions')
    verify_version(version)
    if read_json(version / 'storage_reload.json').get('status') != 'PASS_RELOAD':
        raise ValueError('Graph must pass new-process reload before publication')
    for name, target in {'index': 'current/index', 'inputs': 'current/inputs',
                         'build_manifest.json': 'current/build_manifest.json',
                         'storage_reload.json': 'current/storage_reload.json'}.items():
        link = bundle / name
        if link.is_symlink():
            if os.readlink(link) != target:
                raise ValueError('Unexpected bundle alias: ' + str(link))
        elif link.exists():
            raise ValueError('Refusing to replace a real bundle path: ' + str(link))
        else:
            link.symlink_to(target)
    temporary = bundle / ('.current-' + uuid.uuid4().hex)
    temporary.symlink_to(os.path.relpath(version, bundle))
    os.replace(temporary, bundle / 'current')


def export_graph(source_run, bundle):
    """Copy the existing partial or complete graph, inputs and audited receipts."""
    source = Path(source_run).resolve()
    bundle = Path(bundle).resolve()
    marker = bundle / 'bundle.json'
    if marker.exists():
        data = read_json(marker)
        if data['source_run'] != str(source):
            raise ValueError('Bundle was exported from a different source run')
        verify_version(bundle / data['base_version'])
        return data
    manifest = verify_version(source)
    if read_json(source / 'storage_reload.json').get('status') != 'PASS_RELOAD':
        raise ValueError('Original graph did not pass reload')
    versions = bundle / 'versions'
    versions.mkdir(parents=True, exist_ok=True)
    stage = versions / ('.extract-' + uuid.uuid4().hex)
    stage.mkdir()
    for name in ('index', 'inputs', 'chunk_states', 'runtime', 'source_snapshot'):
        if not (source / name).is_dir():
            raise ValueError('Source graph lacks ' + name)
        shutil.copytree(source / name, stage / name)
    for name in ('build_manifest.json', 'build_plan.json', 'storage_reload.json',
                 'build_status.json', 'job_result.json'):
        if (source / name).is_file():
            shutil.copy2(source / name, stage / name)
    verify_version(stage)
    inventory = {str(p.relative_to(stage)): file_sha(p)
                 for p in sorted(stage.rglob('*')) if p.is_file()}
    save_json(stage / 'export_inventory.json', {'source_run': str(source), 'sha256': inventory})
    version = versions / 'base_job385594'
    if version.exists():
        raise ValueError('Base version already exists without a bundle marker; inspect it first')
    stage.replace(version)
    data = {'schema': 'HYPERGRAPHRAG_TEMPORAL583_GRAPH_BUNDLE_V1',
            'source_run': str(source), 'base_version': str(version.relative_to(bundle)),
            'exported_at_utc': datetime.now(timezone.utc).isoformat(),
            'initial_status': manifest['status'], 'initial_successful_chunks': manifest['successful_chunks'],
            'unique_chunks': manifest['unique_chunks'], 'gold_read': False,
            'index_alias': 'index', 'publication': 'immutable versions and atomic current pointer'}
    save_json(marker, data)
    publish_version(bundle, version)
    return data
