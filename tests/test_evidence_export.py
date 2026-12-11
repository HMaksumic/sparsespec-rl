import gzip
import importlib.util
import json
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('evidence_export',Path(__file__).resolve().parents[1]/'tools/export_experiment_evidence.py')
export=importlib.util.module_from_spec(spec);spec.loader.exec_module(export)


def test_gzip_preserves_original_bytes_and_is_reproducible(tmp_path):
    source=tmp_path/'source.jsonl';source.write_bytes(b'{"step":1}\n'*1000)
    a,b=tmp_path/'a.gz',tmp_path/'b.gz'
    metadata=export.copy_evidence(source,a,True)
    export.copy_evidence(source,b,True)
    assert a.read_bytes()==b.read_bytes()
    assert gzip.decompress(a.read_bytes())==source.read_bytes()
    assert metadata['original_sha256']==export.checksum(source)


def test_manifest_checksums_and_rejects_model_weights(tmp_path):
    (tmp_path/'summary.json').write_text('{"passed":true}\n')
    manifest=export.finalize(tmp_path)
    assert manifest['files']['summary.json']['sha256']==export.checksum(tmp_path/'summary.json')
    assert 'summary.json' in (tmp_path/'SHA256SUMS').read_text()
    (tmp_path/'model.safetensors').write_bytes(b'not evidence')
    with pytest.raises(ValueError,match='not publishable evidence'):
        export.finalize(tmp_path)
