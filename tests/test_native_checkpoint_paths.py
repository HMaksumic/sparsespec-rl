import importlib.util
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('native_path_fix',ROOT/'tools/fix_sparsespec_checkpoint_paths.py')
fix=importlib.util.module_from_spec(spec);spec.loader.exec_module(fix)

# The pinned name-size method, inside a minimal CPU-only ModelArgs fixture.
SOURCE='''@dataclass
class ModelArgs:
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    model_name: str = None

    @classmethod
    def _from_hf_config_dict(cls, cfg):
        return cls(**{k:v for k,v in cfg.items() if k in cls.__dataclass_fields__})

    def element_size(self):
        model_size = self.model_name.split("-")[-1].lower()
        if "8b" == model_size:
            return 8 * 1e9
        elif "7b" == model_size:
            return 7 * 1e9
        elif "4b" == model_size:
            return 4 * 1e9
        elif "32b" == model_size:
            return 32 * 1e9
        elif "1.7b" == model_size:
            return 1.7 * 1e9
        elif "14b" == model_size:
            return 14 * 1e9
        else:
            raise ValueError(f"Unsupported {self.model_name}")
'''


def test_name_fallback_preserves_base_and_handles_real_checkpoint_directory_name():
    original=fix.native_class(SOURCE)
    patched=fix.patch_text(SOURCE,SOURCE)
    model=fix.native_class(patched)
    with pytest.raises(ValueError,match='Unsupported'):
        original(model_name='/results/checkpoints/step-000010/model').element_size()
    assert model(model_name='/results/checkpoints/step-000010/model').element_size()==1.7e9
    for suffix in ('1.7B','4B','7B','8B','14B','32B'):
        assert model(model_name='Qwen3-'+suffix).element_size()==original(model_name='Qwen3-'+suffix).element_size()
    assert fix.patch_text(patched,SOURCE)==patched
    with pytest.raises(ValueError):
        model(model_name='/unknown/model',hidden_size=1024).element_size()


def test_unrelated_edits_preserved_but_modified_size_logic_rejected():
    edited='# unrelated import/comment\n'+SOURCE
    assert fix.patch_text(edited,SOURCE).startswith('# unrelated import/comment\n')
    with pytest.raises(ValueError,match='custom edits'):
        fix.patch_text(SOURCE.replace('1.7 * 1e9','1.8 * 1e9'),SOURCE)


def test_repair_command_checks_checkpoint_backs_up_native_source_and_records_audit(tmp_path,monkeypatch):
    import json
    from hashlib import sha256
    native=tmp_path/'native';target=native/'serve/model/config.py'
    target.parent.mkdir(parents=True);target.write_text(SOURCE)
    checkpoint=tmp_path/'step-000010/model';checkpoint.mkdir(parents=True)
    (checkpoint/'config.json').write_text(json.dumps(dict(zip(fix.FIELDS,fix.SHAPE))|{'model_type':'qwen3'}))
    results=tmp_path/'results';results.mkdir();(results/'manifest.json').write_text('{"fingerprint":"keep-me"}')
    monkeypatch.setattr(fix.subprocess,'check_output',lambda command,**kwargs:fix.REVISION+'\n' if command[-1]=='HEAD' else SOURCE)
    argv=['--native',str(native),'--checkpoint',str(checkpoint),'--results',str(results)]
    assert fix.main(argv)==0
    assert fix.MARKER in target.read_text()
    assert target.with_name('config.py.ssrl-before-checkpoint-path-fix').read_text()==SOURCE
    audit=results/'calibration-checkpoint-loader-repair.json'
    first=audit.read_text()
    record=json.loads(first)
    assert record['after_sha256']==sha256(target.read_bytes()).hexdigest()
    assert record['before_sha256']==sha256(SOURCE.encode()).hexdigest()
    assert fix.main(argv)==0
    assert audit.read_text()==first
    assert (results/'manifest.json').read_text()=='{"fingerprint":"keep-me"}'
    assert not list(tmp_path.rglob('*.safetensors'))
