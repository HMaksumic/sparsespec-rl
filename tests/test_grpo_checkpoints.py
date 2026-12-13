import json
from pathlib import Path
import random
from unittest.mock import patch
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')

from sparsespec_rl.grpo.checkpoints import load_checkpoint, save_checkpoint
from sparsespec_rl.grpo.train import main


@pytest.fixture
def training_case(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(1)
    vocab = {'[pad]': 0, '[bos]': 1, '[eos]': 2, 'Question': 3,
             'Answer: 5': 4, 'Answer: 6': 5, '[unk]': 6}
    base = Tokenizer(WordLevel(vocab, unk_token='[unk]'))
    base.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base, pad_token='[pad]', bos_token='[bos]', eos_token='[eos]',
        unk_token='[unk]', chat_template="{{ bos_token }} {{ messages[0]['content'].split('\\n')[0] }}")
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=7, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False)).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.fill_(1 if 'norm' in name else 0)
        model.model.embed_tokens.weight[:, :7].copy_(torch.eye(7))
        model.lm_head.weight[:, 3:6] = -4
        model.lm_head.weight[4:6, 3] = 4
        model.lm_head.weight[2, 4:6] = 4
    source = tmp_path / 'base'
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    data = tmp_path / 'data.jsonl'
    data.write_text(''.join(json.dumps(dict(id=i, prompt=[dict(role='user', content='Question')],
                                            ground_truth=str(5 + i % 2))) + '\n' for i in range(3)))
    return ['--backend', 'hf', '--device', 'cpu', '--model', str(source), '--data', str(data),
            '--prompts-per-step', '2', '--group-size', '8', '--max-new-tokens', '4', '--beta', '0.01']


def test_resume_matches_uninterrupted_training(training_case, tmp_path):
    full, first, resumed = [tmp_path / name for name in ('full.jsonl', 'first.jsonl', 'resumed.jsonl')]
    main(training_case + ['--out', str(full), '--steps', '4', '--checkpoint-every', '2',
                          '--verify-training-memory'])
    main(training_case + ['--out', str(first), '--steps', '2'])
    checkpoint = tmp_path / 'first-checkpoints' / 'step-000002'
    with patch('sparsespec_rl.grpo.train.model_identity', side_effect=AssertionError('must reuse model hash')), \
         patch('sparsespec_rl.grpo.train.sha256', side_effect=AssertionError('must reuse input hashes')):
        main(training_case + ['--out', str(resumed), '--resume', str(checkpoint), '--steps', '4',
                              '--verify-training-memory', '--trust-resume',
                              '--rollout-batch-size', '8', '--inference-memory-gb', '5',
                              '--gpu-memory-utilization', '0.5', '--max-model-len', '64',
                              '--prefill-chunk-size', '32'])
    full_rows = [json.loads(line) for line in full.read_text().splitlines()]
    assert 'checkpoint' not in full_rows[0]
    resumed_rows = [json.loads(line) for line in resumed.read_text().splitlines()]
    assert [row['step'] for row in resumed_rows] == [3, 4]
    for expected, actual in zip(full_rows[2:], resumed_rows, strict=True):
        for key in ('generation', 'prompt_ids', 'reward_mean', 'loss', 'kl', 'grad_norm', 'next_policy'):
            assert actual[key] == expected[key], key
    full_state = torch.load(tmp_path / 'full-checkpoints/step-000004/trainer.pt', weights_only=True)
    resumed_state = torch.load(tmp_path / 'resumed-checkpoints/step-000004/trainer.pt', weights_only=True)
    for key, values in full_state['optimizer']['state'].items():
        for name, value in values.items():
            torch.testing.assert_close(value, resumed_state['optimizer']['state'][key][name], rtol=0, atol=0)
    from safetensors.torch import load_file

    expected = load_file(str(tmp_path / 'full-checkpoints/step-000004/model/model.safetensors'))
    actual = load_file(str(tmp_path / 'resumed-checkpoints/step-000004/model/model.safetensors'))
    for name in expected:
        torch.testing.assert_close(expected[name], actual[name], rtol=0, atol=0)
    assert [row['step'] for row in resumed_state['history']] == [1, 2, 3, 4]
    assert full_rows[0]['run']['base_model']['sha256']
    assert full_rows[0]['run']['segments'][0]['source_sha256']
    assert full_rows[0]['run']['segments'][0]['meta']['git']['commit']
    prior_run = json.loads(first.read_text().splitlines()[0])['run']
    assert resumed_rows[0]['run']['run_id'] == prior_run['run_id']
    assert len(resumed_rows[0]['run']['segments']) == 2
    segment = resumed_rows[0]['run']['segments'][-1]
    assert segment['input_fingerprints_reused'] is True
    assert segment['resume_execution_changes']['rollout_batch_size'] == dict(previous=None, current=8)
    assert segment['resume_execution_changes']['inference_memory_gb'] == dict(previous=8, current=5)
    assert resumed_state['config']['rollout_batch_size'] == 8
    assert segment['resume_execution_changes']['prefill_chunk_size'] == dict(previous=None, current=32)
    from sparsespec_rl.analysis.training import load_runs

    combined = load_runs([first, resumed])
    assert len(combined) == 1
    assert [r['step'] for r in combined[0]['rows']] == [1, 2, 3, 4]
    assert resumed_rows[0]['wall_seconds'] > json.loads(first.read_text().splitlines()[-1])['wall_seconds']
    with pytest.raises(SystemExit):
        main(training_case + ['--out', str(tmp_path / 'bad.jsonl'), '--resume', str(checkpoint),
                              '--steps', '4', '--temperature', '0.5'])
    with pytest.raises(ValueError, match='dataset'):
        load_checkpoint(checkpoint, config=full_state['config'], data_sha256='changed')
    with pytest.raises(ValueError, match='learning_rate'):
        load_checkpoint(checkpoint, config=dict(full_state['config'], learning_rate=0.5),
                        data_sha256=None, trust_files=True)


def test_failed_checkpoint_is_not_published(tmp_path):
    def fail(*args, **kwargs):
        raise OSError('disk full')

    model = SimpleNamespace(save_pretrained=fail)
    with pytest.raises(OSError, match='disk full'):
        save_checkpoint(tmp_path, model=model, tokenizer=None, optimizer=None, rng=random.Random(0),
                        step=1, policy_version='A', config={}, data_sha256='', run={}, history=[], wall_seconds=0)
    assert list(tmp_path.iterdir()) == []


def test_retention_publishes_before_pruning_and_ignores_unrelated_directories(tmp_path):
    model = SimpleNamespace(save_pretrained=lambda path, **kwargs: Path(path).mkdir())
    tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
    optimizer = SimpleNamespace(state_dict=lambda: {})
    def save(step):
        return save_checkpoint(tmp_path, model=model, tokenizer=tokenizer, optimizer=optimizer,
                               rng=random.Random(0), step=step, policy_version=f'v{step}', config={},
                               data_sha256='', run={}, history=[], wall_seconds=0, keep=1)
    save(1)
    unrelated = tmp_path / 'step-999999'
    unrelated.mkdir()  # No completion manifest: never eligible for deletion.
    save(2)
    assert not (tmp_path / 'step-000001').exists()
    assert (tmp_path / 'step-000002/checkpoint.json').exists()
    assert unrelated.exists()
    with patch.object(model, 'save_pretrained', side_effect=OSError('Disk quota exceeded')):
        with pytest.raises(OSError, match='quota'):
            save(3)
    assert (tmp_path / 'step-000002/checkpoint.json').exists()
    assert not (tmp_path / 'step-000003').exists()
    assert not list(tmp_path.glob('.incomplete-*'))


def test_completed_step_journal_survives_checkpoint_quota_failure(training_case, tmp_path):
    from sparsespec_rl.analysis.training import load_runs

    out = tmp_path / 'quota.jsonl'
    with patch('sparsespec_rl.grpo.train.save_checkpoint', side_effect=OSError(122, 'Disk quota exceeded')):
        with pytest.raises(OSError, match='quota'):
            main(training_case + ['--out', str(out), '--steps', '2'])
    assert [json.loads(line)['step'] for line in out.read_text().splitlines()] == [1]
    journal = out.with_suffix('.steps.jsonl')
    recovered = load_runs([journal])
    assert [r['step'] for r in recovered[0]['rows']] == [1, 2]
    assert 'checkpoint' not in recovered[0]['rows'][-1]


def test_legacy_checkpoint_defaults_to_no_score_sharing(training_case, tmp_path):
    out = tmp_path / 'legacy.jsonl'
    main(training_case + ['--out', str(out), '--steps', '1'])
    checkpoint = tmp_path / 'legacy-checkpoints/step-000001'
    state = torch.load(checkpoint / 'trainer.pt', weights_only=True)
    current = dict(state['config'])
    state['config'].pop('score_share')
    state['config'].pop('score_share_own_first')
    torch.save(state, checkpoint / 'trainer.pt')
    restored = load_checkpoint(checkpoint, config=current, data_sha256=state['data_sha256'])
    assert restored['step'] == 1
    with pytest.raises(ValueError, match='score_share'):
        load_checkpoint(checkpoint, config=dict(current, score_share=7), data_sha256=state['data_sha256'])


def test_login_preflight_checks_real_inputs_without_cuda_or_weight_loading(training_case, tmp_path, capsys):
    from transformers import AutoModelForCausalLM

    output = tmp_path / 'preflight.jsonl'
    with patch.object(torch.cuda, 'is_available', side_effect=AssertionError('CUDA must not be queried')), \
         patch.object(AutoModelForCausalLM, 'from_pretrained', side_effect=AssertionError('weights must not be loaded')):
        main(training_case + ['--preflight-only', '--backend', 'fixed', '--out', str(output), '--max-model-len', '64'])
    assert '"scope": "cpu_training_inputs"' in capsys.readouterr().out
    assert not output.exists()
    assert not output.with_suffix('.run.json').exists()
    assert not (tmp_path / 'preflight-checkpoints').exists()
    with pytest.raises(SystemExit):
        main(training_case + ['--preflight-only', '--out', str(output), '--max-model-len', '64', '--max-new-tokens', '64'])


def test_smoke_login_preflight_without_output_or_cuda(training_case, tmp_path):
    import importlib.util
    from transformers import AutoModelForCausalLM

    model = Path(training_case[training_case.index('--model') + 1])
    metadata = json.loads((model / 'config.json').read_text())
    metadata['max_position_embeddings'] = 4096
    (model / 'config.json').write_text(json.dumps(metadata))
    spec = importlib.util.spec_from_file_location('smoke_preflight', Path(__file__).resolve().parents[1] / 'scripts/grpo_smoke.py')
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    output = tmp_path / 'smoke-output'
    with patch.object(torch.cuda, 'is_available', side_effect=AssertionError('CUDA must not be queried')), \
         patch.object(AutoModelForCausalLM, 'from_pretrained', side_effect=AssertionError('weights must not be loaded')):
        smoke.main(['--model', str(model), '--out', str(output), '--preflight-only'])
    assert not output.exists()


def test_training_log_and_checkpoint_history_handle_native_numpy_metrics(training_case, tmp_path):
    import numpy as np
    from sparsespec_rl.grpo.rollouts import HFDenseBackend

    generate = HFDenseBackend.generate
    def with_native_metrics(backend, *args, **kwargs):
        result = generate(backend, *args, **kwargs)
        result.metrics = dict(graph_captured_tokens=np.int64(128), graph_padded_tokens=np.int64(7),
                              counters=np.array([1, 2], dtype=np.int64), flag=np.bool_(True))
        result.decisions = ({'window': np.int64(0), 'budget': np.float32(0.05)},)
        return result
    output = tmp_path / 'native-metrics.jsonl'
    with patch.object(HFDenseBackend, 'generate', with_native_metrics):
        main(training_case + ['--out', str(output), '--steps', '2'])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2 and all(row['updated'] for row in rows)
    assert rows[1]['rollout_policy'] == rows[0]['next_policy']
    assert rows[0]['inference_metrics']['graph_captured_tokens'] == 128
    assert rows[0]['inference_metrics']['counters'] == [1, 2]
    assert rows[0]['budget_decisions'][0]['window'] == 0
    state = torch.load(tmp_path / 'native-metrics-checkpoints/step-000002/trainer.pt', weights_only=True)
    assert len(state['history']) == 2
