import json
from pathlib import Path
from types import SimpleNamespace, ModuleType
import sys

import pytest

from sparsespec_rl.rollout_experiment import (
    parser,preflight,select_prefixes,engine_kwargs,paired_ratio,comparison,
    observe_scheduler,trace_summary,report,write_json,run_cell,
)
from sparsespec_rl.analysis.rollout_headroom import rotation_headroom


def test_real_prefixes_are_disjoint_and_never_padded():
    seeds=[dict(prompt_id=str(i),answer='5',tokens=[1,2],output_tokens=list(range(12)),
                finish_reason='length',partition='calibration' if i<2 else 'evaluation') for i in range(4)]
    result=select_prefixes(seeds,[2,8])
    assert {r['prompt_id'] for r in result['calibration']}=={'0','1'}
    assert {r['prompt_id'] for r in result['evaluation']}=={'2','3'}
    assert result['evaluation'][0]['tokens']==[1,2,*range(12)]
    with pytest.raises(ValueError,match='long math prefixes'):
        select_prefixes(seeds,[32])


def test_anchored_config_is_the_poster_controller_not_all_calibration_arms(tmp_path):
    from sparsespec_rl.controller.window import WindowModel
    from sparsespec_rl.controller.anchored import AnchoredWindowController
    p=tmp_path/'model.json'
    WindowModel([.001,0,1e-8,1e-8],{'s=0.03':.77,'s=0.05':.8,'s=0.1':.84},num_min_budget=192).save(p)
    config=dict(arm='adaptive',max_model_len=18432,batch_size=16,engine_memory_gib=34,
                directory=str(tmp_path),calibration=str(p))
    settings=engine_kwargs(config)
    controller=settings['window_controller_factory']()
    assert isinstance(controller,AnchoredWindowController)
    assert controller.budgets==(.03,.05)
    assert settings['async_cpu'] and settings['num_min_budget']==192 and settings['controller_window']==8
    assert settings['chunk_size']==64


def test_async_dense_uses_actual_full_attention_scheduler(monkeypatch):
    pytest.importorskip('torch')
    import sparsespec_rl.inference.sparsespec as native
    calls=[]
    def run(requests,runtime=None,seed=None,native_hooks=None,**kwargs):
        calls.append(kwargs)
        return []
    monkeypatch.setitem(sys.modules,'serve',ModuleType('serve'))
    monkeypatch.setitem(sys.modules,'serve.run',SimpleNamespace(run_inference=run))
    monkeypatch.setattr(native,'weight_schema',lambda _:({'model.embed_tokens.weight':(32,16)},True))
    backend=native.SparseSpec('/unused',mode='sparsespec_dense',async_cpu=True,chunk_size=64)
    assert calls[0]['kv_cache']=='full'
    assert calls[0]['chunk_size']==64
    assert backend.config['async_cpu']
    with pytest.raises(ValueError,match='chunk_size'):
        native.SparseSpec('/unused',mode='sparsespec_fixed',chunk_size=0)


def test_passive_observer_records_completion_and_restores_class_on_failure(tmp_path):
    request=SimpleNamespace(request_id=0,len_input=2,len_kv_cache=2,token_ids=[1,2])
    class Scheduler:
        def __init__(self):
            self.active_requests=[request]
        def update_requests(self):
            request.token_ids.append(3)
            completed=self.active_requests
            self.active_requests=[]
            return completed
    original=dict(Scheduler.__dict__)
    with pytest.raises(RuntimeError):
        with observe_scheduler(Scheduler,dense=True,path=tmp_path/'iterations.jsonl') as obs:
            Scheduler().update_requests()
            assert obs['records'][0]['ttft_s'] is not None
            assert obs['records'][0]['latency_s']>=obs['records'][0]['ttft_s']
            assert len(obs['dense_logs'])==1
            obs['dense_logs'][0].finish()
            raise RuntimeError('generation failed')
    assert dict(Scheduler.__dict__)==original
    assert trace_summary(tmp_path/'iterations.jsonl')['iterations']==1


def test_pairing_uses_checkpoint_inputs_and_seed_and_reports_time_separately():
    common=dict(checkpoint_label='base',workload='natural',rep=1,seed=10,
                input_fingerprint='prompts',checkpoint_sha256='weights')
    rows=[dict(common,arm='dense',engine_seconds=20,output_tok_s=10),
          dict(common,arm='fixed',engine_seconds=15,output_tok_s=20)]
    result=comparison(rows)[0]
    assert result['throughput']['ratio']==pytest.approx(2)
    assert result['rollout_time']['ratio']==pytest.approx(20/15)
    assert result['throughput']['low'] is None
    rows[1]['seed']=11
    with pytest.raises(ValueError,match='unmatched'):
        comparison(rows)
    assert paired_ratio([1,1,1])==dict(ratio=1,low=1,high=1,pairs=3)


def test_rotation_headroom_excludes_switches_and_crossvalidates():
    rows=[]
    for cycle in range(8):
        for bindex,budget in enumerate((.03,.05,.10)):
            for window in range(4):
                for it in range(8):
                    rows.append(dict(kind='iteration',run='a',window=cycle*12+bindex*4+window,
                                     budget=budget,wall_s=1000 if window==0 else (.009 if budget==.03 else .01),
                                     batch_size=16,kv_tokens=16*8192,committed_tokens=16))
    result=rotation_headroom(rows)
    assert result['available'] and result['matched_cycles']==8
    assert result['oracle_twofold_gain_vs_005']==pytest.approx(1/.9-1)


def test_resume_reuses_only_identical_completed_cells(tmp_path,monkeypatch):
    config=dict(seed=1)
    p=tmp_path/'cells'/'cell'/'result.json'
    from sparsespec_rl.rollout_experiment import digest
    write_json(p,dict(passed=True,cell_fingerprint=digest(config)))
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('must reuse without a worker'))
    assert run_cell(tmp_path,'cell',config,1)['passed']
    with pytest.raises(ValueError,match='fingerprint'):
        run_cell(tmp_path,'cell',dict(seed=2),1)


@pytest.mark.parametrize('has_failure_json',[True,False])
def test_worker_failure_surfaces_root_exception_in_main_job_log(tmp_path,monkeypatch,has_failure_json):
    import sparsespec_rl.rollout_experiment as experiment
    class Process:
        def __init__(self,command,stdout,stderr,**kwargs):
            stderr.write('native traceback: test kernel error\n');stderr.flush()
            if has_failure_json:
                config=json.loads(Path(command[-1]).read_text())
                write_json(Path(config['directory'])/'failure.json',dict(error='TestError: original worker exception'))
        def wait(self,timeout):
            return 1
    monkeypatch.setattr(experiment.subprocess,'Popen',Process)
    with pytest.raises(RuntimeError,match='test kernel error') as error:
        run_cell(tmp_path,'failed-cell',dict(seed=1),1)
    if has_failure_json:
        assert 'original worker exception' in str(error.value)
    assert not (tmp_path/'cells/failed-cell/result.json').exists()


def test_report_archive_contains_metrics_and_no_weights_or_traces(tmp_path):
    import tarfile
    write_json(tmp_path/'manifest.json',{'test':True})
    (tmp_path/'model.safetensors').write_bytes(b'not included')
    (tmp_path/'iterations.jsonl').write_text('not included')
    result=report(tmp_path)
    assert not result['passed']
    with tarfile.open(tmp_path/'metrics.tar.gz') as tar:
        names=tar.getnames()
    assert 'summary.json' in names and 'metrics.csv' in names
    assert not any('safetensors' in name or 'iterations' in name for name in names)


def test_preflight_is_cpu_only_checks_weight_headers_and_freezes_plan(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from transformers import Qwen3Config,Qwen3ForCausalLM,PreTrainedTokenizerFast,AutoModelForCausalLM
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from safetensors.torch import save_file
    vocabulary={'[pad]':0,'[unk]':1,'Question':2,'5':3}
    base=Tokenizer(WordLevel(vocabulary,unk_token='[unk]'));base.pre_tokenizer=WhitespaceSplit()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=base,unk_token='[unk]',pad_token='[pad]',
             eos_token='[pad]',chat_template="{{ messages[0]['content'] }}")
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=4,hidden_size=16,intermediate_size=32,
              num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=4,
              max_position_embeddings=20000,tie_word_embeddings=True))
    folder=tmp_path/'model';model.save_pretrained(folder);tokenizer.save_pretrained(folder)
    data=tmp_path/'data.jsonl'
    data.write_text(''.join(json.dumps(dict(id=i,prompt=[dict(role='user',content='Question')],answer='5'))+'\n' for i in range(20)))
    args=parser().parse_args(['--model',str(folder),'--data',str(data),'--out',str(tmp_path/'out')])
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('preflight queried CUDA'))
    monkeypatch.setattr(AutoModelForCausalLM,'from_pretrained',lambda *a,**k:pytest.fail('preflight loaded weights'))
    plan=preflight(args)
    assert plan['models']=={'base':str(folder)}
    assert plan['max_sampler_probability_bytes']==16*64*4*4
    assert not args.out.exists()
    assert not set(p['prompt_id'] for p in plan['natural']) & set(p['prompt_id'] for p in plan['seeds'])
    write_json(args.out/'manifest.json',plan)
    assert preflight(args)['fingerprint']==plan['fingerprint']
    args.prefill_chunk_size=2**30
    with pytest.raises(ValueError,match='sampler probability tensor'):
        preflight(args)
    args.prefill_chunk_size=64
    args.seed+=1
    with pytest.raises(ValueError,match='different plan'):
        preflight(args)
    args.seed-=1
    save_file({'model.embed_tokens.weight':torch.zeros(5,16)},str(folder/'model.safetensors'))
    with pytest.raises(ValueError,match='architecture'):
        preflight(args)


@pytest.mark.parametrize('arm',['dense','fixed','adaptive'])
def test_worker_collects_grouped_metrics_with_passive_gpu_mock(tmp_path,monkeypatch,arm):
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers')
    import transformers
    import sparsespec_rl.rollout_experiment as experiment
    import sparsespec_rl.inference as api
    from sparsespec_rl.inference.backend import GenerationBatch,Response
    from sparsespec_rl.controller.window import WindowModel
    from sparsespec_rl.sparsespec_hook import IterationStats,write_log,summarize

    for name in ('synchronize','reset_peak_memory_stats'):
        monkeypatch.setattr(torch.cuda,name,lambda:None)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda:(44*2**30,44*2**30))
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:35*2**30)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:34*2**30)
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**k:
                        SimpleNamespace(decode=lambda *a,**k:'Answer: 5'))
    monkeypatch.setattr(experiment,'run_metadata',lambda **k:{'test':True})
    class Scheduler:
        def __init__(self,requests):
            self.active_requests=requests
        def update_requests(self):
            completed=self.active_requests
            for r in completed:
                r.token_ids.extend([3,0])
            self.active_requests=[]
            return completed
    monkeypatch.setitem(sys.modules,'serve',ModuleType('serve'))
    monkeypatch.setitem(sys.modules,'serve.scheduler',ModuleType('serve.scheduler'))
    monkeypatch.setitem(sys.modules,'serve.scheduler.scheduler',SimpleNamespace(BaseScheduler=Scheduler))
    monkeypatch.setitem(sys.modules,'serve.scheduler.spec_scheduler',SimpleNamespace(SpecScheduler=Scheduler))
    calls=[]
    class Engine:
        def generate(self,prompts,samples,**kwargs):
            requests=[SimpleNamespace(request_id=i,len_input=len(ids),len_kv_cache=len(ids),token_ids=list(ids))
                      for i,ids in enumerate(ids for ids in prompts.values() for _ in range(samples))]
            Scheduler(requests).update_requests()
            if arm!='dense':
                path=tmp_path/'traces'/f'batch-{len(calls)+1:04d}.jsonl'
                iteration=IterationStats(0,0,.05,len(requests),2048,1,1,0,192,2048,6,5,6,.01,0)
                write_log(path,[iteration],[],summarize([iteration]))
            calls.append(kwargs)
            return GenerationBatch({key:[Response([3,0],'eos') for _ in range(samples)] for key in prompts},
                                   dict(wall_s=1.1,engine_wall_s=1,output_tokens=2*len(requests),kv_pool_tokens=200000))
        def close(self):
            pass
    def create(mode,model,**kwargs):
        if arm=='dense':
            assert mode=='sparsespec_dense' and kwargs['async_cpu']
        else:
            assert kwargs['window_controller_factory']().name.startswith('anchored' if arm=='adaptive' else 'fixed')
        return Engine()
    monkeypatch.setattr(api,'create_inference_backend',create)
    calibration=tmp_path/'calibration.json'
    WindowModel([.001,0,0,0],{'s=0.03':.77,'s=0.05':.8},num_min_budget=192).save(calibration)
    config=dict(directory=str(tmp_path),arm=arm,checkpoint_label='base',model='unused',tokenizer='unused',
                checkpoint_sha256='weights',engine_memory_gib=34,max_model_len=18432,batch_size=16,
                calibration=str(calibration),workload='natural',samples=8,max_new_tokens=4,temperature=1,seed=2,
                prompts=[dict(prompt_id=str(i),tokens=[1,2],answer='5') for i in range(2)])
    result=experiment.worker(config)
    assert result['passed'] and result['responses']==16 and result['reward_mean']==1
    assert result['output_tok_s']==32
    assert result['request_timing_coverage']==1
    assert len((tmp_path/'requests.jsonl').read_text().splitlines())==16
    assert calls[0]['max_new_tokens']==32 and calls[1]['max_new_tokens']==4


def test_completed_report_can_be_replotted_from_metrics_archive(tmp_path,monkeypatch):
    import tarfile
    import sparsespec_rl.rollout_experiment as experiment
    # An archive has compact cell measurements but no model, raw traces, or server directories.
    rows=[]
    for rep in (1,2,3):
        for arm,speed in [('dense',100),('fixed',150),('adaptive',153)]:
            rows.append(dict(checkpoint_label='base',workload='natural',rep=rep,seed=rep,
                arm=arm,input_fingerprint='same',checkpoint_sha256='same',engine_seconds=100/speed,
                output_tok_s=speed,mean_response_tokens=100,
                config=dict(directory='/missing/server/directory'),
                trace_metrics=dict(states={},budget_windows={'s=0.05':4},decision_windows=4),
                control_tokens=None))
    write_json(tmp_path/'manifest.json',dict(test=True))
    write_json(tmp_path/'cell-metrics.json',rows)
    (tmp_path/'requests.csv').write_text('preserved downloaded CSV\n')
    summary=report(tmp_path,status='complete')
    assert summary['passed'] and summary['completed_cells']==9
    assert (tmp_path/'requests.csv').read_text()=='preserved downloaded CSV\n'
    assert len(summary['comparisons'])==3
    assert next(r for r in summary['comparisons'] if r['comparison']=='fixed/dense')['throughput']['ratio']==pytest.approx(1.5)
    assert (tmp_path/'report.html').is_file()
    with tarfile.open(tmp_path/'metrics.tar.gz') as archive:
        assert 'cell-metrics.json' in archive.getnames()
