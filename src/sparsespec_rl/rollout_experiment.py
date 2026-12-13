"""Frozen rollout measurement; no training model, optimizer, or model downloads.

The coordinator is CPU-only. Each GPU cell owns a fresh native process, sharing
the same inference API, window hook and anchored controller as GRPO. Completed
cells are reusable only under an identical plan/content fingerprint.
"""
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from hashlib import sha256
from html import escape
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean
from time import perf_counter
import argparse
import base64
import csv
import gzip
import json
import math
import os
import random
import signal
import subprocess
import sys
import tarfile

from .results import json_compatible, run_metadata
from .grpo.provenance import file_digest, model_identity, source_identity

ARMS = ('dense', 'fixed', 'adaptive')
BUDGETS = (.03, .05, .10)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(json_compatible(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def quantiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return dict(p50=None, p95=None, p99=None)
    return {f'p{p}': values[min(len(values)-1, math.ceil(p/100*len(values))-1)] for p in (50,95,99)}


def paired_ratio(values):
    """Student-t interval on paired log ratios; repeated seeds, one GPU allocation.

    Describes repeat variability, not independent training seeds or hardware.
    """
    if not values or any(v <= 0 or not math.isfinite(v) for v in values):
        return dict(ratio=None, low=None, high=None, pairs=0)
    logs = list(map(math.log, values))
    center = mean(logs)
    low = high = None
    if len(logs) > 1:
        # Conservative two-sided 95% critical values (df 1..30); >30 uses df30.
        critical = [12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228,
                    2.201,2.179,2.160,2.145,2.131,2.120,2.110,2.101,2.093,2.086,
                    2.080,2.074,2.069,2.064,2.060,2.056,2.052,2.048,2.045,2.042][min(len(logs)-2,29)]
        se = math.sqrt(sum((x-center)**2 for x in logs)/(len(logs)-1)/len(logs))
        low, high = math.exp(center-critical*se), math.exp(center+critical*se)
    return dict(ratio=math.exp(center), low=low, high=high, pairs=len(values))


def preflight(args):
    """Validate all checkpoints, data, context lengths and output compatibility on CPU."""
    from transformers import AutoConfig, AutoTokenizer
    from .grpo.train import load_examples
    from .grpo.rollouts import chat_tokens

    models = {'base': str(Path(args.model).resolve())}
    for spec in args.checkpoint:
        label, separator, path = spec.partition('=')
        if not separator or not label or not all(c.isalnum() or c in '-_' for c in label) or label in models:
            raise ValueError('--checkpoint must be a unique LABEL=local-model-directory')
        models[label] = str(Path(path).resolve())
    if min(args.reps, args.prompts, args.group_size, args.batch_size, args.continuation_tokens,
           args.calibration_tokens, args.max_new_tokens, args.contexts[0], args.timeout, args.prefill_chunk_size) < 1:
        raise ValueError('counts, timeouts and context sizes must be positive')
    if args.batch_size < 16 or args.batch_size % 2 or args.group_size != 8:
        raise ValueError('paper rollout profile requires an even batch >=16 and group size 8')
    if len(set(args.contexts)) < 2 or min(args.contexts) < 1 or max(args.contexts) < 8192:
        raise ValueError('use at least two distinct context lengths, including >=8192')
    if not 0 < args.temperature or not math.isfinite(args.temperature) or not 0 <= args.seed < 2**32-1000:
        raise ValueError('invalid temperature or seed')
    if not math.isfinite(args.engine_memory_gib) or args.engine_memory_gib <= 4:
        raise ValueError('engine budget must exceed native Qwen weight memory')
    identities, reference = {}, None
    architecture = ('model_type','hidden_size','intermediate_size','num_hidden_layers',
                    'num_attention_heads','num_key_value_heads','head_dim','vocab_size','tie_word_embeddings')
    for label, model in models.items():
        from .inference.weights import weight_schema
        from safetensors import safe_open

        config = AutoConfig.from_pretrained(model, local_files_only=True)
        signature = {k:getattr(config,k,None) for k in architecture}
        if config.model_type != 'qwen3' or (reference is not None and signature != reference):
            raise ValueError('all checkpoints must share the original Qwen3 architecture')
        reference = signature
        if args.max_model_len > config.max_position_embeddings:
            raise ValueError('context limit exceeds checkpoint capacity')
        schema, _ = weight_schema(model)
        if not schema:
            raise ValueError(f'checkpoint has no weight schema: {model}')
        index=Path(model)/'model.safetensors.index.json'
        names=set(read_json(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}
        actual={}
        for name in names:
            with safe_open(str(Path(model)/name),framework='pt',device='cpu') as weights:
                for key in weights.keys():
                    if key in actual:
                        raise ValueError('duplicate tensor across checkpoint shards')
                    actual[key]=tuple(weights.get_slice(key).get_shape())
        if config.tie_word_embeddings and 'lm_head.weight' not in actual:
            actual['lm_head.weight']=actual.get('model.embed_tokens.weight')
        if actual!=schema:
            raise ValueError(f'checkpoint weights do not match architecture: {model}')
        identities[label] = model_identity(model)
        if not identities[label]['sha256']:
            raise ValueError(f'checkpoint has no local weights: {model}')
        # Formula matches Qwen3 tied unique parameters; excludes activations/workspaces.
        h, hd, q, kv = config.hidden_size, config.head_dim, config.num_attention_heads, config.num_key_value_heads
        params = config.vocab_size*h + config.num_hidden_layers*(2*h*(q+kv)*hd +
                 3*h*config.intermediate_size + 2*h + 2*hd) + h
        if not config.tie_word_embeddings:
            params += config.vocab_size*h
        kv_bytes = 2*config.num_hidden_layers*kv*hd*2
        # Native fused sampling allocates float32 probabilities for every forward
        # row, including intermediate prefill rows. Bound this separately from KV.
        sampler_probability_bytes=args.batch_size*max(args.prefill_chunk_size,7)*config.vocab_size*4
        if sampler_probability_bytes>2**30:
            raise ValueError('prefill chunk/batch creates >1 GiB sampler probability tensor; lower --prefill-chunk-size')
        pool = int((args.engine_memory_gib*2**30-2*params)/kv_bytes)
        need = args.batch_size*(max(args.contexts)+max(args.continuation_tokens,args.calibration_tokens)+7)
        if pool < need:
            raise ValueError(f'KV estimate {pool} tokens cannot hold controlled full batch ({need}); lower batch/context or raise budget')
    tokenizer = AutoTokenizer.from_pretrained(models['base'], local_files_only=True)
    vocabulary=tokenizer.get_vocab()
    for label,model in models.items():
        other=AutoTokenizer.from_pretrained(model,local_files_only=True)
        if other.get_vocab()!=vocabulary or other.eos_token_id!=tokenizer.eos_token_id:
            raise ValueError(f'checkpoint tokenizer differs from base: {label}')
    rows = load_examples(args.data)
    count = args.prompts + 8
    if len(rows) < count:
        raise ValueError(f'dataset needs at least {count} unique prompts')
    picked = random.Random(args.seed).sample(rows, count)
    def tokenized(row):
        return dict(prompt_id=row['prompt_id'], answer=row['answer'],
                    tokens=list(chat_tokens(tokenizer,row['messages'],thinking=True)))
    natural = [tokenized(r) for r in picked[:args.prompts]]
    seeds = [tokenized(r) for r in picked[args.prompts:]]
    longest = max(len(p['tokens']) for p in natural+seeds)
    if max(longest+args.max_new_tokens, max(args.contexts)+max(args.continuation_tokens,args.calibration_tokens))+7 > args.max_model_len:
        raise ValueError('prompt + requested response + speculative headroom exceeds max model length')
    if longest+args.max_new_tokens <= max(args.contexts):
        raise ValueError('seed generation limit cannot reach the longest controlled context')
    packages = {}
    for name in ('torch','transformers','numpy','flashinfer-python'):
        try:
            packages[name]=version(name)
        except PackageNotFoundError:
            packages[name]=None
    settings={k:v for k,v in vars(args).items() if k not in
              ('preflight_only','report_only','worker_config','out','checkpoint','model','data')}
    plan=dict(format_version=1, models=models, identities=identities, data_sha256=file_digest(args.data),
              source_sha256=source_identity(), packages=packages, settings=settings,
              architecture=reference, natural=natural, seeds=seeds,
              estimated_kv_pool_tokens=pool, kv_bytes_per_token=kv_bytes,
              max_sampler_probability_bytes=sampler_probability_bytes,
              timing_scope='Native engine wall time includes prefill, scheduling and hooks; excludes startup, warmup and trace serialization.',
              quality_scope='Training-dataset diagnostic rewards, not held-out accuracy.',
              controller='AnchoredWindowController; k=6, floor=192, window=cycle=8, budgets=[0.03,0.05]')
    plan['fingerprint']=digest(plan)
    existing=Path(args.out)/'manifest.json'
    if existing.exists() and read_json(existing)['fingerprint'] != plan['fingerprint']:
        raise ValueError('output belongs to a different plan/source/data/checkpoint/environment; use a new --out')
    return plan


def select_prefixes(seed_outputs, contexts):
    """Disjoint calibration/evaluation parent prompts; genuine sampled math continuations."""
    groups = defaultdict(list)
    for row in seed_outputs:
        output = row['output_tokens'][:-1] if row['finish_reason']=='eos' else row['output_tokens']
        tokens = row['tokens'] + output
        if len(tokens) >= max(contexts):
            groups[row['prompt_id']].append({**row, 'tokens':tokens, 'output_tokens':None})
    by_half = {name:[] for name in ('calibration','evaluation')}
    for prompt, candidates in groups.items():
        row = candidates[0]
        by_half[row['partition']].append(row)
    if any(len(v)<2 for v in by_half.values()):
        raise ValueError('Need >=2 distinct long math prefixes in each seed partition; increase seed samples/length, not padding.')
    return {name:[{k:r[k] for k in ('prompt_id','answer','tokens')} for r in rows[:2]]
            for name,rows in by_half.items()}


def engine_kwargs(config):
    from .controller.base import FixedController, RotatingController
    from .controller.anchored import AnchoredConfig, AnchoredWindowController
    from .controller.window import WindowModel
    common=dict(max_model_len=config['max_model_len'],max_batch_size=config['batch_size'],
                max_mem_per_rank=config['engine_memory_gib'],num_min_budget=192,
                spec_stride=6,budget_ratio=.05,async_cpu=True,
                chunk_size=config.get('prefill_chunk_size',64))
    if config['arm']=='dense':
        return common
    if config['arm']=='rotate':
        factory=lambda:RotatingController(BUDGETS,period=4)
    elif config['arm']=='adaptive':
        model=WindowModel.load(config['calibration'])
        if (model.k,model.cycle,model.window,model.num_min_budget)!=(6,8,8,192):
            raise ValueError('calibration settings differ from the training window interface')
        factory=lambda:AnchoredWindowController(model,AnchoredConfig(budgets=(.03,.05),default=.05))
    else:
        factory=lambda:FixedController(.05)
    return dict(common,window_controller_factory=factory,controller_window=8,
                profile_dir=str(Path(config['directory'])/'traces'))


@contextmanager
def observe_scheduler(scheduler, *, dense, path, clock=perf_counter):
    """Passive host observation; no token, admission, sampling or budget changes.

    Queue-inclusive latency/TTFT start at generate entry. Speculative TTFT is the
    first visible committed token, not the draft. Host timestamps are not kernel
    timings. All arms receive this same observer.
    """
    from .sparsespec_hook import install_dense
    names=('__init__','update_requests','_ssrl_dense_patched')
    original={n:scheduler.__dict__.get(n) for n in names}
    logs=[]
    records={}
    start=clock()
    overhead=[0.0]
    try:
        if dense:
            install_dense(scheduler,log_path=path,registry=logs)
        update=scheduler.update_requests
        def observed(instance,*a,**kw):
            before=clock()
            active=list(instance.active_requests)
            overhead[0]+=clock()-before
            result=update(instance,*a,**kw)
            stamp=clock()
            completed=result if isinstance(result,(list,tuple)) else []
            complete_ids={id(r) for r in completed}
            for r in {id(r):r for r in [*active,*instance.active_requests,*completed]}.values():
                count=max(0,len(r.token_ids)-int(r.len_input))
                row=records.setdefault(int(r.request_id),dict(request_id=int(r.request_id),ttft_s=None,latency_s=None))
                if count and row['ttft_s'] is None:
                    row['ttft_s']=stamp-start
                if id(r) in complete_ids:
                    row['latency_s']=stamp-start
            overhead[0]+=clock()-stamp
            return result
        scheduler.update_requests=observed
        yield dict(records=records,overhead=overhead,dense_logs=logs)
    finally:
        for name,value in original.items():
            if value is None:
                if name in scheduler.__dict__:
                    delattr(scheduler,name)
            else:
                setattr(scheduler,name,value)


def trace_summary(path):
    """Mixed-iteration state metrics; draft/verify kernel times are not separable."""
    states=defaultdict(lambda:dict(iterations=0,seconds=0.0,tokens=0,drafted=0,accepted=0,draft_kv_tokens=0,verify_kv_tokens=0))
    decisions=Counter();budgets=Counter();switches=0;last=None
    decision_times=[];active=[];max_kv=0;floor05=0;floor03=0;windows=0;iterations=0
    final={}
    promotions=[];decision_states=Counter();draft_iterations=floor_iterations=0
    with Path(path).open() as stream:
        for line in stream:
            row=json.loads(line)
            if row['kind']=='summary':
                final=row
            elif row['kind']=='decision':
                windows+=1;decisions[row['reason']]+=1;budgets[row['budget']]+=1
                decision_times.append(row['t_decide_s'])
                switches+=last is not None and last!=row['budget'];last=row['budget']
                b=row['batch_size']
                if b:
                    state=f'B2^{int(math.log2(b))}/ctx2^{int(math.log2(max(1,row["kv_tokens"]/b)))}'
                    decision_states[f'{state}/{row["budget"]}/{row["reason"]}']+=1
                if row['reason'] in ('promote','revert'):
                    promotions.append(row)
                # Exact only for B=1; larger batches need the actual per-request contexts.
                if row['batch_size']==1:
                    floor05+=row['kv_tokens']<=3840;floor03+=row['kv_tokens']<=6400
            elif row['kind']=='iteration':
                b=row['batch_size'];iterations+=1;active.append(b);max_kv=max(max_kv,row['kv_tokens'])
                if b and row['wall_s']>0:
                    key=f'B2^{int(math.log2(b))}/ctx2^{int(math.log2(max(1,row["kv_tokens"]/b)))}'
                    s=states[key];s['iterations']+=1;s['seconds']+=row['wall_s'];s['tokens']+=row['committed_tokens']
                    s['drafted']+=row['drafted_tokens'];s['accepted']+=row['accepted_tokens']
                    s['draft_kv_tokens']+=row['draft_kv_tokens'];s['verify_kv_tokens']+=row['verify_kv_tokens']
                if row['n_draft']:
                    draft_iterations+=1
                    floor_iterations+=row['draft_kv_tokens']==192*row['n_draft']
    return dict(states=dict(states),iterations=iterations,decision_windows=windows,
                decisions_by_reason=dict(decisions),budget_windows=dict(budgets),switches=switches,
                decision_latency_s=quantiles(decision_times),active_batch=quantiles(active),
                fraction_iterations_batch_ge16=sum(b>=16 for b in active)/len(active) if active else 0,
                max_live_kv_tokens=max_kv,hook_summary=final,promotions=promotions,
                decisions_by_state=dict(decision_states),
                floor_sized_draft_iterations_fraction=floor_iterations/draft_iterations if draft_iterations else None)


def worker(config):
    if config.get('source_sha256') and source_identity()!=config['source_sha256']:
        raise RuntimeError('source changed since preflight; use a new output directory after code changes')
    import torch
    from transformers import AutoTokenizer
    from .inference import create_inference_backend
    from .sparsespec_hook import install_sync_timer
    from .grpo.rewards import reward,extract_answer

    directory=Path(config['directory']);directory.mkdir(parents=True,exist_ok=True)
    def gpu_sample():
        try:
            return subprocess.run(['nvidia-smi','--query-gpu=name,uuid,driver_version,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used',
                                   '--format=csv,noheader'],capture_output=True,text=True,timeout=10,check=True).stdout.strip()
        except (OSError,subprocess.SubprocessError):
            return None
    print(f"Stage: native startup arm={config['arm']} checkpoint={config['checkpoint_label']}",flush=True)
    free,total=torch.cuda.mem_get_info()
    print(f'Torch {torch.__version__}; CUDA {torch.version.cuda}; free={free/2**30:.2f} GiB total={total/2**30:.2f} GiB',flush=True)
    if free/2**30 < config['engine_memory_gib']+4:
        raise RuntimeError('Insufficient free VRAM for configured engine plus 4 GiB workspace reserve')
    mode='sparsespec_dense' if config['arm']=='dense' else ('sparsespec_adaptive' if config['arm']=='adaptive' else 'sparsespec_fixed')
    tokenizer=AutoTokenizer.from_pretrained(config['tokenizer'],local_files_only=True)
    cold=perf_counter()
    engine=create_inference_backend(mode,config['model'],**engine_kwargs(config))
    cold=perf_counter()-cold
    startup_peak=torch.cuda.max_memory_allocated()
    try:
        install_sync_timer()
        prompts={str(i):r['tokens'] for i,r in enumerate(config['prompts'])}
        print('Stage: warmup (excluded from measurement)',flush=True)
        warm=engine.generate(dict(list(prompts.items())[:2]),1,max_new_tokens=32,temperature=1.0,seed=17)
        gpu_before=gpu_sample()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        if config['arm']=='dense':
            from serve.scheduler.scheduler import BaseScheduler as Scheduler
        else:
            from serve.scheduler.spec_scheduler import SpecScheduler as Scheduler
        print(f"Stage: measured call workload={config['workload']} Bmax={config['batch_size']} responses={len(prompts)*config['samples']}",flush=True)
        dense_log=directory/'iterations.jsonl'
        with observe_scheduler(Scheduler,dense=config['arm']=='dense',path=dense_log) as observation:
            batch=engine.generate(prompts,config['samples'],max_new_tokens=config['max_new_tokens'],
                                  temperature=config['temperature'],seed=config['seed'])
            if config['arm']=='dense':
                if len(observation['dense_logs'])!=1:
                    raise RuntimeError('expected exactly one dense scheduler')
                observation['dense_logs'][0].finish()
        trace=dense_log if config['arm']=='dense' else sorted((directory/'traces').glob('batch-*.jsonl'))[-1]
        traced=trace_summary(trace)
        response_rows=[];seed_rows=[];control_tokens={}
        timing=iter(sorted(observation['records'].values(),key=lambda r:r['request_id']))
        with (directory/'requests.jsonl').open('w') as stream:
            for key,group in batch.outputs.items():
                source=config['prompts'][int(key)]
                for sample,response in enumerate(group):
                    ids=list(response.response_token_ids)
                    text=tokenizer.decode(ids[:-1] if response.finish_reason=='eos' else ids,skip_special_tokens=False)
                    record=dict(prompt_id=source['prompt_id'],sample=sample,input_tokens=len(source['tokens']),
                                output_tokens=len(ids),finish_reason=response.finish_reason,token_sha256=digest(ids),
                                extracted_answer=extract_answer(text),
                                reward=reward(text,source['answer'],response.finish_reason) if config['workload']=='natural' else None,
                                **next(timing,dict(ttft_s=None,latency_s=None)))
                    if len(ids)>1 and record['ttft_s'] is not None and record['latency_s'] is not None:
                        record['mean_post_ttft_token_interval_s']=(record['latency_s']-record['ttft_s'])/(len(ids)-1)
                    # Continued reasoning may already contain </think>; answer grading is natural-only.
                    stream.write(json.dumps(json_compatible(record),allow_nan=False)+'\n');response_rows.append(record)
                    if config['workload']=='seeds':
                        seed_rows.append(dict(source,output_tokens=ids,finish_reason=response.finish_reason))
                    if config['workload']=='control':
                        control_tokens[f'{key}/{sample}']=ids
                    if sample==0 and int(key)<2:
                        with (directory/'examples.jsonl').open('a') as examples:
                            examples.write(json.dumps(dict(prompt_id=source['prompt_id'],finish_reason=response.finish_reason,
                                                           answer=source['answer'],output_start=text[:500],output_end=text[-3500:]))+'\n')
        metrics=batch.metrics
        engine_time=metrics['engine_wall_s']
        if engine_time<=0 or len(response_rows)!=len(prompts)*config['samples']:
            raise RuntimeError('invalid timing or incomplete response groups')
        summary=traced['hook_summary']
        by=summary.get('by_budget',{})
        drafted=sum(r['drafted'] for r in by.values());accepted=sum(r['accepted'] for r in by.values())
        committed=sum(r['committed'] for r in by.values());verified=committed-accepted
        if seed_rows:
            with gzip.open(directory/'seed-outputs.json.gz','wt') as stream:
                json.dump(seed_rows,stream)
        peak_reserved=torch.cuda.max_memory_reserved();peak_allocated=torch.cuda.max_memory_allocated()
        result=dict(passed=True,checkpoint_label=config['checkpoint_label'],arm=config['arm'],
                    workload=config['workload'],rep=config.get('rep'),seed=config['seed'],
                    input_fingerprint=digest(config['prompts']),checkpoint_sha256=config['checkpoint_sha256'],
                    config=config,engine_seconds=engine_time,api_seconds=metrics['wall_s'],cold_seconds=cold,
                    warmup_seconds=warm.metrics['wall_s'],output_tokens=batch.metrics['output_tokens'],
                    output_tok_s=batch.metrics['output_tokens']/engine_time,
                    mean_response_tokens=mean(r['output_tokens'] for r in response_rows),
                    truncated=sum(r['finish_reason']=='length' for r in response_rows),responses=len(response_rows),
                    reward_mean=mean(r['reward'] for r in response_rows) if config['workload']=='natural' else None,
                    acceptance=accepted/drafted if drafted else None,
                    sampler_tau=committed/verified if verified>0 and drafted else None,
                    controller_decide_seconds=summary.get('decide_s'),
                    controller_hook_seconds=summary.get('overhead',{}).get('hook_s') if config['arm']!='dense' else None,
                    passive_observer_seconds=observation['overhead'][0],
                    ttft_s=quantiles(r['ttft_s'] for r in response_rows),
                    request_latency_s=quantiles(r['latency_s'] for r in response_rows),
                    request_timing_coverage=sum(r['latency_s'] is not None for r in response_rows)/len(response_rows),
                    peak_allocated_bytes=peak_allocated,peak_reserved_bytes=peak_reserved,
                    startup_peak_allocated_bytes=startup_peak,
                    graph_captured_tokens=(metrics['graph_captured_tokens']-warm.metrics.get('graph_captured_tokens',0)) if metrics.get('graph_captured_tokens') is not None else None,
                    graph_padded_tokens=(metrics['graph_padded_tokens']-warm.metrics.get('graph_padded_tokens',0)) if metrics.get('graph_padded_tokens') is not None else None,
                    kv_pool_tokens=metrics.get('kv_pool_tokens'),trace=str(trace),trace_metrics=traced,
                    control_tokens=control_tokens or None,
                    gpu_before=gpu_before,gpu_after=gpu_sample(),
                    meta=run_metadata(seed=config['seed'],checkpoint_id=config['checkpoint_sha256'],config=config))
        return result
    finally:
        print('Stage: close resident inference engine',flush=True)
        engine.close()


def run_cell(root, name, config, timeout):
    cell=Path(root)/'cells'/name
    if (cell/'result.json').exists():
        result=read_json(cell/'result.json')
        if result['passed'] and result['cell_fingerprint']==digest(config):
            print('Reuse completed cell:',name,flush=True)
            return result
        raise ValueError(f'completed cell fingerprint mismatch: {name}')
    attempt=cell/f'attempt-{len(list(cell.glob("attempt-*")))+1:03d}'
    attempt.mkdir(parents=True)
    actual=dict(config,directory=str(attempt.resolve()))
    write_json(attempt/'config.json',actual)
    print('Stage: launch cell',name,flush=True)
    script=Path(__file__).resolve().parents[2]/'scripts/rollout_experiment.py'
    with (attempt/'stdout.log').open('w') as out,(attempt/'stderr.log').open('w') as err:
        process=subprocess.Popen([sys.executable,'-u',str(script),'--worker-config',str(attempt/'config.json')],
                                 stdout=out,stderr=err,start_new_session=True)
        try:
            code=process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            os.killpg(process.pid,signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise RuntimeError(f'worker timeout/interruption in {name}; see {attempt}/stderr.log')
    if code or not (attempt/'result.json').exists():
        detail=''
        failure=attempt/'failure.json'
        if failure.exists():
            try:
                detail='\nWorker exception: '+str(read_json(failure).get('error','unknown'))
            except (OSError,ValueError):
                pass
        # Keep native signals/aborts visible too: those cannot write failure.json.
        with (attempt/'stderr.log').open(errors='replace') as stream:
            tail=''.join(deque(stream,maxlen=50))[-16000:]
        if tail:
            detail+='\nWorker stderr tail:\n'+tail
        raise RuntimeError(f'cell {name} failed exit={code}; see {attempt}/stderr.log{detail}')
    result=read_json(attempt/'result.json')
    if not result.get('passed'):
        raise RuntimeError(f'cell {name} did not pass')
    result['cell_fingerprint']=digest(config)
    write_json(cell/'result.json',result)
    return result


def base_config(plan,label):
    s=plan['settings']
    return dict(checkpoint_label=label,model=plan['models'][label],tokenizer=plan['models']['base'],
                checkpoint_sha256=plan['identities'][label]['sha256'],
                source_sha256=plan['source_sha256'],batch_size=s['batch_size'],
                engine_memory_gib=s['engine_memory_gib'],max_model_len=s['max_model_len'],
                prefill_chunk_size=s['prefill_chunk_size'],
                samples=8,temperature=s['temperature'],seed=s['seed'],
                max_new_tokens=s['max_new_tokens'],arm='fixed',rep=None)


def collect(root):
    rows=[read_json(p) for p in sorted((Path(root)/'cells').glob('*/result.json'))]
    compact=Path(root)/'cell-metrics.json'
    return rows or (read_json(compact) if compact.exists() else [])


def comparison(results):
    grouped=defaultdict(dict)
    for row in results:
        if row['workload'] not in ('natural','context-2048','context-8192') and not row['workload'].startswith('context-'):
            continue
        if row.get('rep') is not None:
            grouped[(row['checkpoint_label'],row['workload'],row['rep'])][row['arm']]=row
    pairs=defaultdict(list);times=defaultdict(list);issues=defaultdict(list)
    for (checkpoint,workload,rep),arms in grouped.items():
        for arm,baseline in (('fixed','dense'),('adaptive','dense'),('adaptive','fixed')):
            if arm in arms and baseline in arms:
                a,b=arms[arm],arms[baseline]
                if any(a[k]!=b[k] for k in ('input_fingerprint','checkpoint_sha256','seed')):
                    raise ValueError('unmatched cell pair')
                key=(checkpoint,workload,f'{arm}/{baseline}')
                environments=[r.get('meta',{}) for r in (a,b)]
                mismatches=[k for k in ('gpu_type','sparsespec_commit') if environments[0].get(k)!=environments[1].get(k)]
                if mismatches:
                    issues[key].append(dict(rep=rep,reason='incompatible GPU/native provenance',fields=mismatches))
                    continue
                if environments[0].get('host')!=environments[1].get('host'):
                    issues[key].append(dict(rep=rep,reason='pair crosses hosts; hardware drift may affect timing'))
                pairs[key].append(a['output_tok_s']/b['output_tok_s'])
                times[key].append(b['engine_seconds']/a['engine_seconds'])
    return [dict(checkpoint=k[0],workload=k[1],comparison=k[2],throughput=paired_ratio(pairs[k]),
                 rollout_time=paired_ratio(times[k]),comparison_issues=issues[k]) for k in sorted(set(pairs)|set(issues))]


def controls(results):
    groups=defaultdict(dict)
    for r in results:
        if r['workload']=='control':
            groups[r['checkpoint_label']][f"{r['arm']}-B{r['config']['batch_size']}"]=r
    out=[]
    for label,arms in groups.items():
        dense=arms.get('dense-B1')
        if not dense:
            continue
        for name,row in arms.items():
            if name=='dense-B1':
                continue
            pairs=[(dense['control_tokens'][k],v) for k,v in row['control_tokens'].items()]
            divergences=[next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))
                         for x,y in pairs if x!=y]
            out.append(dict(checkpoint=label,comparison=f'{name}/dense-B1',identical=sum(x==y for x,y in pairs),
                            requests=len(pairs),earliest_divergence=min(divergences) if divergences else None,
                            scope='Greedy numerical diagnostic only; distributional exactness is not established.'))
    return out


def report(root, status='incomplete', error=None):
    root=Path(root);rows=collect(root)
    summary=dict(status=status,passed=status=='complete',error=error,completed_cells=len(rows),
                 manifest='manifest.json',comparisons=comparison(rows),controls=controls(rows),
                 state_comparisons=state_comparisons(rows),
                 limitations=['One GPU allocation; intervals describe three paired timing repeats, not independent training runs.',
                              'Natural-rollout time depends on sampled response lengths; report token throughput alongside it.',
                              'Controlled contexts are sampled math continuation prefixes; EOS remains enabled.',
                              'Draft/verify GPU phase times and isolated GPU switch costs are unavailable in fused iterations.',
                              'TTFT/latency are host-observed committed-token timestamps including queueing.',
                              'No held-out accuracy or distributional-exactness claim.'])
    manifest=read_json(root/'manifest.json')
    if 'settings' in manifest:
        s=manifest['settings']
        summary['expected_cells']=3+len(manifest['models'])*(2*len(s['contexts'])+4+s['reps']*(1+len(s['contexts']))*3)
    adaptive=[r for r in rows if r['arm']=='adaptive' and r.get('rep') is not None]
    warnings=[]
    if adaptive and not any(r['trace_metrics'].get('switches',0) for r in adaptive):
        warnings.append('Adaptive has not switched budgets in measured cells; do not attribute differences to budget adaptation.')
    if any(r.get('request_timing_coverage',1)<1 for r in rows):
        warnings.append('Some request timing observations are missing; inspect coverage before interpreting latency percentiles.')
    if any(c['identical']<c['requests'] for c in summary['controls']):
        warnings.append('Greedy control divergences observed; inspect controls and retain the numerical/exactness limitation.')
    summary['warnings']=warnings
    write_json(root/'summary.json',summary)
    fields=('checkpoint_label','workload','arm','rep','seed','engine_seconds','api_seconds','cold_seconds',
            'warmup_seconds','output_tokens','output_tok_s','mean_response_tokens','responses','truncated',
            'reward_mean','acceptance','sampler_tau','controller_decide_seconds','controller_hook_seconds',
            'passive_observer_seconds','peak_allocated_bytes','peak_reserved_bytes','kv_pool_tokens','request_timing_coverage')
    with (root/'metrics.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r.get(k) for k in fields} for r in rows)
    request_files=[Path(r['config']['directory'])/'requests.jsonl' for r in rows if r.get('rep') is not None]
    if all(p.exists() for p in request_files):
        write_requests(root,rows)
    elif not (root/'requests.csv').exists():
        raise ValueError('request files missing; retain requests.csv when downloading metrics archive')
    examples=[]
    for r in rows:
        p=Path(r['config']['directory'])/'examples.jsonl'
        if p.exists() and r.get('rep') is not None:
            examples.extend(dict(json.loads(line),checkpoint=r['checkpoint_label'],workload=r['workload'],arm=r['arm'],rep=r['rep']) for line in p.open())
    if examples:
        (root/'examples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in examples))
    # Small cell records retain all aggregates/state/controller data, but not raw trace arrays or model weights.
    write_json(root/'cell-metrics.json',rows)
    charts=plot_report(root,rows,summary)
    table=''.join('<tr>'+''.join(f'<td>{escape(str(r.get(k)))}</td>' for k in fields)+'</tr>' for r in rows)
    header=''.join(f'<th>{k}</th>' for k in fields)
    html=f'<!doctype html><meta charset="utf-8"><title>Frozen rollout experiment</title><style>body{{font:15px system-ui;margin:30px}}table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #ddd;padding:5px}}img{{max-width:1200px;width:100%}}pre{{white-space:pre-wrap}}</style><h1>Frozen rollout experiment</h1><p>Status: {status}; completed cells: {len(rows)}</p>'+charts+'<h2>Paired comparisons</h2><pre>'+escape(json.dumps(summary['comparisons'],indent=2))+'</pre><h2>Warnings</h2><ul>'+''.join('<li>'+escape(x)+'</li>' for x in warnings)+'</ul><h2>Limits</h2><ul>'+''.join('<li>'+escape(x)+'</li>' for x in summary['limitations'])+'</ul><h2>Cell measurements</h2><div style="overflow:auto"><table><tr>'+header+'</tr>'+table+'</table></div>'
    (root/'report.html').write_text(html)
    archive=root/'metrics.tar.gz'
    with tarfile.open(archive.with_suffix('.tmp'),'w:gz') as tar:
        for name in ('summary.json','manifest.json','metrics.csv','requests.csv','cell-metrics.json','report.html','rollout-metrics.png','workloads.json','headroom.json','examples.jsonl'):
            p=root/name
            if p.exists():
                tar.add(p,arcname=name)
        for p in sorted(root.glob('calibration-*.json')):
            tar.add(p,arcname=p.name)
    archive.with_suffix('.tmp').replace(archive)
    return summary


def state_comparisons(rows):
    """Pooled state bins are observational; rotation headroom is the matched estimate."""
    aggregate=defaultdict(lambda:[0,0.0])
    for r in rows:
        if r.get('rep') is None:
            continue
        for state,values in r['trace_metrics']['states'].items():
            key=(r['checkpoint_label'],r['workload'],state,r['arm'])
            aggregate[key][0]+=values['tokens'];aggregate[key][1]+=values['seconds']
    out=[]
    for (label,workload,state,arm),(tokens,seconds) in sorted(aggregate.items()):
        baseline=aggregate.get((label,workload,state,'dense'))
        rate=tokens/seconds if seconds else None
        dense_rate=baseline[0]/baseline[1] if baseline and baseline[1] else None
        out.append(dict(checkpoint=label,workload=workload,state=state,arm=arm,tokens=tokens,
                        seconds=seconds,output_tok_s=rate,
                        ratio_vs_dense=rate/dense_rate if dense_rate and rate else None,
                        scope='Separate trajectories in matching state bins, not paired rotation cycles.'))
    return out


def write_requests(root,rows):
    with (root/'requests.csv').open('w') as stream:
        fields2=('checkpoint','workload','arm','rep','prompt_id','sample','input_tokens','output_tokens',
                 'finish_reason','reward','extracted_answer','ttft_s','latency_s','mean_post_ttft_token_interval_s','token_sha256')
        writer=csv.DictWriter(stream,fieldnames=fields2,extrasaction='ignore');writer.writeheader()
        for r in rows:
            if r.get('rep') is None:
                continue
            p=Path(r['config']['directory'])/'requests.jsonl'
            for line in p.open():
                writer.writerow(dict(json.loads(line),checkpoint=r['checkpoint_label'],workload=r['workload'],arm=r['arm'],rep=r['rep']))


def plot_report(root,rows,summary):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return '<p>Install the reports extra and run --report-only to generate plots.</p>'
    measured=[r for r in rows if r.get('rep') is not None]
    if not measured:
        return ''
    keys=sorted({(r['checkpoint_label'],r['workload']) for r in measured})
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    for arm,color in zip(ARMS,('tab:gray','tab:blue','tab:orange')):
        points=[mean(r['output_tok_s'] for r in measured if (r['checkpoint_label'],r['workload'])==key and r['arm']==arm)
                if any((r['checkpoint_label'],r['workload'])==key and r['arm']==arm for r in measured) else float('nan') for key in keys]
        x=[i+(ARMS.index(arm)-1)*.24 for i in range(len(keys))]
        axes[0,0].bar(x,points,width=.24,label=arm,color=color)
    labels=['/'.join(k) for k in keys]
    axes[0,0].set_xticks(range(len(keys)),labels,rotation=30,ha='right')
    axes[0,0].set(title='Warm native-engine throughput (prefill included)',ylabel='Output tokens/s');axes[0,0].legend()
    comps=summary['comparisons']
    axes[0,1].axhline(1,color='gray',linestyle='--')
    for i,r in enumerate(comps):
        d=r['throughput']
        if d['ratio'] is None:
            continue
        axes[0,1].plot(i,d['ratio'],'o',color='tab:blue')
        if d['low'] is not None:
            axes[0,1].vlines(i,d['low'],d['high'],color='tab:blue')
    axes[0,1].set_xticks(range(len(comps)),[f"{r['checkpoint']}/{r['workload']}\n{r['comparison']}" for r in comps],rotation=45,ha='right',fontsize=7)
    axes[0,1].set(title='Paired geometric speedup; 95% log-t interval',ylabel='Throughput ratio')
    adaptive=[r for r in measured if r['arm']=='adaptive']
    for j,budget in enumerate(('s=0.03','s=0.05')):
        vals=[r['trace_metrics']['budget_windows'].get(budget,0)/max(1,r['trace_metrics']['decision_windows']) for r in adaptive]
        axes[1,0].bar(range(len(adaptive)),vals,bottom=[0]*len(vals) if j==0 else
                      [r['trace_metrics']['budget_windows'].get('s=0.03',0)/max(1,r['trace_metrics']['decision_windows']) for r in adaptive],label=budget)
    axes[1,0].set(title='Adaptive controller budget occupancy',ylabel='Fraction of decision windows',xlabel='Adaptive measured cell',ylim=(0,1));axes[1,0].legend()
    for arm in ARMS:
        rs=[r for r in measured if r['arm']==arm]
        axes[1,1].scatter([r['mean_response_tokens'] for r in rs],[r['engine_seconds'] for r in rs],label=arm)
    axes[1,1].set(title='Report response length alongside elapsed time',xlabel='Mean response tokens',ylabel='Native engine seconds');axes[1,1].legend()
    for ax in axes.flat:
        ax.grid(alpha=.2)
    p=root/'rollout-metrics.png';fig.savefig(p,dpi=150);plt.close(fig)
    return '<img alt="Rollout metrics" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'


def experiment(args,plan):
    from .controller.window import fit_window_model

    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    write_json(root/'manifest.json',plan)
    write_json(root/f'allocation-{os.environ.get("SLURM_JOB_ID","local")}.json',
               run_metadata(seed=args.seed,checkpoint_id=plan['identities']['base']['sha256'],config=vars(args)))
    def cell(name,config):
        result=run_cell(root,name,config,args.timeout)
        report(root)
        return result
    try:
        # Catch the largest-prefill workspace failure before expensive math seed
        # generation. Repeated tokens here are a memory fixture, never a timing
        # or quality workload; real generated prefixes are still used below.
        probe_prompts=[dict(row,tokens=(row['tokens']*(max(args.contexts)//len(row['tokens'])+1))[:max(args.contexts)])
                       for row in plan['natural'][:2]]
        for arm in ('fixed','dense'):
            cell(f'memory-probe-{arm}',dict(base_config(plan,'base'),arm=arm,workload='memory-probe',
                 prompts=probe_prompts,max_new_tokens=32))
        seed_prompts=[dict(row,partition='calibration' if i<4 else 'evaluation') for i,row in enumerate(plan['seeds'])]
        seed=cell('seed-prefixes',dict(base_config(plan,'base'),workload='seeds',prompts=seed_prompts,samples=4))
        with gzip.open(Path(seed['config']['directory'])/'seed-outputs.json.gz','rt') as stream:
            prefixes=select_prefixes(json.load(stream),args.contexts)
        def workload(name,context=None,partition='evaluation'):
            return plan['natural'] if name=='natural' else [dict(r,tokens=r['tokens'][:context]) for r in prefixes[partition]]
        write_json(root/'workloads.json',dict(natural=plan['natural'],prefixes=prefixes,
                  note='Real generated math prefixes; calibration and controlled evaluation parent IDs are disjoint.'))
        headrooms={}
        for label in plan['models']:
            common=base_config(plan,label)
            calibration_rows=[]
            for b in (args.batch_size//2,args.batch_size):
                for context in args.contexts:
                    r=cell(f'{label}-calibration-B{b}-L{context}',dict(common,arm='rotate',workload='calibration',
                           prompts=workload('context',context,'calibration'),batch_size=b,
                           max_new_tokens=args.calibration_tokens))
                    with Path(r['trace']).open() as stream:
                        calibration_rows.extend(dict(json.loads(line),run=r['trace']) for line in stream if '"kind": "iteration"' in line)
            model=fit_window_model(calibration_rows,window=8,k=6,cycle=8,num_min_budget=192)
            if set(model.alpha)!=set(f's={b:g}' for b in BUDGETS):
                raise ValueError('calibration did not observe all three budgets')
            model.meta.update(checkpoint_sha256=plan['identities'][label]['sha256'],
                              source_sha256=plan['source_sha256'],gpu=run_metadata(seed=None,checkpoint_id=None,config={})['gpus'],
                              calibration_prompt_ids=[r['prompt_id'] for r in prefixes['calibration']])
            calibration=root/f'calibration-{label}.json';model.save(calibration)
            # Existing matched-cycle headroom estimator, using three-budget rotation traces.
            from .analysis.rollout_headroom import rotation_headroom
            headrooms[label]=rotation_headroom(calibration_rows)
            write_json(root/'headroom.json',headrooms)
            for arm,b in (('dense',1),('dense',args.batch_size),('fixed',args.batch_size),('adaptive',args.batch_size)):
                cell(f'{label}-control-{arm}-B{b}',dict(common,arm=arm,workload='control',temperature=0,
                     prompts=workload('context',min(args.contexts)),batch_size=b,max_new_tokens=64,
                     calibration=str(calibration.resolve())))
            for rep in range(args.reps):
                order=ARMS[rep%3:]+ARMS[:rep%3]
                for name,context in [('natural',None),*[(f'context-{n}',n) for n in args.contexts]]:
                    for arm in order:
                        cell(f'{label}-{name}-rep{rep+1}-{arm}',dict(common,arm=arm,workload=name,rep=rep+1,
                             seed=args.seed+100+rep,prompts=workload(name,context),
                             max_new_tokens=args.max_new_tokens if name=='natural' else args.continuation_tokens,
                             calibration=str(calibration.resolve())))
        result=report(root,status='complete')
        print(f'Experiment complete: {root}/report.html; download {root}/metrics.tar.gz',flush=True)
        return result
    except Exception as error:
        report(root,status='failed',error=str(error))
        raise


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker-config',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--model',default=os.environ.get('SSRL_BASE','.')+'/models/Qwen3-1.7B')
    p.add_argument('--checkpoint',action='append',default=[],help='additional LABEL=local HF checkpoint/model directory')
    p.add_argument('--data',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--report-only',action='store_true')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--engine-memory-gib',type=float,default=34)
    p.add_argument('--prefill-chunk-size',type=int,default=64,
                   help='maximum prefill tokens per request/forward; bounds full-vocabulary sampler workspace')
    p.add_argument('--contexts',type=int,nargs='+',default=[2048,8192])
    p.add_argument('--prompts',type=int,default=8)
    p.add_argument('--group-size',type=int,default=8)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--temperature',type=float,default=1)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--max-new-tokens',type=int,default=16384)
    p.add_argument('--max-model-len',type=int,default=18432)
    p.add_argument('--continuation-tokens',type=int,default=2048)
    p.add_argument('--calibration-tokens',type=int,default=1024)
    p.add_argument('--timeout',type=int,default=7200,help='per-cell seconds; completed cells survive resubmission')
    return p


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if args.worker_config:
        config=read_json(args.worker_config)
        try:
            write_json(Path(config['directory'])/'result.json',worker(config))
        except Exception as error:
            write_json(Path(config['directory'])/'failure.json',dict(passed=False,error=repr(error)))
            raise
        return 0
    if args.out is None:
        p.error('--out is required')
    if args.report_only:
        previous=read_json(args.out/'summary.json')
        report(args.out,status=previous['status'],error=previous.get('error'))
        print(args.out/'report.html')
        return 0
    if args.data is None:
        p.error('--data is required')
    try:
        plan=preflight(args)
    except (OSError,TypeError,ValueError) as error:
        p.error(str(error))
    if args.preflight_only:
        print(json.dumps(dict(passed=True,scope='cpu_rollout_inputs',fingerprint=plan['fingerprint'],
                              checkpoints=list(plan['models']),estimated_kv_pool_tokens=plan['estimated_kv_pool_tokens'])))
        return 0
    import fcntl
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('another allocation is already using this output directory')
        experiment(args,plan)
    return 0
