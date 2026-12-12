# Short L40S GRPO memory probe

`grpo_probe` tests the proposed continuation resources before a long run. It
does not hash model/data/calibration files, write production checkpoints, or
change the existing checkpoint files. It reads each real step-10 checkpoint,
restores its FP32 training model and real Adam state, initializes the native
engine from original Qwen and installs the saved weights in place.

Each arm runs in an isolated process. The probe tokenizes the real dataset and
uses its longest prompt for two maximum-response-length backward/Adam updates,
one before generation and one after, with the inference pool resident. It
preallocates gradients to approximate later responses in the full training
accumulation. Between those updates, it generates eight responses at the full
4,096-token limit. EOS is ignored only in this synthetic memory fixture to avoid
a false pass from early completions. Sparse drafting/verification, admission and
sampling are native. Generated text and dummy optimization are not quality or
training results, and no probe state is saved for continuation.

The report requires observed concurrency of eight, eight full-length responses,
and at least 1 GiB of estimated headroom at peak reserved memory in every measured
phase. Estimated headroom accounts for non-PyTorch memory measured at each phase's
end; it is not continuous driver telemetry. An OOM or insufficient KV admission
fails the probe. The three-arm coordinator still attempts the remaining arms
after one fails, and retains per-worker stdout/stderr and summaries.

This verifies one length/concurrency fixture and two backward/update passes per
arm, not every future allocation pattern, sampling exactness, or overnight
reliability. It does not accumulate all 64 production responses or write a full
checkpoint. Original GRPO runs retain eight prompts and eight samples per step;
only resource/scheduling settings are being tested here.

Selected arms can be tested with `--backends dense adaptive`; only their
`--resume-dense` / `--resume-adaptive` arguments are then required. This avoids
needing the deleted step-10 fixed checkpoint after its successful step-20 save.

Training scoring now uses 128-token chunks with non-reentrant activation
checkpointing around rowwise cross entropy. It recomputes those scoring chunks
during backward instead of retaining full-response FP32 log-softmax matrices.
The HF forward still emits its response logits; this is a reduction in scoring
temporaries, not a claim of eliminating the whole response-vocabulary tensor.
The same probe must pass the headroom criterion before recommending long runs;
successful execution with a failed margin check is not a memory-safety pass.

After syncing code, submit directly on the cluster. No login-node model hash or
optimizer load runs before `sbatch`:

```bash
export SSRL_BASE=/home/jesusca/sparsespec-rl
export SSRL_GPU_TYPE=l40s
cd "$SSRL_BASE"
mkdir -p logs

probe_job=$(sbatch --parsable --export=ALL --gpus=l40s:1 \
  --time=00:30:00 --mem=128G \
  slurm/inference.sbatch grpo_probe \
  --data "$SSRL_BASE/data/dapo.jsonl" \
  --controller-model "$SSRL_BASE/grpo-controller-paper.json" \
  --resume-dense results/scratch/grpo-32588551-checkpoints/step-000010 \
  --resume-fixed results/scratch/grpo-32518652-checkpoints/step-000010 \
  --resume-adaptive results/scratch/grpo-32553380-checkpoints/step-000010 \
  --concurrency 8 --inference-memory-gb 8 --prefill-chunk-size 64 \
  --max-new-tokens 4096 --max-model-len 8192 --min-free-gib 1)

echo "Memory probe: $probe_job"
squeue -j "$probe_job"
```

The 30-minute value is an allocation cap, not a runtime prediction; queue time is
additional. This is one GPU allocation, running all three arms sequentially.

Read the result after completion:

```bash
sacct -j "$probe_job" --format=JobID,State,Elapsed,ExitCode
cat "results/scratch/grpo-memory-probe-${probe_job}/summary.json"
```

While running, per-arm stage and memory diagnostics are in:

```bash
tail -n 40 "results/scratch/grpo-memory-probe-${probe_job}/dense/stdout.log"
tail -n 40 "results/scratch/grpo-memory-probe-${probe_job}/fixed/stdout.log"
tail -n 40 "results/scratch/grpo-memory-probe-${probe_job}/adaptive/stdout.log"
```

If startup fails before those files exist, inspect `logs/inference-JOBID.out` and
`.err`. A passing summary is needed before recommending this resource profile for
all three long continuations. Concurrency alone cannot enlarge the KV pool; the
probe tests 8 GiB of engine memory instead of the previous 5 GiB.
