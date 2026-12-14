# Shared by every MIT Engaging job script and by submit.sh. Source it; don't run it.
#
# In a job:   SSRL_SELF=<this script>; source scripts/engaging/lib.sh; ssrl_job_start
#   - loads env.sh, turns off core dumps (they were 1 GB each in $HOME), forces HF offline
#   - checks the node (GPU type, driver, free GPU memory, scratch mounted, CUDA works).
#     A bad node is recorded in logs/bad_nodes.tsv and the job resubmits itself
#     excluding it (SSRL_RESUBMITS_LEFT times), moving any dependent jobs to the new one.

# H200 nodes known to lack the /orcd/scratch/orcd/012 mount (driver 620; job 30560379).
SSRL_STATIC_EXCLUDE="node3401-c1,node4100-c1"
SSRL_BAD_NODE_DAYS=7  # forget bad nodes after a week
SSRL_GPU_PATTERN=${SSRL_GPU_PATTERN:-"H200|H100 80GB HBM3|H100 SXM"}

ssrl_log() { echo "[$(date +%H:%M:%S)] $*"; }

ssrl_repo() { echo "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; }

ssrl_env() {  # cd to the repo, load env.sh (conda trips over `set -u`), offline HF
  cd "$(ssrl_repo)" || exit 2
  [ -f env.sh ] || { echo "ABORT: no env.sh (run scripts/engaging/setup.sh)"; exit 2; }
  local had_u=0; [[ $- == *u* ]] && had_u=1
  set +u
  # shellcheck disable=SC1091
  source env.sh
  [ "$had_u" = 1 ] && set -u
  # gcc 12's libstdc++ first: /lib64's (GLIBCXX_3.4.25) is too old for the env's librapids_logger,
  # which pillar's top-k kernel loads (job 30640664: every sparse run died, dense passed).
  local gcclib; gcclib=$(dirname "$(dirname "$(command -v gcc)")")/lib64
  [ -e "$gcclib/libstdc++.so.6" ] || { echo "ABORT: no libstdc++ in $gcclib (module load gcc/12.2.0?)"; exit 2; }
  case ":${LD_LIBRARY_PATH:-}:" in *":$gcclib:"*) ;; *) export LD_LIBRARY_PATH="$gcclib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;; esac
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export MAX_JOBS=${SLURM_CPUS_PER_TASK:-8}
  ulimit -c 0
  mkdir -p logs
}

ssrl_non_sxm_nodes() {  # H200 nodes that aren't 8-GPU HGX boards: the 2/4-GPU ones are H200 NVL
  # (node4010, node5105: ~23% slower bf16 than SXM), which would skew matched throughput numbers.
  sinfo -h -N -o "%N %G" 2>/dev/null | awk '$2 ~ /gpu:h200:/ && $2 !~ /gpu:h200:8(\(|$)/ {print $1}' | sort -u
}

ssrl_exclude_list() {  # static list + nodes recorded bad in the last SSRL_BAD_NODE_DAYS days
  # (+ non-SXM H200 nodes when SSRL_SXM_ONLY=1, as for the sweeps)
  local cutoff=$(( $(date +%s) - SSRL_BAD_NODE_DAYS * 86400 ))
  { tr ',' '\n' <<<"$SSRL_STATIC_EXCLUDE"
    if [ -f logs/bad_nodes.tsv ]; then awk -F'\t' -v c="$cutoff" '$2 >= c {print $1}' logs/bad_nodes.tsv; fi
    if [ "${SSRL_SXM_ONLY:-0}" = 1 ]; then ssrl_non_sxm_nodes; fi
  } | grep -v '^$' | sort -u | paste -sd, -
}

ssrl_node_check() {  # prints why this node can't run our jobs and returns 1, or returns 0
  local out name drv used i
  out=$(timeout 60 nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader,nounits 2>&1) \
    || { echo "nvidia-smi failed: ${out:0:200}"; return 1; }
  IFS=, read -r name drv used <<<"$(head -1 <<<"$out")"
  name=$(xargs <<<"$name"); drv=$(xargs <<<"$drv"); used=$(xargs <<<"$used")
  [[ "$name" =~ $SSRL_GPU_PATTERN ]] || { echo "GPU '$name' does not match /$SSRL_GPU_PATTERN/"; return 1; }
  [[ "${drv%%.*}" =~ ^[0-9]+$ ]] && [ "${drv%%.*}" -ge 570 ] || { echo "driver '$drv' < 570"; return 1; }
  [ "${used%%.*}" -lt 2048 ] 2>/dev/null || { echo "GPU already has ${used} MiB in use"; return 1; }
  for i in 1 2 3; do ls "$SSRL_SCRATCH" >/dev/null 2>&1 && break; sleep 5; done  # autofs may need a moment
  [ -d "$SSRL_SCRATCH" ] && [ -d results/ ] || { echo "scratch $SSRL_SCRATCH not mounted"; return 1; }
  echo "${SLURM_JOB_ID:-} $(hostname) $(date +%s)" > results/.write_test 2>/dev/null || { echo "results/ not writable"; return 1; }
  out=$(timeout 300 python -c "import torch; x = torch.ones(4096, 4096, device='cuda'); torch.cuda.synchronize(); print(torch.cuda.get_device_name(), float((x @ x)[0, 0]))" 2>&1) \
    || { echo "torch cannot use the GPU: $(tail -n 1 <<<"$out")"; return 1; }
  return 0
}

ssrl_sbatch() {  # sbatch without this job's SLURM_*/SBATCH_* variables leaking into the new job's options
  local unset_args=() v
  for v in $(compgen -e | grep -E '^(SLURM|SBATCH)_'); do unset_args+=(-u "$v"); done
  env "${unset_args[@]}" sbatch "$@"
}

ssrl_resubmit() {  # ssrl_resubmit VAR=value...  -> submits this job script again, prints the new job id
  local limit; limit=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null)
  local exports="ALL"; local kv; for kv in "$@"; do exports+=",$kv"; done
  local account=()
  if [[ -n "${SSRL_SBATCH_ACCOUNT:-}" ]]; then account+=(--account="$SSRL_SBATCH_ACCOUNT"); fi
  ssrl_sbatch "${account[@]}" --parsable --job-name="$SLURM_JOB_NAME" --partition="$SLURM_JOB_PARTITION" \
    ${limit:+--time="$limit"} --exclude="$(ssrl_exclude_list)" --export="$exports" \
    "$SSRL_SELF" "${SSRL_ARGV[@]}"
}

ssrl_move_dependents() {  # ssrl_move_dependents <old_job> <new_job>: before <old_job> fails
  local old=$1 new=$2 j dep
  squeue -u "$USER" -h -t PD -o "%i %E" 2>/dev/null | while read -r j dep; do
    [[ "$dep" == *"$old"* ]] || continue
    dep=$(sed -E 's/\([a-z_]+\)//g' <<<"$dep"); dep=${dep//$old/$new}
    if scontrol update JobId="$j" Dependency="$dep"; then ssrl_log "job $j now waits on $new ($dep)"
    else ssrl_log "WARNING: could not move job $j's dependency to $new"; fi
  done
}

ssrl_bad_node() {  # ssrl_bad_node <reason>: record, resubmit elsewhere, exit 3 (never returns)
  local reason=$* node=${SLURMD_NODENAME:-$(hostname -s)} left=${SSRL_RESUBMITS_LEFT:-0} new
  printf '%s\t%s\t%s\t%s\n' "$node" "$(date +%s)" "${SLURM_JOB_ID:-}" "$reason" >> logs/bad_nodes.tsv
  ssrl_log "BAD NODE $node: $reason"
  if [ "$left" -gt 0 ] && [ -n "${SSRL_SELF:-}" ]; then
    if new=$(ssrl_resubmit "SSRL_RESUBMITS_LEFT=$((left - 1))"); then
      ssrl_log "resubmitted as job $new excluding $(ssrl_exclude_list) ($((left - 1)) resubmits left)"
      ssrl_move_dependents "$SLURM_JOB_ID" "$new"
    else
      ssrl_log "ERROR: resubmission failed"
    fi
  else
    ssrl_log "no resubmits left; not resubmitting"
  fi
  exit 3
}

ssrl_job_start() {  # env + banner + node check
  : "${SSRL_SELF:?set SSRL_SELF to this job script before ssrl_job_start}"
  [ -n "${SSRL_ARGV+x}" ] || SSRL_ARGV=()
  ssrl_env
  echo "job=${SLURM_JOB_ID} name=${SLURM_JOB_NAME} partition=${SLURM_JOB_PARTITION} node=${SLURMD_NODENAME}" \
       "repo=$(git rev-parse --short HEAD 2>/dev/null) sparsespec=${SSRL_SPARSESPEC_COMMIT:0:12}" \
       "resubmits_left=${SSRL_RESUBMITS_LEFT:-0} chain_left=${SSRL_CHAIN_LEFT:-0}"
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv 2>&1 | head -3
  local why
  why=$(ssrl_node_check) || ssrl_bad_node "$why"
  ssrl_log "node check passed"
}

ssrl_step() {  # ssrl_step <name> <logdir> <cmd...>: run, tee to <logdir>/<name>.log, return its status
  local name=$1 dir=$2; shift 2
  echo; ssrl_log "==== $name"
  "$@" 2>&1 | tee "$dir/$name.log"
  local rc=${PIPESTATUS[0]}
  ssrl_log "==== $name: $([ "$rc" = 0 ] && echo pass || echo "fail (rc $rc)")"
  return "$rc"
}

ssrl_continue() {  # submit one more job for this plan if cells wait and fewer than SSRL_PARALLEL jobs
  # of this name are live IN THIS PARTITION (normal + preemptable chunks can share one sweep)
  local left=${SSRL_CHAIN_LEFT:-0} pending live new
  pending=$(python scripts/engaging/runner.py status --plan "$SSRL_PLAN" --out "$SSRL_OUT" --field pending_runnable 2>/dev/null || echo 0)
  [ "${pending:-0}" -gt 0 ] || { ssrl_log "no runnable cells left"; return 0; }
  [ "$left" -gt 0 ] || { ssrl_log "chain budget used up; $pending cells still pending"; return 0; }
  live=$(squeue -u "$USER" -h -n "$SLURM_JOB_NAME" -p "$SLURM_JOB_PARTITION" -t PD,R,CF -o %i 2>/dev/null | grep -vx "$SLURM_JOB_ID" | wc -l)
  [ "$live" -lt "${SSRL_PARALLEL:-1}" ] || { ssrl_log "$live other $SLURM_JOB_PARTITION jobs of $SLURM_JOB_NAME still live"; return 0; }
  if new=$(ssrl_resubmit "SSRL_CHAIN_LEFT=$((left - 1))" "SSRL_RESUBMITS_LEFT=3"); then
    ssrl_log "submitted continuation job $new for $pending pending cells"
    ssrl_move_dependents "$SLURM_JOB_ID" "$new"  # e.g. sweeps waiting on an unfinished smoke
  else
    ssrl_log "ERROR: continuation submit failed"
  fi
}
