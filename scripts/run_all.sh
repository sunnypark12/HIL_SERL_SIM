#!/usr/bin/env bash
# Submit one array per arm; array task id = seed. Demos are generated inside each job.
#   bash scripts/run_all.sh A                     # seeds 0-9
#   SEEDS=5-9 bash scripts/run_all.sh A           # only seeds 5-9 (e.g. topping A up from 5 to 10)
#   bash scripts/run_all.sh B C R C_p70 C_p97     # R waits for C seed by seed (aftercorr)
#   C_JOB=1234567 bash scripts/run_all.sh R       # R against a C array submitted earlier
#   C_JOB=done SEEDS=3,7 bash scripts/run_all.sh R  # R seeds whose C seed already finished (no dependency)
#   C_JOB=done bash scripts/run_all.sh A_demos R_uniform   # controls (C must be finished)
# Extra overrides for every job go after `--`:
#   bash scripts/run_all.sh C -- arm=pilot_C_rel trigger.signal=rel
set -euo pipefail
mkdir -p logs
SEEDS="${SEEDS:-0-9}"

declare -A CFG=([A]=configs/A_no_itv.yaml [B]=configs/B_rule.yaml [C]=configs/C_uncert.yaml
                [C_p70]=configs/C_p70.yaml [C_p97]=configs/C_p97.yaml
                [R]=configs/R_random.yaml [D]=configs/D_hgdagger.yaml
                [A_demos]=configs/A_demos.yaml [R_uniform]=configs/R_uniform.yaml)
ARMS=(); EXTRA=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--" ]]; then shift; EXTRA=("$@"); break; fi
  ARMS+=("$1"); shift
done

C_JOB="${C_JOB:-}"
for arm in "${ARMS[@]}"; do
  [[ -n "${CFG[$arm]:-}" ]] || { echo "unknown arm $arm"; exit 1; }
  dep=()
  if [[ "$arm" == R || "$arm" == R_uniform ]]; then  # both read C's takeover logs
    [[ -n "$C_JOB" ]] || { echo "R needs C: submit C in the same call, or set C_JOB=<jobid> (C_JOB=done if C's seeds finished)"; exit 1; }
    [[ "$C_JOB" == "done" ]] || dep=(--dependency="aftercorr:${C_JOB}")
  fi
  jid=$(sbatch --parsable --array="${SEEDS}" -J "hilserl_${arm}" "${dep[@]}" \
        scripts/slurm_array.sbatch "${CFG[$arm]}" "${EXTRA[@]}")
  echo "arm ${arm} seeds ${SEEDS}: job ${jid}"
  [[ "$arm" == "C" ]] && C_JOB="$jid"
done
