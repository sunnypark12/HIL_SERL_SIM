#!/usr/bin/env bash
# Submit one 5-seed array per arm (demos are generated inside each job).
#   bash scripts/run_all.sh A           # day 1: arm A only
#   bash scripts/run_all.sh A B C R     # later: R automatically waits for C, seed by seed
set -euo pipefail
mkdir -p logs

# demos are generated inside each job from the config (no shared file, nothing runs on the login node)

declare -A CFG=([A]=configs/A_no_itv.yaml [B]=configs/B_rule.yaml [C]=configs/C_uncert.yaml
                [R]=configs/R_random.yaml [D]=configs/D_hgdagger.yaml)
C_JOB=""
for arm in "$@"; do
  dep=()
  if [[ "$arm" == "R" ]]; then
    [[ -n "$C_JOB" ]] || { echo "R needs C submitted in the same call (R copies C's schedule)"; exit 1; }
    dep=(--dependency="aftercorr:${C_JOB}")
  fi
  jid=$(sbatch --parsable --array=0-4 -J "hilserl_${arm}" "${dep[@]}" scripts/slurm_array.sbatch "${CFG[$arm]}")
  echo "arm ${arm}: job ${jid}"
  [[ "$arm" == "C" ]] && C_JOB="$jid"
done
