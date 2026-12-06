#!/usr/bin/env bash
# Per arm: which seeds are done (final.json exists), which are queued/running in slurm, which are
# missing (never submitted, refused by the submit limit, or crashed). Prints the command to submit the missing ones.
#   bash scripts/status.sh            # all arms, seeds 0-9
#   bash scripts/status.sh B C        # only these arms
set -uo pipefail
cd "$(dirname "$0")/.."
ARMS=("$@"); [[ ${#ARMS[@]} -gt 0 ]] || ARMS=(A B C R C_p70 C_p97 D A_demos R_uniform)
SEEDS=$(seq 0 9)
SUBMIT=()

# job name + array task id of everything this user has in slurm (-r: one line per array task)
Q=$(squeue -u "$USER" -r -h -o "%j %K %T" 2>/dev/null || true)

printf "%-7s %-22s %-22s %-22s\n" arm done queued/running missing
for arm in "${ARMS[@]}"; do
  done_l=(); q_l=(); miss_l=()
  for s in $SEEDS; do
    if [[ -f "results/${arm}/seed${s}/final.json" ]]; then done_l+=("$s")
    elif grep -qE "^hilserl_${arm} ${s} " <<<"$Q"; then
      st=$(grep -E "^hilserl_${arm} ${s} " <<<"$Q" | head -1 | awk '{print $3}')
      q_l+=("${s}$([[ $st == RUNNING ]] && echo '*')")
    else miss_l+=("$s"); fi
  done
  join() { local IFS=,; echo "${*:-—}"; }
  printf "%-7s %-22s %-22s %-22s\n" "$arm" "$(join ${done_l[@]+"${done_l[@]}"})" "$(join ${q_l[@]+"${q_l[@]}"})" "$(join ${miss_l[@]+"${miss_l[@]}"})"
  if [[ ${#miss_l[@]} -gt 0 ]]; then
    pre=""; [[ $arm == R || $arm == R_uniform ]] && pre="C_JOB=done "
    SUBMIT+=("  ${pre}SEEDS=$(join "${miss_l[@]}") bash scripts/run_all.sh ${arm}")
  fi
done
echo "(* = running)"
if [[ ${#SUBMIT[@]} -gt 0 ]]; then
  echo; echo "to submit the missing seeds (R: only once C's matching seeds are done):"
  printf "%s\n" "${SUBMIT[@]}"
fi
echo; echo "failed/cancelled jobs since yesterday (if any):"
sacct -u "$USER" -S "$(date -d yesterday +%F 2>/dev/null || date -v-1d +%F)" -X -n \
  -o JobID%22,JobName%16,State%12,ExitCode 2>/dev/null | grep hilserl | grep -vE "COMPLETED|PENDING|RUNNING" || echo "  none"
