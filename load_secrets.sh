#!/bin/bash
# Reads credentials from a git-ignored file and exports them, so no launcher has to contain a key.
#
# In a launcher, after PROJECT_DIR is set:
#     [ -f "$PROJECT_DIR/load_secrets.sh" ] && . "$PROJECT_DIR/load_secrets.sh" && load_secrets
#
# The file is $SECRETS_FILE, else .secrets.env in the first of $PROJECT_DIR, $SLURM_SUBMIT_DIR (where the job was submitted), the current folder, or next to this script (create it: see the README).
# It is plain shell: KEY="value" lines.
# Variables read: HF_TOKEN, WANDB_API_KEY, NOTIFY_EMAIL (where SLURM mails job end / failure; see sbatch_mail below), CLUSTER_HOME (this account's home folder on the cluster: the launchers derive
# SCRATCH, PROJECT_DIR and CONDA_ROOT from it, so no path of the account is written into a committed script). Only NON-EMPTY values are used: an empty or missing entry leaves what the launcher already has (an exported variable, an old value in the
# script) untouched, so filling in the file is what switches a launcher over, and an empty file breaks nothing.
load_secrets() {
    local file="" name value perm cand
    if [ -n "${SECRETS_FILE:-}" ]; then file=$SECRETS_FILE
    else
        for cand in "${PROJECT_DIR:-}" "${SLURM_SUBMIT_DIR:-}" "$PWD" "$(dirname "${BASH_SOURCE[0]}")"; do
            if [ -n "$cand" ] && [ -f "$cand/.secrets.env" ]; then file=$cand/.secrets.env; break; fi
        done
    fi
    [ -n "$file" ] && [ -f "$file" ] || return 0
    perm=$(stat -c %a "$file" 2>/dev/null || stat -f %Lp "$file" 2>/dev/null || true)
    case "$perm" in ""|600|400) ;; *) echo "Warning: $file is readable by other users (mode $perm); run: chmod 600 $file" >&2 ;; esac
    for name in HF_TOKEN WANDB_API_KEY NOTIFY_EMAIL CLUSTER_HOME; do
        # the file is read in a subshell, so nothing else it contains leaks into the launcher
        value=$( set +u; . "$file" >/dev/null 2>&1; eval "printf %s \"\${$name:-}\"" ) || true
        value=${value%$'\r'}
        value=${value//[[:space:]]/}
        if [ -n "$value" ]; then export "$name=$value"; fi
    done
    return 0
}

# sbatch with --mail-user taken from NOTIFY_EMAIL. An "#SBATCH --mail-user=..." line in a script cannot read a variable (sbatch parses it before the script runs), so the scripts carry
# only --mail-type and the address is added here, on the command line, which overrides the script. With NOTIFY_EMAIL empty this is plain sbatch (SLURM then mails the submitting user's
# local account on the cluster).   ./submit.sh [sbatch options] script [args]
sbatch_mail() {
    load_secrets
    if [ -n "${NOTIFY_EMAIL:-}" ]; then sbatch --mail-user="$NOTIFY_EMAIL" "$@"; else sbatch "$@"; fi
}
