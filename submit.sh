#!/bin/bash
# sbatch that mails the address in .secrets.env (NOTIFY_EMAIL) when a job ends or fails. Same arguments as sbatch:
#   ./submit.sh data/sam3_label.sh
#   ./submit.sh --parsable --nodes=5 --export=ALL,SEG_DIR=... data/sam3_label.sh
# The scripts themselves carry no address (a "#SBATCH --mail-user" line cannot read a variable). Plain `sbatch` still works; SLURM then mails the cluster account.
export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"      # the jobs find .secrets.env from here
. "$PROJECT_DIR/load_secrets.sh"
sbatch_mail "$@"
