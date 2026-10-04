#!/bin/bash
#SBATCH --job-name=laion-unzip
#SBATCH --qos=dcs-48hr
#SBATCH --nodes=1
#SBATCH --time=48:00:00
#SBATCH --output=laion-unzip-slurm-%j.out
#SBATCH --error=laion-unzip-slurm-%j.err
#SBATCH --mail-user=surata@rpi.edu
#SBATCH --mail-type=end,fail

ZIP="$HOME/scratch/laion_blob.zip"
DEST=/gpfs/u/scratch/ZSIS/ZSISsrtk/laion       # <-- your space with ~550 GiB free
mkdir -p "$DEST" && cd "$DEST"

echo "=== unzip start $(date) ==="
time unzip -q "$ZIP"                             # store method, so this is I/O-bound
echo "=== unzip done $(date) ==="

echo "=== gzip integrity (grep the log for CORRUPT) ==="
find laion_data_shard* -name '*.jsonl.gz' | sort | while read -r f; do
  gzip -t "$f" 2>/dev/null || echo "CORRUPT: $f"
done
echo "(integrity scan complete)"

echo "=== per-shard record counts ==="
total=0
for d in laion_data_shard*/; do
  n=$(gzip -dc "${d}"train*.jsonl.gz 2>/dev/null | wc -l || true)
  printf '%s  %s\n' "$d" "$n"; total=$((total + n))
done
echo "TOTAL records: $total"

echo "=== schema sample (shard00) ==="
gzip -dc laion_data_shard00/train.jsonl.gz | head -1 \
  | python3 -c 'import json,sys; print(sorted(json.loads(sys.stdin.readline()).keys()))'

# schema: keys and token length on a real record
gzip -dc laion_data_shard00/train.jsonl.gz | head -1 | python3 -c '
import json,sys,base64,io
r=json.loads(sys.stdin.readline())
print("keys:", sorted(r)); print("n_tokens:", len(r["tokens"]))
from PIL import Image; im=Image.open(io.BytesIO(base64.b64decode(r["image"])))
print("image:", im.size, im.mode)'          # expect keys ['image','tokens'], 77, (256,256) RGB

# total kept vs 40M
echo "expected ~40000000"                    # compare to TOTAL from the loop