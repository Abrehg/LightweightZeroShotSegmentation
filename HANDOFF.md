# Handoff for the next Claude Code session (written 16 Dec 2026)

## Read this first
- **The cluster (IBM POWER9 + V100, Slurm) is being wound down and was losing data.** Between 13 and 16 Dec, files in the project area (`barn/`) turned into zero bytes while keeping their size, some of them while being copied. `scratch/` sampled intact on 16 Dec. Do not trust anything read from the cluster without checking it.
- **The working copy is on the external drive `ML_Files`, folder `img/`.** Its layout mirrors the cluster home (`img/barn/img_research`, `img/scratch/...`), so `CLUSTER_HOME=<path to img>` gives the scripts their usual paths. `img/README.md` catalogs the drive.
- **Never re-run tier 1 of `img/tools/offload.py` into this repo.** It is pointed at `img/recovery/cluster_as_found` on purpose.
- The job scripts assume Slurm, ppc64le conda environments and an HTTP proxy. A new machine needs new environments (versions in `img/env/`) and new job scripts.

## The project
Text-prompted segmentation: CLIP text encoder -> Prior -> SAM-style teacher decoder -> lightweight students. The paper compares, on identical data: a distilled student (teacher mask/logit term + Prior readout), a no-teacher ablation, a SAM3-distilled student, and the fine-tuned teacher, all trained in one job. `CHANGES.md` is the full history; `README.md` and `docs/REPO_MAP.md` describe the code.

## How the user has asked to work
- Log every change in `CHANGES.md` (append only; back a file up before editing it).
- The user submits cluster jobs and does the commits and pushes. Give commands; do not commit unless asked.
- Never read out or print secret values (lengths or presence only). Never commit credentials.
- Do not delete or rename the user's data files. Test locally. Present options and let the user decide.
- Order of work they set: fix captions, then check data works for teacher and students, then labelling and training, paper data last.

## Results so far
- Student run 1 (job 4938173; weights in `scratch/weights_seg_v2`; 1,200 validation frames): ranked IoU teacher 0.556, distilled 0.498, ablation 0.468; distilled - ablation +0.031 [0.022, 0.040]. It could not separate the teacher term, the Prior readout and 4.13 M extra entries.
- Student run 2 (all models on identical data, with the SAM 3 student) never ran: it failed at start-up (fixed since), then was put on hold for the captions. `weights_seg_v3` is therefore empty. Only smoke tests of it exist.
- The SAM 3 student learns from **both** the dataset mask and SAM 3's mask (user's decision), using every SAM 3 mask (`STUDENT_SAM3_MIN_SCORE=0`), right or wrong.

## Captions (the current task)
- The captions in the training data are about 49 % good by the user's 300 hand labels (67 % of those kept by the filters).
- DAM-3B (`data/dam_captioner.py`; non-commercial licence) is given the image and the mask. On a blind rating by the assistant of 72 masks it named the right thing for 91 % against 44 % for the old captions. **This has not been confirmed by the user's labels.**
- DAM writes long sentences, so `data/shorten_captions.py` (Qwen2.5-7B, text only) shortens them. Run on the 300 (job 4976832): self-check 5/5, 16 answers refused and replaced. Its "keep the subject" guard may be too strict (e.g. "the person is wearing a blue t-shirt" falls back to "person").
- **Waiting on the user:** label `review_dam_short/index.html` (self-contained, opens in any browser) and put the downloaded `review_dam_short_labels.jsonl` in `review_dam_short/`. Proposed bar: 85 % good over all masks (the user has not fixed one). Then `python data/judge_review.py score ...` or weight by group: kept 62.9 %, judge-rejected 7.1 %, rule-rejected 30 %.
- If it passes: recaption all 11,255,988 masks (needs batching first: unbatched, DAM is about 2,405 V100-hours and shortening about 1,660), rebuild the pack, have the user correct the 1,200 validation captions, retrain the teacher and check it uses the text, relabel with SAM 3, train the students.

## What was lost and recovered
| Item | State |
|---|---|
| Code, `README.md`, `CHANGES.md`, `train.py` | all recovered to the exact original size (git history, Claude Code file history, session backups plus recorded edits) |
| Hand labels `review/review_labels.jsonl`, `review_v3` labels | intact |
| 44 review pictures | rebuilt from the labelling pages (re-encoded) |
| Teacher, decoder and students (`weights_seg_v2`) | intact (zip CRC) |
| Prior | **recovered exactly**: merged from its two damaged saves, all 226 records pass CRC |
| CLIP text encoder | **approximate**: 143 of 232 records exact, the rest filled from the other save (0.04 % mean weight difference); 1 MiB still empty: 84 of 768 output rows of `transformer.layers.9.linear2.weight`. **Checked:** with it and the recovered Prior, `data/student_eval.py` on all 1,200 validation frames reproduces run 1 (teacher 0.556, distilled 0.498, ablation 0.467 against 0.468; paired difference +0.031) |
| CLIP image encoder | approximate, 7.3 MB still empty. Needed only to retrain the Prior |
| CLIP and Prior optimizer states | copied, probably damaged; only needed to resume those trainings |
| Some logs, `diagnostics/` results, older pilot outputs | lost (listed in `img/catalog/recovery.json`); the main numbers are in `CHANGES.md` |
| git: `main`, `Supercomputer_version` | on GitHub |
| git: the stash | saved as `img/catalog/localonly_stash.bundle` |
| git: GitHub Desktop stash of 30 Nov | lost (corrupt objects) |

The rebuilt checkpoints are **already in `weights/`** under the names the code loads (`weights/RECOVERED.txt` says which are approximate). The damaged originals are in `img/recovery/cluster_weights/`.

## Data
- `scratch/segmentation/verified`: the judged records (images, masks, every caption with its audit): the master; packs can be rebuilt from it (`data/segmentation_pack.py`, `data/merge_packs.py`).
- `scratch/segmentation/pack` (7,081,185 kept entries + 2,000 validation) and `rejected_parts` (4,129,737).
- `scratch/SAV_transfer.zip`: the processed SA-V video data. It has never been captioned or trained on.
- SAM 3 labels were made from the old captions and must be redone after recaptioning.
- Check the copy's state before relying on it: `img/catalog/transfer.log`, `python img/tools/offload.py --verify`.

## Open items
1. Finish the drive transfer (`bash img/tools/copy_the_rest.sh`), then verify.
2. The user's labels on the shortened captions.
3. Choose new compute and port the job scripts.
4. Rotate the Hugging Face and W&B keys: they sit unencrypted on the drive (`img/secrets/`), also inside old file versions kept for recovery.
