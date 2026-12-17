# Handoff for the next Claude Code session (written 16 Dec 2026, updated about 20:15)

## Where things stand
1. **The drive copy is still running, from a Terminal window the user opened.** No Claude Code session owns it. Let it finish (see "Drive copy" below).
2. **The shortened captions pass:** 93.1 % good on the user's labels, against the proposed bar of 85 % (see "Captions" below).
3. **Next:** choose where to recaption all 11.3 M masks, and batch the two caption steps before doing it.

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
- DAM writes long sentences, so `data/shorten_captions.py` (Qwen2.5-7B, text only) shortens them. Run on the 300 (job 4976832): self-check 5/5, 16 answers refused and replaced. That run predates the "the" and kept-detail changes below.
- **The user's labels on the shortened captions** (`review_dam_short/review_dam_short_labels.jsonl`, 16 Dec): 281 good, 19 bad; **93.1 % good** weighted over all masks, against about 49 % for the old captions on the same 300 masks (167 went bad to good, 12 good to bad). By group, good out of 100: kept 93, judge-rejected 95, rule-rejected 93. Score again with `python3 data/judge_review.py score --labels review_dam_short/review_dam_short_labels.jsonl` (ignore its judge-threshold lines).
- **The user edited all 300 captions**, mostly by putting "the" in front. Weighted: 81.5 % needed nothing but the article; counting as bad every "good" row whose words the user replaced gives 90.3 %. Pass under the 85 % bar except on the strictest reading, which also counts added detail as failure. The bar was proposed before the score was known; the user has not explicitly fixed one.
- **The 19 bad ones:** about 11 name the wrong thing, often a neighbour of a background mask (sky called "modern building"); the rest name clothing or a held item instead of the person, or miss or get wrong a detail ("car door" shortened to "door").
- **Captions start with "the"** (user's decision, so that a request names one particular thing): `with_the` in `data/shorten_captions.py`; the rules (version 3) look past the article. Validation captions and typed prompts should be written the same way. Existing data keeps its old captions until recaptioned; the full recaption run does not exist yet and must go through `finish`.
- **A label that only dropped its subject keeps the detail** (`keep_detail`, CHANGES.md 7zzzs): "boy in a blue jacket" instead of "boy". Written around the 16 fallbacks of the 300, so on the first real run check a sample of the rows with `short_problem` = `lost_subject`. 26 of the 300 are still one word after "the", nearly all the model's own choice.
- Label files are excluded from git (`review*/`). The drive holds the only reliable copy.
- Next: recaption all 11,255,988 masks (needs batching first: unbatched, DAM is about 2,405 V100-hours and shortening about 1,660), rebuild the pack, have the user correct the 1,200 validation captions, retrain the teacher and check it uses the text, relabel with SAM 3, train the students.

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

## Drive copy
- `bash img/tools/copy_the_rest.sh` is running in the user's Terminal window (it took over at 20:04 on 16 Dec; the copy started by a Claude Code session is stopped). Keep that window open. Progress: `img/catalog/transfer.log` (`run_rest.out` belongs to the stopped run). The average MB/s it prints is far too low because it counts the 2.5 hours spent waiting; take the difference between two lines.
- Order: judged records (642 GB), SA-V zip (162 GB), SAM 3 labels and test checkpoints (17 GB), training packs (589 GB), public models (55 GB). The SAM 3 model and the validation pack are already done.
- At 20:08 on 16 Dec: 45 GB of the judged records, about 4.5 MB/s, a random sample of the four large part files had no empty pages, nothing on the drive's copy log had failed. At that speed: judged records about 18 Dec 09:30, everything about midday 20 Dec.
- It needs the Mac awake and plugged in, the drive connected and the cluster mount up. Running it again after an interruption resumes.
- **When it has finished:** `python3 img/tools/offload.py --verify`, then `python3 img/tools/catalog.py`, and check the manifest for `BLANK` or emptied files among the new ones (142 files were already blank at the source before this run).

## Open items
1. The drive copy, then its checks (above).
2. Choose new compute and port the job scripts. Nothing can be recaptioned or trained until this is settled.
3. Rotate the Hugging Face and W&B keys: they sit unencrypted on the drive (`img/secrets/`), also inside old file versions kept for recovery.
4. Ask the cluster's support whether `barn` can be restored and how long `scratch` will be kept.
