# Lightweight Zero-Shot Segmentation

Text-prompted segmentation with a small student network. Given an image and a short caption ("a brown dog lying on the grass"), the model predicts the mask of the thing the caption describes, without
having seen that category's masks at test time. A compact **student** (10.7 M parameters) is distilled from a larger **teacher pipeline** (CLIP text encoder → Prior → mask decoder), and, as a second teacher,
from the masks of **SAM 3** prompted with the same image and caption. The research question is where, and how much, each kind of distillation helps a student that sees *identical* training data.

```
caption ─► CLIP text encoder ─► Prior ─► 14×14×768 "image-feature grid" ─┐
                                                                         ├─► mask decoder (teacher) ─► mask
image ─────────────────────────────────────────────────────────────────┘
                 │
                 ├─► student (text transformer + vision encoder + cross-attention decoder, 10.7 M)   ◄── distillation targets:
                 │        trained on: truth masks │ + teacher logits & Prior grid │ + SAM 3 masks (frozen, prompt-only)
                 └─► SAM 3 (image + caption only, never the mask) ─► mask, computed once and stored
```

## Current research progress (13 December 2026)

| Stage | State | Key numbers |
|---|---|---|
| CLIP (text + image encoders) | done | 10 epochs on 39.6 M LAION pairs, 30 GPUs; contrastive validation loss 0.4814 |
| Prior (text embedding → CLIP image-feature grid) | done | 5 epochs, 30 GPUs; validation loss (1 − cosine to the image grid) 0.4437, in-batch retrieval@1 0.80 |
| Segmentation data (SA-1B) | done | 11,255,988 masks captioned (InstructBLIP flan-T5-XL) and judged (rules + Qwen2.5-7B-Instruct): 7,081,185 training pairs and 1,200 validation pairs pass the quality gates; a further 4,129,737 pairs failed the caption-quality gates (mostly wording such as "a silhouette of …" or a mention of the background, some judged incoherent) and are currently used as ordinary training pairs. **The captions are not reliable:** in a hand check of 300, 67 % of the kept, 46 % of the judge-rejected and 13 % of the rule-rejected captions were good (about 49 % of all). Fixing them comes before further labelling and training |
| Teacher decoder (`SAM_VARIANT=grid28`, AdamW, 30 V100 GPUs, one epoch, 8.3 h) | done | **ranked IoU 0.512** on 1,200 validation frames (position prior alone 0.119; wrong caption 0.144; no caption 0.140; wrong image 0.109, so it uses both inputs) |
| Student phase, run 1 (teacher fine-tune + distilled student + no-teacher ablation, 11.2 M entries) | done, **protocol superseded** | validation loss (truth-only, lower is better): teacher 0.710, distilled student 0.759, ablation 0.795. In this run the distilled student also trained on 4.1 M entries the ablation never learned from, so the gap is not a pure teacher effect |
| Student evaluation of run 1 (`data/student_eval.py`, 1,200 validation frames, best checkpoints) | done | **ranked IoU: teacher 0.556, distilled student 0.498, ablation 0.468**; paired distilled − ablation +0.031 (95% CI 0.022 to 0.040). The distilled student follows the teacher more closely than the ablation does, including the teacher's *mistakes*: correlation of residuals (prediction − truth) with the teacher's 0.72 vs 0.67 (+0.057, CI 0.049 to 0.065), logit correlation 0.88 vs 0.83. It also depends more on the caption (drop with a wrong caption 0.35 vs 0.33), and its Prior readout predicts the teacher's grid for the right caption far better (1 − cosine 0.057) than for a wrong caption (0.570) or a text-blind average (0.356) |
| SAM 3 as a frozen, prompt-only teacher | **labelling done**: all 11,210,922 training entries, no errors, about 24 h on 30 V100 (fp16) | a mask with score ≥ 0.5 for 41 % of main-pack captions, of which 65 % overlap the dataset mask (IoU ≥ 0.5); for 13 % of the rejected-caption entries (52 % of those overlap). Over all entries the SAM 3 student gets a SAM 3 term for about 31 %. SAM 3 often returns a different instance than the one the caption describes. **46.9 % of entries got no mask at all** (nothing above the 0.05 confidence floor); a fill step that keeps SAM 3's top candidate for those passed its 2,000-entry trial, but those masks overlap the dataset mask (IoU ≥ 0.5) for only 27 % (main) and 22 % (rejected); not run in full: these labels will be redone once the captions are fixed. The SAM 3 student is to use SAM 3's masks as they are, right or wrong |
| Caption fix | DAM-3B tested; shortening step ready to run | DAM-3B (NVIDIA; given the image and the mask) names the masked thing far more often than the first captioner (the assistant's blind rating of 72 masks: 91 % against 44 %; not yet hand-labelled) but writes long sentences. A second, text-only step shortens them: `./submit.sh data/shorten_pilot.sh`, then label `review_dam_short/index.html` |
| Student phase, run 2 (all models on identical data, SAM 3 student included) | on hold until the captions are fixed | the first full submission stopped at start-up (the label reader exhausted the open-file limit; fixed). Every model trains on every entry with its truth mask and differs only in its loss (`STUDENT_REJECTED_AS=shared`, `STUDENT_ARMS=teacher,student,ablation,sam3`), all in one process so time, GPUs and data are identical |
| Student study measurements (`student_telemetry.py`, `data/study_report.py`) | two 2-GPU smoke tests passed on the cluster | loss curves (truth, teacher / SAM 3 and Prior-readout terms apart), validation after every save, GPU time and attributed GPU energy per model, parameters, forward FLOPs; its own W&B run. A model's measured time depends on its place in the step (backward 29 ms first, 63 ms second or third), so the students run in every order in turn; with that their times per step are within 3 % of each other |

What the evidence says so far, and what it does not:

* The Prior readout (the student's text features also predict the teacher's Prior grid) was the part of the distillation that helped in short probes; the teacher's mask term as an L1 loss did nothing, a soft-label
  cross-entropy at temperature 2 carries a real gradient. One seed per configuration, at probe scale.
* The evaluation supports a real teacher influence: the gain over the ablation is outside its bootstrap interval, and the distilled student reproduces the teacher's errors more than the ablation does, which labels alone cannot explain. Caveats: one seed per arm, and run 1 also gave the distilled student 4.1 M entries the ablation never learned from, so the size of the gap is not a pure teacher effect. Run 2 removes that confound.
* Not yet measured: the effect of each distillation component alone (teacher mask term vs. Prior readout), the SAM 3 student, seed-to-seed variation at full scale.
* The full history, with every job, number and mistake, is in [`CHANGES.md`](CHANGES.md).

Metric used throughout: **ranked IoU**, a threshold-free IoU. Keep the *k* highest-scoring pixels, *k* = the true mask size, and take the IoU with the true mask (1.0 = the score ranks every mask pixel above every other pixel).

## Repository layout

```
train.py              trainer for all phases (CLIP, Prior, SAM decoder, student phase); TRAIN_STAGES picks the phases
train_seg.sh          sbatch launcher for the decoder and student phases (5 nodes × 6 V100)
train.sh              launcher that trained CLIP and the Prior
tune.py, tune.sh      Optuna sweeps (the decoder and student sweeps are the ones still used)
wandb_safe.py         wandb.init that survives a server schema problem
models/               clip_model.py, prior_model.py, SAM_model.py (teacher decoder), distill_model.py (student + losses)
data/                 the segmentation data pipeline, the probes and evaluations, the SAM 3 tools (see docs/REPO_MAP.md)
assets/clip_tokenizer local CLIP tokenizer files
docs/REPO_MAP.md      what every script in data/ is for, in pipeline order
CHANGES.md            dated log of every change and finding
```

Ignored by git (large or private to the cluster account): `weights/` (trained CLIP and Prior, ≈5 GB), `logs/`, `wandb/`, `diagnostics/`, `review*/` (caption review pages), `archive/` (retired code and
old notes, kept locally), local copies of fetched models.

## Environment

* **Cluster (training, data pipeline).** RPI AiMOS: IBM POWER (ppc64le), 6 × V100 32 GB per node, driver 460 (CUDA 11.x runtimes only), SLURM. Environments in `miniconda3/envs`: `segEnv` / `visEnv` (Python 3.9,
  rocketce PyTorch 2.0.1, CUDA 11.8) for everything except SAM 3; `sam3Env` (Python 3.11, rocketce PyTorch 2.1.2) for SAM 3. Do not `pip install` a newer torch into these.
* **Laptop** (tests on CPU, fixtures from `data/make_tiny_fixture.py`): any Python 3.9+ with `requirements.txt`.
* **SAM 3** needs PyTorch ≥ 2.7 officially. `data/sam3_compat.py` supplies the few names it imports that torch 2.1.2 lacks (`torch.nn.attention`, `torch.compiler.is_dynamo_compiling`, a `triton` stub, an
  fp32-safe replacement of its bf16 MLP op); `data/sam3_env.sh` builds `sam3Env` and checks every stage. The checkpoints are gated on Hugging Face: request access to `facebook/sam3` first.
* Cluster paths are derived from `CLUSTER_HOME` (your account's home folder on the cluster, set in `.secrets.env`; `SCRATCH`, `PROJECT_DIR` and `CONDA_ROOT` default to `$CLUSTER_HOME/scratch`,
  `$CLUSTER_HOME/barn/img_research` and `$CLUSTER_HOME/barn/miniconda3`); every one can be overridden with an environment variable (`SEG_DIR`, `CHECKPOINT_DIR`, ...). Submit from the project folder, or with `./submit.sh`.
  To use the paths in your own shell: `. ./load_secrets.sh && load_secrets`. The
  QOS names (`#SBATCH --qos=dcs-48hr`) must be changed for another account. Job-end e-mails go to `NOTIFY_EMAIL` in `.secrets.env`: submit with `./submit.sh` (same arguments as `sbatch`) to use it;
  plain `sbatch` works too, and SLURM then mails the cluster account.
* **Credentials** are never committed: create a git-ignored `.secrets.env` in the project folder (`chmod 600`) with the lines `HF_TOKEN="..."` (Hugging Face, read access; the SAM 3 weights need an account approved for `facebook/sam3`),
  `WANDB_API_KEY="..."` (exactly 40 characters) and `NOTIFY_EMAIL="..."` (where SLURM mails job end or failure). `train.sh`, `train_seg.sh`, `tune.sh` and
  `data/sam3_env.sh` read it through `load_secrets.sh`; an empty value is ignored. `train.py` also falls back to the `HF_TOKEN` / `WANDB_API_KEY` environment variables.

## Running it

**Data pipeline** (on the cluster; details and the order in `docs/REPO_MAP.md`): unpack and check the SA-1B delivery (`prep_segmentation.sh`, `check_raw_segmentation.sh`) → fetch the captioner and the judge
(`fetch_blip.sh`, `fetch_judge.sh`) → caption (`caption_segmentation.sh`) → judge (`judge_captions.sh`) → build the packed dataset (`finalize_parallel.sh`, `verify_pack.sh`) and the pack of the
caption-wording-rejected entries (`rejected_pack.sh`). `submit_segmentation_pipeline.sh` chains these as packed jobs.

**Decoder and student phases**

```bash
sbatch --export=ALL,SMOKE=1,STAGES=decoder train_seg.sh                      # 40-step smoke test on the real pack
sbatch --export=ALL,STAGES=decoder,SAM_VARIANT=grid28 train_seg.sh           # the teacher decoder (one epoch, 30 GPUs, about 8 h)

# the student phase, every model on every entry (about 33 h for three models; use a NEW checkpoint folder)
sbatch --export=ALL,STAGES=student,CHECKPOINT_DIR=$SCRATCH/weights_seg_v3,DECODER_DIR=$SCRATCH/weights_seg_v2,SAM_VARIANT=grid28,\
STUDENT_REJECTED_DIR=$SCRATCH/segmentation/rejected_parts train_seg.sh
```

Settings that decide what is compared (all documented in the header of `train_seg.sh`):

| Variable | Meaning |
|---|---|
| `STUDENT_ARMS` | `teacher,student,ablation` (default), `all` (the same plus the SAM 3 student; `+` also separates names, because `sbatch --export` cannot carry commas in a value), or `sam3` alone (no teacher forward pass; same data and order as the joint job when run on the same number of GPUs) |
| `STUDENT_REJECTED_AS` | `shared` (default): all entries are ordinary training entries for every model. `distill_only`: the first protocol (only the distilled student learns from the rejected-caption entries) |
| `STUDENT_KD`, `STUDENT_KD_TEMP`, `STUDENT_PRIOR_WEIGHT` | how the teacher's mask and the Prior grid enter the distilled student's loss (soft-label cross-entropy at T = 2 and readout weight 1 by default) |
| `STUDENT_SAM3_LABELS`, `STUDENT_SAM3_MIN_SCORE`, `STUDENT_SAM3_KD_WEIGHT` | SAM 3's masks (output of `data/sam3_label.sh`), the confidence below which they are ignored (default 0: every mask is used), and the weight of the binary cross-entropy to them |
| `DECODER_DIR` | where the finished decoder is read from, so a new student run can use a fresh `CHECKPOINT_DIR` |
| `STUDY_METRICS`, `STUDY_NAME`, `STUDY_LOG_EVERY`, `STUDY_PROFILE_EVERY` | the student study's measurements (on by default for a student-only job); the name of its W&B run (default `student-study-<jobid>`; the same name in a continuation job resumes that run, a new trial needs a new name); steps per logged interval (100); every n-th step is timed with CUDA events (25) |

**Student study** (what the paper's tables and curves come from). A job whose only stage is `student` trains every model in one process on the same batches and records, to its own W&B run (group `student-study`) and to `<CHECKPOINT_DIR>/study/metrics_job<jobid>.jsonl` (which survives a failed upload): per-model training loss with the truth term and the teacher / SAM 3 term apart, the Prior-readout loss, gradient norms and learning rates; validation after every save (loss, ranked IoU, IoU at logit 0, and for each student how closely it follows the teacher: correlation of logits and of residuals, mean absolute probability difference); GPU time per model and step; GPU energy and power; parameters and forward FLOPs; throughput, GPU memory, utilisation, temperature. `python data/study_report.py --dir <CHECKPOINT_DIR>/study` turns the files into `summary.md`, CSVs and figures.

Read the energy figures with their limits in mind: they are the GPU boards' own energy counter summed over all GPUs (not CPUs, memory, network or cooling), and the split per model is an **attribution**, because the models share the GPUs and NVML cannot say which model drew which watt. Each interval's energy is divided in proportion to the share of wall-clock time each model's measured time occupies (the elapsed time on the GPU stream, including gaps in which the GPU waits for the CPU), which assumes similar power whichever model runs. The students run in every order in turn, so no model benefits from its place in the sequence. The teacher's forward pass is its own line (it serves the teacher's training and the distilled student's signal), and SAM 3's own cost is not included: its masks come from a separate labelling job.

**SAM 3 masks** (prompt-only: image and caption, never the dataset's mask):

```bash
sbatch data/sam3_env.sh                                  # builds sam3Env and runs every check, including a 600-entry pilot
sbatch --nodes=5 --time=48:00:00 --export=ALL,SEG_DIR=$SCRATCH/segmentation,OUT=$SCRATCH/sam3_labels,DTYPE=fp16 data/sam3_label.sh
# a mask for EVERY entry: copy those, and keep SAM 3's top candidate (whatever its score) where there was none -> $SCRATCH/sam3_labels_full;
# train with STUDENT_SAM3_LABELS=$SCRATCH/sam3_labels_full STUDENT_SAM3_MIN_SCORE=0
sbatch --nodes=5 --time=48:00:00 --export=ALL,SEG_DIR=$SCRATCH/segmentation,FILL_FROM=$SCRATCH/sam3_labels,DTYPE=fp16 data/sam3_label.sh
```

**Evaluation**

```bash
sbatch data/student_eval.sh                              # quality, following the teacher, use of the text, Prior readout (1 GPU, ~10 min)
sbatch data/diagnose_decoder.sh                          # the decoder against trivial baselines, wrong text, wrong image
python data/study_report.py --dir $SCRATCH/weights_seg_v3/study   # tables, CSVs and figures from a student run's measurements (CPU, seconds)
```

## License

MIT, see [`LICENSE`](LICENSE).
