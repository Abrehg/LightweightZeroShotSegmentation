# File guide

What every script is for, in pipeline order. The reasons behind each design choice, and every job and number, are in [`../CHANGES.md`](../CHANGES.md). Large data lives on the cluster's scratch area,
not in this repository. Most `.sh` files are sbatch launchers whose header explains their options.

## Top level

| Path | Purpose |
|---|---|
| `train.py` | The trainer for all phases (CLIP, Prior, SAM decoder, student phase). `TRAIN_STAGES` selects the phases; every setting is an environment variable read into `HYPERPARAMS` (documented next to each entry). |
| `train_seg.sh` | sbatch launcher for the decoder and student phases (5 nodes × 6 V100, `segEnv`). `SMOKE=1` = a 40-step test. The header documents `STUDENT_ARMS`, `STUDENT_REJECTED_AS`, the SAM 3 settings, `DECODER_DIR`. |
| `train.sh` | The launcher that trained CLIP and the Prior (`visEnv`). Credentials come from `.secrets.env`. |
| `tune.py`, `tune.sh` | Optuna sweeps; only the `decoder` and `student` phases are still of use. |
| `student_telemetry.py` | The student study's measurements (CHANGES.md 7zzzf): NVML energy and power through ctypes, CUDA-event timing per model and step, the attribution of energy to models, loss and validation records to W&B and `<CHECKPOINT_DIR>/study/metrics_job<id>.jsonl`. `train.py`'s student loop calls it; `STUDY_METRICS=0` makes every call a no-op. |
| `wandb_safe.py` | `wandb.init` that survives the server answering a schema probe with null (falls back to offline, then disabled). |
| `models/` | `clip_model.py`, `prior_model.py` (finished stages), `SAM_model.py` (the teacher decoder; `SAM_VARIANT` = `legacy` / `grid` / `grid28`; `make_optimizer`), `distill_model.py` (the student, its padding mask, the Prior readout head and the losses). |
| `assets/clip_tokenizer/` | Local copy of the CLIP tokenizer. |
| `CHANGES.md` | Dated log of every change and finding. |
| `load_secrets.sh`, `submit.sh` | The helper the launchers source to read it (only non-empty values are used), and `submit.sh` = `sbatch` that adds `--mail-user` from it. |
| Ignored by git | `weights/` (final CLIP and Prior, ≈5 GB), `logs/`, `wandb/`, `diagnostics/` (probe and evaluation results), `benchmarks/`, `review*/` (caption review pages and labels). |

## `data/`, in order

| Step | Files |
|---|---|
| 1 Unpack and check the delivery | `prep_segmentation.py/.sh` (extract the zips, CRC, manifest, lock), `check_raw_segmentation.py/.sh` (read every file, count the records) |
| 2 Fetch the models | `fetch_blip.py/.sh` (captioner: InstructBLIP flan-T5-XL), `fetch_judge.py/.sh` (judge: Qwen2.5-7B-Instruct), `blip_local.py` (where the model folders are), `check_env.py` (is an environment able to run them) |
| 3 Caption | `caption_segmentation.py/.sh` (also the shared streaming code and the per-shard lock), `restyle_captions.py/.sh`, `bench_captioner.py/.sh` |
| 4 Judge | `caption_rules.py` (wording and coherence rules), `caption_judge.py` (the LLM judge), `judge_captions.py/.sh` (one shard per run) |
| 4b Recaption (evaluated, not used for the final dataset) | `context_captioner.py` (Qwen2-VL: caption a region alone or with context, check a caption against a region), `fetch_vlm.py/.sh`, `recaption_rejected.py/.sh`, `recaption_pilot.sh` |
| 4c Caption fix (in progress) | `dam_captioner.py` (DAM-3B: a region captioner given the image and the mask), `fetch_dam.py`, `dam_pilot.sh` (fetch, self-test and caption the 300 reviewed masks: `recaption_rejected.py pilot --backend dam`), `shorten_captions.py` + `shorten_pilot.sh` (a text-only model turns DAM's sentences into short labels and writes the page to label them) |
| 5 Human labels | `judge_review.py` (sample, a labeling page with caption editing, scoring, corrections), `review_sample.sh`, `caption_stats.py` |
| 6 Pack | `finalize_parallel.sh` (the run: per-shard `finalize_segmentation.py` with thresholds and tokenizing, then `merge_packs.py`), `finalize_segmentation.sh` (single process, small packs), `segmentation_pack.py` (the memory-mapped record store, `ChainedRecords`, `Sam3Overlay`), `verify_pack.sh`, `verify_segmentation_dataset.py` |
| 6b The rejected entries | `rejected_pack.sh` (the 4.13 M entries whose caption failed the quality gates, with their original captions, tokenized; 30 parts, not merged) |
| The loader | `segmentation.py` (`SegmentationDataset`), `custom400m.py` (the LAION reader; still imported by `train.py` for `read_json_gz`) |
| Run it | `submit_segmentation_pipeline.sh` (the whole chain as packed jobs), `submit_after_judge.sh`, `submit_trial_pack.sh` (a small pack for the smoke test), `run_shards_gpu.sh` / `run_shards_cpu.sh` (many shards in one job; the account runs only 2 to 3 jobs at once, so job arrays are not used), `tidy_logs.sh` |
| SA-V | `prepare_sav.py/.sh` (sample and shard the video records) |
| Testing | `make_tiny_fixture.py` (a fake dataset and weights for CPU runs) |

### Probes and evaluations (results go to `diagnostics/`)

| Files | Question |
|---|---|
| `diagnose_decoder.py/.sh` | What did the decoder learn? IoU against trivial baselines, wrong / no text, wrong image, the CLIP-grid baseline. |
| `decoder_probe.py` + `decoder_probe.sh`, `decoder_scaling_probe.sh`, `caption_noise_probe.sh` | Short runs on the real data: decoder design and optimizer (`legacy` vs `grid` / `grid28`, Adam vs AdamW), more steps vs more unique samples, how much wrong captions cost. |
| `student_probe.py` + `student_probe.sh`, `student_probe_round2.sh`, `student_probe_round3.sh` | The student's optimizer and learning rate, and whether the teacher influences the student (padding mask, Prior readout, soft-label mask term, with the strength and direction of the teacher's gradient). |
| `coverage_check.py/.sh` | Does the decoder cover the masks the first captioner rejected? Scored on 300 hand-labelled masks with gold, original and wrong captions. |
| `study_report.py` | Tables (`summary.md`), CSVs and figures from the student phase's study files: final validation quality, cost per model (parameters, FLOPs, GPU time, attributed GPU energy), the cost of the teacher's signal. |
| `student_eval.py/.sh` | Is the distilled student's teacher influence real? Paired quality differences, agreement with the teacher beyond the truth (shared errors), use of the text, Prior-readout fidelity, on the 1,200 validation frames. |

### SAM 3 as a frozen, prompt-only teacher

| Files | Purpose |
|---|---|
| `sam3_env.sh` | sbatch, 1 GPU: builds `sam3Env` (Python 3.11 + rocketce PyTorch 2.1.2) and climbs PASS/FAIL stages: environment, GPU, a random-weights run, the weights download, the real model, and a 600-entry pilot with a report. |
| `sam3_compat.py` | The few names SAM 3 imports that an old PyTorch lacks (`torch.nn.attention`, `torch.compiler.is_dynamo_compiling`, `register_pytree_node`, a `triton` stub, optional-library stubs), an fp32-safe replacement of its bf16 MLP op, and a guard for bf16 autocast objects on a V100. |
| `sam3_labels.py` | `label` (SAM 3 on image + caption only, top instance, score and a diagnostic IoU; reads the training packs directly with `--seg-dir`, or a transfer pack made by `export`), `report`, `compare` (two label outputs, e.g. fp32 vs fp16), `check`, `export`. |
| `sam3_label.sh` | sbatch launcher for `label`: one process per GPU, `--nodes` scales it; resumable. |
| `sam3_export.sh` | Optional: writes a transfer pack of image + caption for labelling on another machine (not needed now that SAM 3 runs on the cluster). |

## Removed from the tree

Retired code is in the git history (commit `4df9246` and earlier) and in the git-ignored local folder `archive/`, not in the tracked tree: the LAION data builders and verifiers (the corpus was deleted after CLIP and the Prior were trained), the first
segmentation builder (`populate_segmentation_dataset.py` and its subset scripts), the truth-guided SAM 3 mask generator (replaced by `sam3_labels.py`), an old end-to-end test, and `models/predict.py`.

## Where the data is (cluster scratch)

`segmentation/pack` (the 7,081,185-pair training pack and the validation pack, 377 GB), `segmentation/rejected_parts` (30 parts, 212 GB), `segmentation/verified` (judged captions per shard),
`weights_seg_v2` (decoder and the first student-phase checkpoints), `models/` (captioner, judge, SAM 3), `sam3_labels` (SAM 3's masks, once labelled), `probe_cache` (the probes' cached inputs).
