"""Turns the student study's metrics files into the paper's tables, curves and figures (CHANGES.md 7zzzf).

    python data/study_report.py --dir <CHECKPOINT_DIR>/study [--out <folder>]

reads every metrics_job*.jsonl in the folder (one per Slurm job: a run that continued after the 48 h limit has several; they are joined in job order) and writes, next to them in report/ by default:
    summary.md          the tables: setup, final validation quality, cost per model (parameters, FLOPs, GPU time per step, attributed GPU energy), the cost of the teacher's signal
    train_curves.csv    one row per logging interval (every column the run logged)
    val_curves.csv      one row per validation pass
    loss_curves.png, val_curves.png, energy.png, time_per_step.png   (only when matplotlib is installed)

What the numbers are, and are not (the same text is in summary.md):
  * All models were trained in ONE process on the same batches, so wall-clock time, GPUs, data and data order are identical for every model. What differs is what each costs and how it learns.
  * ENERGY is the GPU boards' own energy counter (NVML), summed over every GPU of the job. It does not include CPUs, memory, network or cooling. The split per model is an ATTRIBUTION: the models
    share the GPUs, and NVML cannot say which model drew which watt, so each interval's energy is divided in proportion to the share of that interval's wall-clock time each model's measured time
    (CUDA events on every STUDY_PROFILE_EVERY-th step; the elapsed time on the GPU stream, gaps spent waiting for the CPU included) occupies. It assumes power is about the same whichever model
    runs. The students run in every order in turn, so that no model benefits from its place in the sequence. 'teacher forward' is its own line because it serves the teacher's
    training AND the distilled student's signal; 'shared loss' is the loss computation of all models; 'other' is everything not timed (data loading, evaluation, checkpoints, synchronisation).
  * One seed per model: differences between models are not tested for significance here. data/student_eval.py does the paired evaluation (bootstrap intervals) on the saved weights.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

MODELS = ("teacher", "student", "ablation", "sam3")
LABEL = {"teacher": "Teacher (fine-tuned decoder)", "student": "Distilled student (teacher mask + Prior readout)", "ablation": "Ablation (truth only)", "sam3": "SAM 3-distilled student"}
OWNERS = ("teacher_forward", "teacher", "student", "ablation", "sam3", "loss_shared", "other")
OWNER_LABEL = {"teacher_forward": "Teacher forward (shared)", "loss_shared": "Loss computation (shared)", "other": "Not timed (data, evaluation, checkpoints, sync)", **LABEL}
STEP_SEGMENTS = {"teacher": ("teacher_bwd", "teacher_opt"), "student": ("student_fwd", "student_bwd", "student_opt"), "ablation": ("ablation_fwd", "ablation_bwd", "ablation_opt"),
                 "sam3": ("sam3_fwd", "sam3_bwd", "sam3_opt")}


def read_jobs(folder):
    jobs = []
    for path in sorted(glob.glob(os.path.join(folder, "metrics_job*.jsonl")), key=lambda p: (len(p), p)):
        recs = []
        with open(path) as f:
            for line in f:
                try:
                    recs.append(json.loads(line))
                except ValueError:                                # a job killed in the middle of a write leaves a cut last line
                    continue
        jobs.append({"path": path, "id": os.path.basename(path)[len("metrics_job"):-len(".jsonl")], "config": [r for r in recs if r["type"] == "config"],
                     "train": [r for r in recs if r["type"] == "train"], "val": [r for r in recs if r["type"] == "val"], "final": next((r for r in recs if r["type"] == "final"), None)})
    return jobs


def mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=4, none="n/a"):
    if x is None:
        return none
    return f"{x:.{nd}g}" if abs(x) < 1e-3 or abs(x) >= 1e5 else f"{x:.{nd}f}".rstrip("0").rstrip(".")


def job_energy(job):
    """kWh per owner of one job: the final record's totals (they include the last partial interval), else the last interval's cumulative values; None if the job had no energy counter."""
    if job["final"] and job["final"].get("energy_kwh") and job["final"]["energy_kwh"].get("total", 0) > 0:
        return dict(job["final"]["energy_kwh"])
    for r in reversed(job["train"]):
        if "energy/total_kwh" in r:
            return {o: r.get(f"energy/{o}_kwh", 0.0) for o in OWNERS} | {"total": r["energy/total_kwh"]}
    return None


def build(jobs):
    cfg = {}
    for j in jobs:
        for c in j["config"]:
            cfg.setdefault(c.get("key", "study"), c)                # the first job's setup describes the run
    models = [m for m in MODELS if m in (cfg.get("study", {}).get("models") or [])] or [m for m in MODELS if any(f"train/{m}/loss" in r for j in jobs for r in j["train"])]
    train = [r for j in jobs for r in j["train"]]
    val = [r for j in jobs for r in j["val"]]
    energy_jobs = [job_energy(j) for j in jobs]
    energy = None
    if energy_jobs and all(e is not None for e in energy_jobs):
        energy = {o: sum(e.get(o, 0.0) for e in energy_jobs) for o in list(OWNERS) + ["total"]}
    elapsed_h = sum(max([r.get("time/elapsed_h", 0.0) for r in j["train"] + j["val"]] or [0.0]) for j in jobs)
    return cfg, models, train, val, energy, elapsed_h


def write_csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def summary(jobs, cfg, models, train, val, energy, elapsed_h):
    c = cfg.get("study", {})
    fl = cfg.get("study_flops", {}).get("flops_per_frame_forward", {})
    params = c.get("params", {})
    steps = max([r.get("train/step", 0) for r in train + val] or [0]) + 1
    gpus = c.get("world_size") or 1
    L = ["# Student study: summary", ""]
    L += ["## Setup", "",
          f"- Models trained together, in one process on identical batches: {', '.join(LABEL[m] for m in models)}.",
          f"- {steps:,} optimizer steps (global step of the last record) on {gpus} GPU(s), batch {c.get('batch_size_per_gpu', '?')} per GPU; wall time {fmt(elapsed_h, 3)} h over {len(jobs)} job(s) ({', '.join(j['id'] for j in jobs)}), i.e. {fmt(elapsed_h * gpus, 4)} GPU-hours.",
          f"- Hardware: {c.get('hardware', {}).get('gpu', '?')}, CUDA {c.get('hardware', {}).get('cuda')}, torch {c.get('hardware', {}).get('torch')}.",
          f"- Energy counter: {'GPU boards via NVML (' + str(c.get('energy', {}).get('source')) + '), ' + str(c.get('energy', {}).get('distinct_gpus_measured')) + ' distinct GPUs measured' if c.get('energy', {}).get('nvml_available') else 'NOT AVAILABLE in this run (no NVML): no energy figures below'}.", ""]
    h = c.get("hyperparameters", {})
    if h:
        L += ["Settings: " + ", ".join(f"{k}={v}" for k, v in h.items() if v not in (None, "")), ""]

    # ---- final validation (the last validation record)
    L += ["## Validation quality at the end of training", ""]
    if val:
        last = val[-1]
        L += [f"Whole validation split, at step {last.get('train/step')}. Loss is the supervised loss against the true mask, the same measure for every model; ranked IoU takes the best k pixels by score, k = the size of the true mask (no threshold). "
              "'vs teacher' columns: how closely a student follows the teacher (correlation of the residuals p - truth = do they share their ERRORS; the part labels alone cannot explain).", ""]
        cols = [("loss", "val loss"), ("best_loss", "best val loss"), ("ranked_iou", "ranked IoU"), ("hard_iou", "IoU at 0"), ("corr_residuals", "corr(residuals) vs teacher"), ("corr_logits", "corr(logits) vs teacher"), ("abs_prob_diff", "mean abs diff vs teacher")]
        L += ["| model | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
        for m in models:
            L.append(f"| {LABEL[m]} | " + " | ".join(fmt(last.get(f"val/{m}/{k}")) for k, _ in cols) + " |")
        L.append("")
    else:
        L += ["No validation record found.", ""]

    # ---- training loss (mean of the last tenth of the intervals)
    tail = train[-max(1, len(train) // 10):]
    L += ["## Training loss (mean of the last tenth of the logged intervals)", "", "| model | loss | its truth term | its teacher / SAM 3 term | grad norm |", "|---|---|---|---|---|"]
    for m in models:
        sup = mean([r.get(f"train/{m}/sup") for r in tail]) if m in ("student", "sam3") else mean([r.get(f"train/{m}/loss") for r in tail])
        kd = mean([r.get(f"train/{m}/kd") for r in tail]) if m in ("student", "sam3") else None
        L.append(f"| {LABEL[m]} | {fmt(mean([r.get(f'train/{m}/loss') for r in tail]))} | {fmt(sup)} | {fmt(kd)} | {fmt(mean([r.get(f'train/{m}/grad_norm') for r in tail]))} |")
    if "sam3" in models:
        L += ["", f"Fraction of frames with a usable SAM 3 mask: {fmt(mean([r.get('train/sam3/frac_frames_with_mask') for r in train]), 3)} (the SAM 3 student trains on the truth alone on the others)."]
    L.append("")

    # ---- cost
    L += ["## Cost of each model", ""]
    ms = {s: mean([r.get(f"perf/{s}_ms") for r in train]) for s in ("teacher_fwd", "loss") + sum(STEP_SEGMENTS.values(), ())}
    L += ["GPU time is per optimizer step (all frames of the step), measured with CUDA events on a sample of the steps; the teacher's forward pass (frozen text encoder and Prior, and the decoder) is shared and listed on its own.", "",
          "| model | trainable parameters | forward FLOPs per frame | GPU time per step (ms) | attributed GPU energy (kWh) | share of energy |", "|---|---|---|---|---|---|"]
    pkey = {"teacher": "teacher_decoder_trained", "student": "student", "ablation": "ablation", "sam3": "sam3"}
    fkey = {"teacher": "teacher_forward_incl_text_encoder_and_prior", "student": "student", "ablation": "ablation", "sam3": "sam3"}
    for m in models:
        t = [ms.get(s) for s in STEP_SEGMENTS[m]]
        t_sum = sum(x for x in t if x is not None) if any(x is not None for x in t) else None
        e = None if energy is None else energy.get(m)
        flops_txt = "see the shared row" if m == "teacher" else f"{fmt(fl.get(fkey[m]) / 1e9 if fl.get(fkey[m]) else None, 4)} GFLOPs"
        L.append(f"| {LABEL[m]} | {params.get(pkey[m], 'n/a'):,} | {flops_txt} | {fmt(t_sum, 4)} | {fmt(e, 4)} | "
                 f"{fmt(100 * e / energy['total'], 3) + ' %' if (e is not None and energy and energy['total']) else 'n/a'} |")
    L.append(f"| Teacher forward (shared by the teacher's training and the distilled student's signal) | frozen: {params.get('teacher_text_encoder_frozen', 0) + params.get('teacher_prior_frozen', 0):,} + decoder | {fmt(fl.get('teacher_forward_incl_text_encoder_and_prior', 0) / 1e9 or None, 4)} GFLOPs | {fmt(ms.get('teacher_fwd'), 4)} | {fmt(None if energy is None else energy.get('teacher_forward'), 4)} | "
             f"{fmt(100 * energy['teacher_forward'] / energy['total'], 3) + ' %' if energy and energy['total'] else 'n/a'} |")
    pos = {p: mean([x.get(f"perf/bwd_ms_at_position_{p}") for x in train]) for p in (1, 2, 3)}
    if any(v is not None for v in pos.values()):
        L += ["", "Backward time by position in the sequence, whichever student was there (the order rotates, so this does not favour a model; a large spread means the position itself costs time): " + ", ".join(f"position {p}: {fmt(v, 4)} ms" for p, v in pos.items() if v is not None) + "."]
    L += ["", "FLOPs count matrix multiplications and convolutions only (a lower bound; attention's softmax and elementwise work are not counted). SAM 3's own forward pass is not in this table: its masks were produced offline by data/sam3_labels.py (a separate job).", ""]
    if energy:
        L += ["### GPU energy of the whole job, by owner", "", "| owner | kWh | share |", "|---|---|---|"]
        for o in OWNERS:
            if energy.get(o) is not None and (o in ("teacher_forward", "loss_shared", "other") or o in models):
                L.append(f"| {OWNER_LABEL[o]} | {fmt(energy[o], 4)} | {fmt(100 * energy[o] / energy['total'], 3)} % |")
        L.append(f"| **total (all GPUs of the job)** | {fmt(energy['total'], 4)} | 100 % |")
        L += ["", f"Average board power {fmt(mean([r.get('power/avg_w_per_gpu') for r in train]), 4)} W per GPU, GPU utilisation {fmt(mean([r.get('power/gpu_util_pct') for r in train]), 3)} %, peak GPU memory {fmt(max([r.get('perf/gpu_mem_peak_gb', 0) for r in train] or [0]), 3)} GB.", ""]
        if "student" in models and "ablation" in models:
            ex = energy["student"] - energy["ablation"]
            L += ["### What the teacher's signal costs the student", "",
                  f"- The distilled student's own attributed energy exceeds the ablation's by {fmt(ex, 3)} kWh ({fmt(100 * ex / energy['ablation'], 3) if energy['ablation'] else 'n/a'} % of the ablation's): the extra work of its teacher term and Prior readout.",
                  f"- In addition the teacher's forward pass ({fmt(energy['teacher_forward'], 3)} kWh) is needed for every distilled-student step. Here it is paid anyway for training the teacher; a student distilled from a FROZEN teacher would pay it alone.",
                  f"- Together: {fmt(ex + energy['teacher_forward'], 3)} kWh for the distilled student's teacher signal, against {fmt(energy['ablation'], 3)} kWh for the whole ablation.", ""]
    L += ["## How to read these numbers", "", __doc__.split("What the numbers are, and are not (the same text is in summary.md):")[1].strip(), ""]
    return "\n".join(L)


def plots(out, models, train, val, energy):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                               # noqa: BLE001
        print("matplotlib not installed: the CSV files and summary.md are written, the figures are skipped")
        return
    colors = {"teacher": "#6b7280", "student": "#2563eb", "ablation": "#dc2626", "sam3": "#059669"}

    def smooth(ys, k=5):
        out = []
        for i in range(len(ys)):
            w = [y for y in ys[max(0, i - k + 1): i + 1] if y is not None]
            out.append(sum(w) / len(w) if w else None)
        return out

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in models:
        xs = [r["train/step"] for r in train if r.get(f"train/{m}/loss") is not None]
        axes[0].plot(xs, smooth([r[f"train/{m}/loss"] for r in train if r.get(f"train/{m}/loss") is not None]), label=LABEL[m], color=colors[m])
    axes[0].set(title="Training loss (objective of each model)", xlabel="optimizer step", ylabel="loss")
    axes[0].legend(fontsize=7)
    for m in ("student", "sam3"):
        if m in models:
            for key, ls in (("sup", "-"), ("kd", "--")):
                pts = [(r["train/step"], r[f"train/{m}/{key}"]) for r in train if r.get(f"train/{m}/{key}") is not None]
                if pts:
                    axes[1].plot([p[0] for p in pts], smooth([p[1] for p in pts]), ls, color=colors[m], label=f"{m}: {'truth term' if key == 'sup' else 'teacher / SAM 3 term'}")
    pts = [(r["train/step"], r["train/ablation/loss"]) for r in train if r.get("train/ablation/loss") is not None]
    if pts:
        axes[1].plot([p[0] for p in pts], smooth([p[1] for p in pts]), color=colors["ablation"], label="ablation: truth term")
    axes[1].set(title="Loss components", xlabel="optimizer step")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "loss_curves.png"), dpi=150)
    plt.close(fig)

    if val:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for ax, (key, title) in zip(axes, (("loss", "Validation loss"), ("ranked_iou", "Validation ranked IoU"), ("corr_residuals", "Shared errors with the teacher\\n(corr of residuals)"))):
            for m in models:
                pts = [(r["train/step"], r.get(f"val/{m}/{key}")) for r in val if r.get(f"val/{m}/{key}") is not None]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colors[m], label=LABEL[m], markersize=3)
            ax.set(title=title, xlabel="optimizer step")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "val_curves.png"), dpi=150)
        plt.close(fig)

    ms = {s: mean([r.get(f"perf/{s}_ms") for r in train]) or 0.0 for s in ("teacher_fwd", "loss") + sum(STEP_SEGMENTS.values(), ())}
    shade = {"fwd": 0.9, "bwd": 0.6, "opt": 0.3}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(0, ms["teacher_fwd"], color="#9ca3af")
    ax.bar(0, ms["loss"], bottom=ms["teacher_fwd"], color="#d1d5db")
    for i, m in enumerate(models, start=1):
        b = 0.0
        for seg in STEP_SEGMENTS[m]:
            ax.bar(i, ms[seg], bottom=b, color=colors[m], alpha=shade[seg.split("_")[1]])
            b += ms[seg]
    ax.set_xticks(range(len(models) + 1))
    ax.set_xticklabels(["teacher forward\n+ loss (shared)"] + models, fontsize=8)
    ax.set(title="GPU time per optimizer step (ms)", ylabel="ms")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="gray", alpha=a, label=n) for n, a in (("forward", shade["fwd"]), ("backward", shade["bwd"]), ("optimizer step", shade["opt"]))], fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "time_per_step.png"), dpi=150)
    plt.close(fig)

    if energy:
        owners = [o for o in OWNERS if energy.get(o) and (o in ("teacher_forward", "loss_shared", "other") or o in models)]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([OWNER_LABEL[o].split(" (")[0] for o in owners], [energy[o] for o in owners], color=[colors.get(o, "#9ca3af") for o in owners])
        ax.set(title=f"Attributed GPU energy, whole job (total {energy['total']:.3g} kWh)", ylabel="kWh")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "energy.png"), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Tables and figures from the student study's metrics files")
    ap.add_argument("--dir", required=True, help="the study folder: <CHECKPOINT_DIR>/study (or the CHECKPOINT_DIR itself)")
    ap.add_argument("--out", default=None, help="output folder (default: <dir>/report)")
    a = ap.parse_args()
    folder = a.dir if glob.glob(os.path.join(a.dir, "metrics_job*.jsonl")) else os.path.join(a.dir, "study")
    jobs = read_jobs(folder)
    if not jobs:
        sys.exit(f"no metrics_job*.jsonl in {a.dir} (or its study/ folder): the student phase writes them while it trains (STUDY_METRICS=1)")
    out = a.out or os.path.join(folder, "report")
    os.makedirs(out, exist_ok=True)
    cfg, models, train, val, energy, elapsed_h = build(jobs)
    write_csv(os.path.join(out, "train_curves.csv"), train)
    write_csv(os.path.join(out, "val_curves.csv"), val)
    text = summary(jobs, cfg, models, train, val, energy, elapsed_h)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text + "\n")
    plots(out, models, train, val, energy)
    print(f"{len(jobs)} job(s), {len(train)} training intervals, {len(val)} validation passes -> {out}")
    print(text.split("## Training loss")[0])


if __name__ == "__main__":
    main()
