"""Measurements for the paper's student comparison (CHANGES.md 7zzzf).

All models of the student phase (the teacher fine-tune, the distilled student, the no-teacher ablation, the SAM3-distilled student) are trained in ONE process on the SAME batches, so wall-clock time,
data, hardware and the sampler are identical by construction; this module measures what differs: what each model costs and how it learns.

  * GPU ENERGY AND POWER through NVML (ctypes, no extra package): the board's own energy counter (Volta and later), else an integral of the power readings. Summed over all GPUs of the job.
    Only the GPUs are measured (not CPUs, memory or the network): that is stated wherever a number is reported.
  * PER-MODEL TIME: CUDA events around each model's forward, backward and optimizer step, on every STUDY_PROFILE_EVERY-th step (every step would force a synchronisation per segment). It is the
    elapsed time on the GPU stream, so it includes the gaps in which the GPU waits for the CPU (utilisation was 64 % in job 4967621): the cost of running that model here, not pure compute.
    A model's time also depended on WHERE in the sequence it ran (that job: the ablation, always last, showed a backward twice the distilled student's), so train.py runs the students in every
    order in turn; the backward time by position is recorded too, which shows how large that effect is.
  * ENERGY PER MODEL is an ATTRIBUTION, not a measurement (the models share one GPU, and NVML cannot split a board's power between them): in each logging interval the energy the GPUs used is
    divided in proportion to the share of the interval's wall-clock time each model's measured GPU time occupies; the rest (data loading, evaluation, checkpoint writing, synchronisation) is 'other'.
    This assumes power is about the same while the different models run, which is a simplification. The teacher's forward pass is its own bucket because it serves both the teacher's training and
    the distilled student's training signal (its target and the Prior readout): the cost of distillation in the paper is the student's own bucket plus that one.
  * LOSS CURVES (the interval mean over all GPUs, split into the truth term, the teacher / SAM 3 term and the Prior readout), VALIDATION on the whole split (loss, ranked IoU, IoU at 0, and for the
    students how closely they follow the teacher), gradient norms, learning rates, throughput, GPU memory, utilisation, temperature, clocks.
  * PARAMETERS and an estimate of FLOPs per forward pass (the torch profiler counts matrix multiplications and convolutions only: attention is not counted, so it is a lower bound).
Everything goes to Weights & Biases (a run named student-study-<job id>, in the group student-study) AND to a local file <CHECKPOINT_DIR>/study/metrics_job<id>.jsonl that data/study_report.py turns
into the paper's tables, so a failed W&B upload loses nothing.
"""
import contextlib
import ctypes
import hashlib
import json
import math
import os
import time

# =============================================================================================================================================================== NVML through ctypes


class _Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def nvml_index_for_device(device_index):
    """NVML counts physical GPUs; torch counts the visible ones. With CUDA_VISIBLE_DEVICES a list of integers, map through it."""
    parts = [p.strip() for p in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if p.strip()]
    if parts and all(p.isdigit() for p in parts) and device_index < len(parts):
        return int(parts[device_index])
    return device_index


class GpuMeter:
    """Energy, power, utilisation, temperature, clock and memory of ONE GPU. If NVML is not there every reading is None and `available` is False. `lib` is for tests."""

    def __init__(self, index, lib=None):
        self.index, self.available, self.error, self.energy_source, self.uuid = index, False, None, None, None
        self._lib, self._handle = lib, None
        self._last_t, self._last_p, self._integral_j = None, None, 0.0
        try:
            if self._lib is None:
                for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
                    try:
                        self._lib = ctypes.CDLL(name)
                        break
                    except OSError:
                        continue
                if self._lib is None:
                    raise OSError("libnvidia-ml not found")
            if self._lib.nvmlInit_v2() != 0:
                raise RuntimeError("nvmlInit failed")
            handle = ctypes.c_void_p()
            if self._lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)) != 0:
                raise RuntimeError(f"no NVML handle for GPU {index}")
            self._handle = handle
            self.available = True
            try:                                                        # the board's identity: lets the job check that its ranks measure DIFFERENT GPUs
                buf = ctypes.create_string_buffer(96)
                if self._lib.nvmlDeviceGetUUID(handle, buf, ctypes.c_uint(96)) == 0:
                    self.uuid = buf.value.decode()
            except Exception:                                           # noqa: BLE001
                pass
            self.energy_source = "counter" if self._counter_mj() is not None else ("integrated power" if self._power_w() is not None else None)
        except Exception as e:                                          # noqa: BLE001  telemetry must never stop a training job
            self.error = f"{type(e).__name__}: {e}"

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        return v.value if fn(self._handle, *args, ctypes.byref(v)) == 0 else None

    def _counter_mj(self):
        v = ctypes.c_ulonglong()
        return v.value if self._lib.nvmlDeviceGetTotalEnergyConsumption(self._handle, ctypes.byref(v)) == 0 else None

    def _power_w(self):
        mw = self._uint(self._lib.nvmlDeviceGetPowerUsage)
        return None if mw is None else mw / 1000.0

    def energy_j(self):
        """Joules since the board was powered up (the counter), or since this object was made (the integral); None if neither works."""
        if not self.available:
            return None
        mj = self._counter_mj()
        if mj is not None:
            return mj / 1000.0
        p = self._power_w()
        if p is None:
            return None
        now = time.time()
        if self._last_t is not None:
            self._integral_j += 0.5 * (p + self._last_p) * (now - self._last_t)
        self._last_t, self._last_p = now, p
        return self._integral_j

    def sample(self):
        """Instantaneous readings (None where unavailable)."""
        out = {"power_w": None, "util_pct": None, "temp_c": None, "sm_mhz": None, "mem_used_gb": None}
        if not self.available:
            return out
        try:
            out["power_w"] = self._power_w()
            u = _Util()
            if self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(u)) == 0:
                out["util_pct"] = float(u.gpu)
            t = self._uint(self._lib.nvmlDeviceGetTemperature, ctypes.c_uint(0))
            out["temp_c"] = None if t is None else float(t)
            c = self._uint(self._lib.nvmlDeviceGetClockInfo, ctypes.c_uint(1))
            out["sm_mhz"] = None if c is None else float(c)
            m = _Mem()
            if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(m)) == 0:
                out["mem_used_gb"] = m.used / 2 ** 30
        except Exception:                                               # noqa: BLE001
            pass
        return out


# =============================================================================================================================================================== segment timer

SEGMENTS = ("teacher_fwd", "student_fwd", "ablation_fwd", "sam3_fwd", "loss", "teacher_bwd", "student_bwd", "ablation_bwd", "sam3_bwd", "teacher_opt", "student_opt", "ablation_opt", "sam3_opt")
# which model a segment belongs to; 'teacher_fwd' (the frozen text encoder and Prior, and the decoder's forward) is shared by the teacher's training and the distilled student's signal; 'loss' is shared
OWNER = {"teacher_fwd": "teacher_forward", "loss": "loss_shared", "teacher_bwd": "teacher", "teacher_opt": "teacher", "student_fwd": "student", "student_bwd": "student", "student_opt": "student",
         "ablation_fwd": "ablation", "ablation_bwd": "ablation", "ablation_opt": "ablation", "sam3_fwd": "sam3", "sam3_bwd": "sam3", "sam3_opt": "sam3"}
OWNERS = ("teacher_forward", "teacher", "student", "ablation", "sam3", "loss_shared")
POSITIONS = 3              # at most this many students run one after another (distilled, ablation, SAM 3); their backward time is also summed by position


class _Seg:
    __slots__ = ("timer", "name", "start", "position")

    def __init__(self, timer, name, position=None):
        self.timer, self.name, self.start, self.position = timer, name, None, position

    def __enter__(self):
        t = self.timer
        if t.use_cuda:
            self.start = t.torch.cuda.Event(enable_timing=True)
            self.start.record()
        else:
            self.start = time.perf_counter()

    def __exit__(self, *exc):
        t = self.timer
        if t.use_cuda:
            end = t.torch.cuda.Event(enable_timing=True)
            end.record()
            t.pending.append((self.name, self.start, end, self.position))
        else:
            t.pending.append((self.name, self.start, time.perf_counter(), self.position))
        return False


class SegTimer:
    """Times named segments on every `sample_every`-th step. On other steps `seg()` is a no-op context, so the overhead is one comparison."""

    def __init__(self, enabled, sample_every, torch_module=None, use_cuda=False):
        self.enabled, self.sample_every, self.torch, self.use_cuda = enabled, max(1, sample_every), torch_module, use_cuda
        self.active, self.pending = False, []
        self.sums_ms = {n: 0.0 for n in SEGMENTS}
        self.position_ms = [0.0] * POSITIONS
        self.sampled = 0
        self._noop = contextlib.nullcontext()

    def begin_step(self, step):
        self.active = self.enabled and step % self.sample_every == self.sample_every - 1
        self.pending = []

    def seg(self, name, position=None):
        return _Seg(self, name, position) if self.active else self._noop

    def end_step(self):
        if not self.active:
            return
        if self.use_cuda:
            self.torch.cuda.synchronize()
            timed = [(name, s.elapsed_time(e), pos) for name, s, e, pos in self.pending]
        else:
            timed = [(name, (e - s) * 1000.0, pos) for name, s, e, pos in self.pending]
        for name, ms, pos in timed:
            self.sums_ms[name] += ms
            if pos is not None:
                self.position_ms[pos - 1] += ms
        self.sampled += 1
        self.active, self.pending = False, []

    def take(self):
        """The sums since the last call (a list in SEGMENTS order), the number of sampled steps and the sums by position (POSITIONS values); resets."""
        out = [self.sums_ms[n] for n in SEGMENTS], self.sampled, list(self.position_ms)
        self.sums_ms = {n: 0.0 for n in SEGMENTS}
        self.position_ms = [0.0] * POSITIONS
        self.sampled = 0
        return out


# =============================================================================================================================================================== energy attribution


def attribute_energy(total_j, seg_mean_ms, n_steps, wall_s):
    """Divides `total_j` (all GPUs, one interval) among the owners in proportion to their measured GPU time. seg_mean_ms: mean milliseconds per step of each segment (SEGMENTS order);
    n_steps: steps in the interval; wall_s: wall-clock seconds of the interval. Returns {owner: joules, 'other': joules}; the parts sum to total_j."""
    gpu_s = {o: 0.0 for o in OWNERS}
    for name, ms in zip(SEGMENTS, seg_mean_ms):
        gpu_s[OWNER[name]] += ms / 1000.0 * n_steps
    busy = sum(gpu_s.values())
    scale = min(1.0, wall_s / busy) if busy > 0 and wall_s > 0 else 1.0           # a sampled mean can overshoot the interval a little; never attribute more than all of it
    out = {o: 0.0 for o in OWNERS}
    if wall_s > 0 and total_j is not None:
        for o in OWNERS:
            out[o] = total_j * gpu_s[o] * scale / wall_s
    out["other"] = max(0.0, (total_j or 0.0) - sum(out.values()))
    return out


# =============================================================================================================================================================== helpers for validation metrics


def ranked_iou(score, mask):
    """The best k pixels by score, k = the size of the mask; None when the mask is empty or the whole frame (same definition as data/student_eval.py)."""
    gt = (mask > 0.5).flatten()
    k = int(gt.sum().item())
    if k == 0 or k == gt.numel():
        return None
    sel = gt.new_zeros(gt.shape)
    sel[score.flatten().topk(k).indices] = True
    union = (sel | gt).sum().item()
    return (sel & gt).sum().item() / union if union else None


def hard_iou(logits, mask):
    pred, gt = logits > 0, mask > 0.5
    union = (pred | gt).sum().item()
    return (pred & gt).sum().item() / union if union else None


def pearson(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    a, b = a - a.mean(), b - b.mean()
    d = (a.norm() * b.norm()).item()
    return (a @ b).item() / d if d > 1e-12 else None


def count_forward_flops(fn):
    """FLOPs of one call of fn() by the torch profiler (matrix multiplications and convolutions only: a lower bound); None if the profiler cannot do it."""
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True) as prof:
            fn()
        return float(sum(getattr(e, "flops", 0) or 0 for e in prof.key_averages()))
    except Exception:                                                   # noqa: BLE001
        return None


# =============================================================================================================================================================== the study


class StudyTelemetry:
    """One per training job. Every rank must call step_end() at every step and log_val() after every evaluation (they contain collectives); only rank 0 writes."""

    SCALARS = ("kd/student", "sup/student", "prior/student", "kd/sam3", "sup/sam3", "sam3_frac", "data_wait_s", "step_s")

    def __init__(self, names, run, is_main, world_size, device, torch_module, dist_module, checkpoint_dir, job_id, log_every, profile_every, enabled=True, meter=None):
        self.enabled, self.names, self.run, self.is_main, self.world = enabled, list(names), run, is_main, max(1, world_size)
        self.device, self.torch, self.dist, self.job_id, self.log_every = device, torch_module, dist_module, str(job_id), max(1, log_every)
        self.use_cuda = bool(torch_module is not None and torch_module.cuda.is_available() and str(device).startswith("cuda"))
        self.timer = SegTimer(enabled, profile_every, torch_module, self.use_cuda)
        self.profile_every = max(1, profile_every)
        self.keys = [f"loss/{n}" for n in self.names] + [f"grad/{n}" for n in self.names] + list(self.SCALARS)
        self.acc = {k: [0.0, 0] for k in self.keys}                    # key -> [sum, count]
        self.cum_energy_j = {**{o: 0.0 for o in OWNERS}, "other": 0.0, "total": 0.0}
        self.t0 = time.time()
        self.t_interval = self.t0
        self.steps_in_interval = 0
        self.steps_total = 0
        self.eval_s_interval = 0.0
        self.meter = meter
        if enabled and meter is None and self.use_cuda:
            self.meter = GpuMeter(nvml_index_for_device(torch_module.cuda.current_device()))
        self._e_last = self.meter.energy_j() if self.meter is not None else None
        # Does every rank measure its OWN physical GPU? (Slurm's GPU isolation can make torch's device numbers differ from NVML's; two ranks on one board would count it twice and miss another.)
        # A collective: every rank takes part, those without an NVML identity contribute 0. The value (and a warning) is for rank 0.
        self.gpu_ids_unique = None
        uid = getattr(self.meter, "uuid", None)
        if enabled and self.world > 1 and self.dist is not None and self.dist.is_available() and self.dist.is_initialized():
            vec = [0.0] * self.world
            vec[self.dist.get_rank()] = float(int(hashlib.sha1(uid.encode()).hexdigest()[:13], 16)) if uid else 0.0
            ids = self._reduce(vec)
            if all(v > 0 for v in ids):
                self.gpu_ids_unique = len(set(ids))
            if is_main and self.gpu_ids_unique is not None and self.gpu_ids_unique != self.world:
                print(f"[study] WARNING: {self.world} ranks but only {self.gpu_ids_unique} distinct GPUs in NVML: the energy figures count some boards twice and miss others", flush=True)
        elif uid:
            self.gpu_ids_unique = 1
        self.path = None
        self._wandb_defined = False
        if enabled and is_main:
            d = os.path.join(checkpoint_dir, "study")
            os.makedirs(d, exist_ok=True)
            self.path = os.path.join(d, f"metrics_job{self.job_id}.jsonl")
            self._define_wandb_metrics()
        self.last_val = {}

    # ---- output
    def _define_wandb_metrics(self):
        try:
            self.run.define_metric("train/step")
            for pattern in ("train/*", "val/*", "perf/*", "power/*", "energy/*", "time/*"):
                self.run.define_metric(pattern, step_metric="train/step")
        except Exception:                                               # noqa: BLE001
            pass

    def write(self, record):
        if not (self.enabled and self.is_main):
            return
        record = dict(record, job_id=self.job_id, wall_time=time.time())
        try:
            with open(self.path, "a") as f:
                f.write(json.dumps(record, default=float) + "\n")
        except Exception:                                               # noqa: BLE001
            pass

    def wandb_log(self, flat):
        if not (self.enabled and self.is_main):
            return
        try:
            self.run.log({k: v for k, v in flat.items() if v is not None and not (isinstance(v, float) and not math.isfinite(v))})
        except Exception:                                               # noqa: BLE001
            pass

    # ---- configuration and complexity
    def log_config(self, config, key="study"):
        self.write({"type": "config", "key": key, **config})
        try:
            if self.is_main and self.run is not None:
                self.run.config.update({key: config}, allow_val_change=True)
        except Exception:                                               # noqa: BLE001
            pass

    # ---- per-step hooks
    def begin_step(self, step):
        self.timer.begin_step(step)

    def seg(self, name, position=None):
        return self.timer.seg(name, position)

    def add(self, key, value):
        """Adds a per-step scalar (a number that is already a mean over the step's frames). None and non-finite values are left out."""
        if not self.enabled or value is None or not math.isfinite(value):
            return
        a = self.acc[key]
        a[0] += float(value)
        a[1] += 1

    def end_step(self, step, extra_flat=None):
        """Call once per optimizer step on EVERY rank. Flushes (collectives!) every log_every steps."""
        if not self.enabled:
            return
        self.timer.end_step()
        self.steps_in_interval += 1
        self.steps_total += 1
        # The flush holds collectives, so every rank must reach it at the same step: the trigger is the step INDEX (the same on all ranks, also when one rank has no batch
        # and the caller only calls end_step for it), not a per-rank count. (step + 1) makes the intervals full-length: steps 0..log_every-1 are the first.
        if (step + 1) % self.log_every == 0:
            self._flush(step, extra_flat or {})

    def note_eval_time(self, seconds):
        self.eval_s_interval += seconds

    # ---- the interval
    def _reduce(self, vec, op="sum"):
        t = self.torch.tensor(vec, dtype=self.torch.float64, device=self.device)
        if self.dist is not None and self.dist.is_available() and self.dist.is_initialized() and self.world > 1:
            self.dist.all_reduce(t, op=self.dist.ReduceOp.SUM if op == "sum" else self.dist.ReduceOp.MAX)
        return t.tolist()

    def _flush(self, step, extra_flat):
        now = time.time()
        wall = max(1e-9, now - self.t_interval)
        # energy of THIS GPU over the interval
        e_now = self.meter.energy_j() if self.meter is not None else None
        d_e = (e_now - self._e_last) if (e_now is not None and self._e_last is not None) else 0.0
        have_e = 1.0 if (e_now is not None and self._e_last is not None) else 0.0
        self._e_last = e_now if e_now is not None else self._e_last
        smp = self.meter.sample() if self.meter is not None else {}
        seg_ms, sampled, position_ms = self.timer.take()
        # one vector: [energy, have_energy, util, temp, clock, power, n_util, sampled_steps, *seg_ms, then (sum, count) per scalar key]
        head = [d_e, have_e, smp.get("util_pct") or 0.0, smp.get("temp_c") or 0.0, smp.get("sm_mhz") or 0.0, smp.get("power_w") or 0.0, 1.0 if smp.get("util_pct") is not None else 0.0, float(sampled)]
        body = list(seg_ms) + list(position_ms)
        for k in self.keys:
            body += self.acc[k]
        red = self._reduce(head + body)
        peak = self._reduce([float(self.torch.cuda.max_memory_allocated() / 2 ** 30) if self.use_cuda else 0.0, smp.get("temp_c") or 0.0], op="max")
        if self.is_main:
            e_tot, n_e, util, temp, clk, pw, n_u, n_s = red[:8]
            segs = red[8:8 + len(SEGMENTS)]
            positions = red[8 + len(SEGMENTS):8 + len(SEGMENTS) + POSITIONS]
            kv = red[8 + len(SEGMENTS) + POSITIONS:]
            vals = {k: (kv[2 * i] / kv[2 * i + 1] if kv[2 * i + 1] > 0 else None) for i, k in enumerate(self.keys)}
            seg_mean_ms = [(s / n_s if n_s > 0 else 0.0) for s in segs]            # mean ms per sampled step, over all GPUs
            step_s = vals.get("step_s")
            energy_ok = n_e >= self.world * 0.5
            attr = attribute_energy(e_tot, seg_mean_ms, self.steps_in_interval, wall) if energy_ok else None
            if attr is not None:
                for o, j in attr.items():
                    self.cum_energy_j[o] += j
                self.cum_energy_j["total"] += e_tot
            elapsed_h = (now - self.t0) / 3600.0
            flat = {"train/step": step, "time/elapsed_h": elapsed_h, "train/samples": (step + 1) * self.world, "time/interval_s": wall, "time/eval_s_in_interval": self.eval_s_interval}
            for n in self.names:
                flat[f"train/{n}/loss"] = vals.get(f"loss/{n}")
                flat[f"train/{n}/grad_norm"] = vals.get(f"grad/{n}")
            for k, label in (("kd/student", "train/student/kd"), ("sup/student", "train/student/sup"), ("prior/student", "train/student/prior_readout"),
                             ("kd/sam3", "train/sam3/kd"), ("sup/sam3", "train/sam3/sup"), ("sam3_frac", "train/sam3/frac_frames_with_mask")):
                if vals.get(k) is not None:
                    flat[label] = vals[k]
            for name, ms in zip(SEGMENTS, seg_mean_ms):
                if OWNER[name] in ("teacher_forward", "loss_shared") or OWNER[name] in self.names:       # no flat zero lines for a model that is not trained in this job
                    flat[f"perf/{name}_ms"] = ms
            for i, total_ms in enumerate(positions, start=1):
                if total_ms > 0 and n_s > 0:
                    flat[f"perf/bwd_ms_at_position_{i}"] = total_ms / n_s
            flat["perf/data_wait_ms"] = None if vals.get("data_wait_s") is None else vals["data_wait_s"] * 1000.0
            flat["perf/step_ms"] = None if step_s is None else step_s * 1000.0
            flat["perf/steps_per_s"] = self.steps_in_interval / wall
            flat["perf/gpu_mem_peak_gb"] = peak[0]
            if n_u > 0:
                flat["power/gpu_util_pct"], flat["power/gpu_temp_c_mean"], flat["power/sm_clock_mhz"], flat["power/instant_w_per_gpu"] = util / n_u, temp / n_u, clk / n_u, pw / n_u
            flat["power/gpu_temp_c_max"] = peak[1]
            if attr is not None:
                flat["power/avg_w_per_gpu"] = e_tot / (wall * self.world)
                flat["energy/total_kwh"] = self.cum_energy_j["total"] / 3.6e6
                for o in list(OWNERS) + ["other"]:
                    if o in ("teacher_forward", "loss_shared", "other") or o in self.names:
                        flat[f"energy/{o}_kwh"] = self.cum_energy_j[o] / 3.6e6
            flat.update(extra_flat or {})
            self.wandb_log(flat)
            self.write({"type": "train", **{k: v for k, v in flat.items() if v is not None}})
        for k in self.keys:
            self.acc[k] = [0.0, 0]
        self.t_interval = time.time()
        self.steps_in_interval = 0
        self.eval_s_interval = 0.0

    # ---- validation
    def log_val(self, step, metrics, eval_s, best=None):
        """metrics: {model: {metric: value}} already averaged over the whole validation split (every rank holds the same numbers)."""
        self.note_eval_time(eval_s)
        self.last_val = metrics
        if not (self.enabled and self.is_main):
            return
        flat = {"train/step": step, "time/elapsed_h": (time.time() - self.t0) / 3600.0, "time/eval_s": eval_s}
        for m, d in metrics.items():
            for k, v in d.items():
                flat[f"val/{m}/{k}"] = v
        for m, v in (best or {}).items():
            flat[f"val/{m}/best_loss"] = v
        self.wandb_log(flat)
        self.write({"type": "val", **{k: v for k, v in flat.items() if v is not None}})

    # ---- the end
    def finish(self, extra=None, last_step=None):
        """Call on EVERY rank (it flushes the last, partial interval, which contains collectives)."""
        if self.enabled and self.steps_in_interval > 0:
            self._flush(self.steps_total - 1 if last_step is None else last_step, {})
        summary = {"type": "final", "steps": self.steps_total, "elapsed_h": (time.time() - self.t0) / 3600.0, "gpus": self.world,
                   "energy_kwh": {k: v / 3.6e6 for k, v in self.cum_energy_j.items()}, "energy_source": getattr(self.meter, "energy_source", None), "last_val": self.last_val, **(extra or {})}
        self.write(summary)
        try:
            if self.enabled and self.is_main and self.run is not None:
                if summary["energy_kwh"].get("total", 0) > 0:                 # nothing is written when no energy was measured: a 0 kWh would read as a measurement
                    for k, v in summary["energy_kwh"].items():
                        self.run.summary[f"energy_kwh/{k}"] = v
                self.run.summary["elapsed_h"] = summary["elapsed_h"]
        except Exception:                                               # noqa: BLE001
            pass
