"""Weights & Biases that cannot take a training job down.

Job 4884921 (the training smoke test) died in the first seconds, before any training, with
    wandb.errors.CommError: 'NoneType' object has no attribute 'get'
raised from wandb 0.16.6's server_settings_introspection(). That function asks the W&B server for its type "ServerSettings" and reads
`res.get("ServerSettingsType", {}).get("fields", ...)`; the server now answers with ServerSettingsType: null, so the client calls .get on None.
Nothing in this project changed: the same wandb 0.16.6 initialised fine on 12 October (the Prior run), and the newest wandb that runs on
Python 3.9 (0.22.x) still has the same line, so upgrading segEnv would not help.

init_wandb() therefore tries, in this order, and says which one it got:
  1. online, with that one probe made null-safe. The probe runs in wandb's backend, which is a separate service process by default, where this
     process cannot patch it; so the service is switched off (WANDB__DISABLE_SERVICE, set on import) and the backend runs as a thread of this
     process (start_method="thread"), with the patch applied before init. Checked against a stand-in server that answers the probe with null
     (reproduces the exact CommError on plain wandb 0.16.6; with this it initialises, logs and uploads).
  2. offline (nothing is sent; the run is written under wandb/offline-run-*). Upload it later from a machine with a current wandb:
     `wandb sync wandb/offline-run-*` (wandb 0.16.6 on the cluster cannot upload while the server answers like this).
  3. disabled (no logging at all).
A logging problem must never cost a 48-hour allocation.
"""
import os
import sys

# The backend must run inside this process or the patch below cannot reach it: wandb's default "service" process would run the probe. This is read when
# wandb is first set up (the login or the init), so it has to be in the environment before that; importing this module early enough does it.
os.environ.setdefault("WANDB__DISABLE_SERVICE", "true")

import wandb  # noqa: E402


def patch_server_settings_probe():
    """Makes wandb's ServerSettings schema probe tolerate a null answer. Safe to call twice; does nothing if wandb has no such function."""
    try:
        from wandb.sdk.internal import internal_api
        api = internal_api.Api
        original = api.server_settings_introspection
    except (ImportError, AttributeError):
        return False
    if getattr(original, "_null_safe", False):
        return True

    def null_safe(self):
        try:
            original(self)
        except Exception:                      # CommError wrapping the AttributeError above
            self._server_settings_type = []    # "the server has no extra settings": upsert_run then simply leaves them out

    null_safe._null_safe = True
    api.server_settings_introspection = null_safe
    return True


def init_wandb(**kwargs):
    """wandb.init(**kwargs) with the fallbacks described above. Returns the run object (a real one, an offline one, or a disabled one)."""
    patched = patch_server_settings_probe()
    try:
        settings = kwargs.pop("settings", None)
        if settings is None:
            settings = wandb.Settings(start_method="thread") if patched else wandb.Settings()
        run = wandb.init(settings=settings, **kwargs)
        print(f"[wandb] online run {getattr(run, 'name', '?')}", flush=True)
        return run
    except Exception as e:                     # noqa: BLE001 -- anything: CommError, a timeout, no network
        print(f"[wandb] online init failed ({type(e).__name__}: {e}); trying offline mode", file=sys.stderr, flush=True)
    try:
        run = wandb.init(mode="offline", **kwargs)
        print("[wandb] OFFLINE run: metrics are written under wandb/offline-run-*; upload them later with `wandb sync` from a machine with a current wandb", flush=True)
        return run
    except Exception as e:                     # noqa: BLE001
        print(f"[wandb] offline init failed too ({type(e).__name__}: {e}); logging is disabled for this run", file=sys.stderr, flush=True)
    return wandb.init(mode="disabled")
