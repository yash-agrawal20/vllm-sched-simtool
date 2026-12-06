# vLLM fork patch

> **For live-engine (GPU) runs use `0001-agentix-plas-scheduler-full.patch`.**
> It also modifies `vllm/v1/core/sched/scheduler.py`, which wires the PLAS
> config into the queue and records attained service each step. The
> three-file patch below is enough for the simulator but not for live runs.
> See `../harness/README.md`.

`0001-autellix-plas-scheduler.patch` adds a program-aware / least-attained-service
(PLAS) admission scheduling policy (`"autellix"`) to vLLM's v1 scheduler. The
`simtool` discrete-event simulator drives this real scheduling-policy code with
simulated time, so the patch is a hard prerequisite for using the tool against a
real vLLM install.

## Target commit

The patch targets this exact upstream commit (do not apply it to a different
vLLM version without re-checking):

```
fecae12cd7deb969dcbba37fda9d2d234697a944   # vLLM 0.11.2.dev375
```

## What it changes

Exactly three files, and nothing else:

| File | Change | Contents |
|------|--------|----------|
| `vllm/config/scheduler.py` | modified | policy literal + `AutellixPolicyConfig` |
| `vllm/v1/core/sched/request_queue.py` | modified | `SchedulingPolicy.AUTELLIX` + queue factory wiring |
| `vllm/v1/core/sched/autellix_policy.py` | new file | `ProgramState`, `AutellixCallState`, `AutellixRequestQueue` |

## How to apply

Against a fresh checkout of the target commit:

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout fecae12cd7deb969dcbba37fda9d2d234697a944
git apply /path/to/patches/0001-autellix-plas-scheduler.patch
# or: patch -p1 < /path/to/patches/0001-autellix-plas-scheduler.patch
```

Then install that patched checkout into the environment where you run `simtool`
(e.g. `pip install -e .` from the vLLM root), so
`import vllm.v1.core.sched.autellix_policy` resolves.

## Scope note

This patch adds the scheduling-policy *queue* classes that `simtool` drives
directly through `simtool.policy_adapter`. It does **not** wire the policy into
the live engine request loop in `vllm/v1/core/sched/scheduler.py`; a full
in-engine deployment of the policy would additionally need changes to that file,
which are deliberately out of scope here (the simulator never goes through the
live scheduler loop).
