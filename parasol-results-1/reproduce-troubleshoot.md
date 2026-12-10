# DSMLP / PARASOL Reproducibility & Troubleshooting Log

This document records the exact UCSD PARASOL (DSMLP) setup, container/GPU compatibility matrix, code patches, and verification checks established during the Fall 2026 `LIGN167_FA26_001` run so any teammate can reproduce or scale the pipeline cleanly.

## 1. Environment & GPU Compatibility Matrix

Hitting the right **container image + GPU class** pairing was the single biggest blocker. Use this table before launching a pod:

| Launch Script / Session | PyTorch + CUDA | Transformers | Supported GPU CCs | Works With | Failure Mode if Mismatched |
|---|---|---|---|---|---|
| `launch-sp26-cuda128.sh` + **`-l gpu-class=medium`** (**RECOMMENDED**) | `2.11.0+cu128` | `5.8.1` | `sm_75`–`sm_120` (Turing → Blackwell) | All `medium` GPUs (A30, A5000, Titan RTX, H100 MIG, RTX PRO 6000 Blackwell) | Fails on `gpu-class=small` if scheduled on GTX 1080 Ti (`sm_61`: `cudaErrorNoKernelImageForDevice`) |
| Datahub `dsmlp-jupyter-<user>` (`kubesh`) | `2.2.1+cu121` | `4.46.3` | `sm_50`–`sm_90` | GTX 1080 Ti (`sm_61`) | Auto-culled (`exit code 137`) by JupyterHub idle timeout because `kubesh` doesn't count as browser activity |
| `launch-scipy-ml.sh` + `-l gpu-class=medium` | `2.2.1+cu121` | ~4.41–4.44 | `sm_50`–`sm_90` | Avoid for this repo | Crashes on Blackwell `sm_120` (`signal: killed`) |
| `launch-scipy-ml.sh` + `-l gpu-class=small` | `2.2.1+cu121` | ~4.41–4.44 | `sm_50`–`sm_90` | Stage 6 only (no Qwen pruned decode) | Crashes in Stage 7/8 (`IndexKernel.cu:92 index out of bounds`) when decoding pruned cache with original `position_ids` |

**Note on UCSD login banner typo:** The DSMLP login banner says `launch-sp26-cu128.sh`, which returns `command not found`. The actual binary is `/opt/launch-sh/bin/launch-sp26-cuda128.sh`.

## 2. Winning Quick-Start Commands (Copy-Paste)

### Step 1: Connect and launch a `medium` CUDA 12.8 pod

```bash
ssh <YOUR_UCSD_USERNAME>@dsmlp-login.ucsd.edu
```

On `dsmlp-login`:

```bash
# Check no stale Datahub pod is holding your 1-GPU quota
kubectl get pods

# Launch interactive medium GPU pod (20-24 GB VRAM, PyTorch 2.11 + Transformers 5.8.1)
REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt launch-sp26-cuda128.sh \
  -W LIGN167_FA26_001 -c 4 -m 16 -g 1 -l gpu-class=medium -s
```

*(Why `REQUESTS_CA_BUNDLE=...`? UCSD's `workspace` and `launch-*.sh` tools hit an `SSL: CERTIFICATE_VERIFY_FAILED` error against `awsed.ucsd.edu` unless pointed to Debian's system CA bundle `/etc/ssl/certs/ca-certificates.crt`.)*

### Step 2: Activate the saved CUDA 12.8 virtual environment

Inside the pod (`~/private/LinguPingu-Final-Project/.venv-cu128` is already built with `--system-site-packages` + `scikit-learn`, `scipy`, `matplotlib`):

```bash
cd ~/private/LinguPingu-Final-Project
source .venv-cu128/bin/activate
export USE_TF=0
export LINGUPINGU_DTYPE=float32
set -o pipefail
```

*(When finished, always run `exit` from the pod so it does not keep spending GPU Service Units while idle.)*

## 3. Code Patches Applied on DSMLP

All patches live in `~/private/LinguPingu-Final-Project` (with `.before-*` backups and `logs/dsmlp_setup.patch`):

| File | Issue Found | Fix Applied |
|---|---|---|
| `scripts/common.py` (`load_generator`) | Transformers 4.46.3 rejected `dtype=dtype` (`TypeError: unexpected keyword argument 'dtype'`) | Changed to `torch_dtype=dtype` (works in both 4.46.3 and 5.8.1; emits a harmless deprecation warning in 5.8.1) |
| `scripts/common.py` (`prune_cache`, `cache_bytes`) | Transformers 4.46.3 returned tuple/legacy `DynamicCache` without `.layers` (`AttributeError: 'tuple' object has no attribute 'layers'`) | Added `_cache_pairs(cache)` helper supporting `.layers` (5.x), `.key_cache/.value_cache` (4.46), and raw tuples |
| `scripts/common.py` (`prefill`) | `logits_to_keep` (5.x) vs. `num_logits_to_keep` (4.46) vs. neither (4.41) | Inspected `inspect.signature(model.forward).parameters` dynamically to pass whichever kwarg is supported |
| `scripts/03_loo_labels.py` (`answer_nll`) | Silently ignored `logits_to_keep=A+1` in Transformers 4.46.3, causing `logits[:, :A]` to score the **first A tokens of the prompt** instead of the answer—skipping 100% of examples | Passed `num_logits_to_keep` / `logits_to_keep` dynamically and sliced `logits[:, -(A + 1):-1]` so answer positions are always aligned regardless of Transformers version |
| `scripts/common.py` (`INSTRUCTION`) | Original prompt (`...a few words, or yes/no...`) caused Qwen2.5-0.5B to output `"Yes"` on non-yes/no questions (0% EM on 4-example dev check) | Updated to: `"Answer the question using the provided context. Return only the requested name, entity, or short phrase. Use yes or no only when the question asks a yes-or-no question. Do not explain or repeat the question."` (raised 4-ex dev full-cache EM `0% → 25%`, F1 `8.3% → 30.6%`) |

**Important experimental note:** Because `INSTRUCTION` changed on DSMLP, keep DSMLP results separate from Run A (local Mac original-prompt results) when reporting in the paper.

## 4. Verification Checks Passed

1. **Keep-all cache decoding equivalence:** Compared custom `prefill → prune_cache(all) → decode` against `model.generate(do_sample=False)`. Initial 1/4 mismatch on `"Tata Movus"` was traced to Qwen's default `GenerationConfig` having `repetition_penalty=1.1`. Setting `repetition_penalty=1.0` produced **4/4 exact token-for-token matches**, verifying that the custom cache pruner and decoder preserve standard greedy decoding.
2. **Span partition invariant (Stage 1):** Asserted `len(pinned) + sum(len(spans)) == prompt_len` and non-empty sentence spans across the 60/12/12 split (`mean=40.9` sentences/example, `mean=1,697.3` tokens/prompt).
3. **Stage 3 skip diagnosis:** 5/60 train and 1/12 dev examples were filtered by `base_nll > 15.0` or `std(delta) < 1e-3`. Note that `base_nll` is summed over answer tokens, so multi-word answers hit the `15.0` cap more easily than short answers.

## 5. Persistent Artifacts Saved on DSMLP

All outputs from the 60/12/12 run are stored under `/home/hande/private/LinguPingu-Final-Project/`:

- `data/processed/{train,dev,test}.jsonl` (60 / 12 / 12, `seed=0`)
- `data/loo_labels/{train,dev}.jsonl` (55 train / 11 dev labeled)
- `checkpoints/sup/seed0.pt` and `checkpoints/loo/seed0.pt`
- `results/main_sweep.jsonl`, `results/profile.json`, `results/scorer_intrinsic.json`, `results/summary.md`, `results/figures/accuracy_vs_budget.png`
- `logs/` (all stage logs + `dsmlp_setup.patch` + `dsmlp_environment.txt`)
- `smoke_backups/20261209-192458/` (archived initial 12/4/4 smoke run)