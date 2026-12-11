# DSMLP / PARASOL Reproducibility & Troubleshooting Log (Updated for 500/60/300)

This document records the exact UCSD PARASOL (DSMLP) setup, background-pod workflow (`-b -S` + `nohup`), `bfloat16` settings, and troubleshooting lessons from completing the full **500 train / 60 dev / 300 test** run in `LIGN167_FA26_001`.

## 1. Environment & GPU Compatibility Matrix

| Launch Script / Session | PyTorch + CUDA | Transformers | Supported GPU CCs | Works With | Failure Mode if Mismatched |
|---|---|---|---|---|---|
| `launch-sp26-cuda128.sh` + **`-l gpu-class=medium` + `-b -S`** (**RECOMMENDED**) | `2.11.0+cu128` | `5.8.1` | `sm_75`–`sm_120` (Turing → Blackwell) | All `medium` GPUs + survives SSH drops | Fails on `gpu-class=small` if scheduled on GTX 1080 Ti (`sm_61`) |
| `launch-sp26-cuda128.sh` + `-s` (interactive) | `2.11.0+cu128` | `5.8.1` | `sm_75`–`sm_120` | Short tests only | **Deletes pod immediately** on SSH reset, Wi-Fi blip, or laptop sleep |
| Datahub `dsmlp-jupyter-<user>` (`kubesh`) | `2.2.1+cu121` | `4.46.3` | `sm_50`–`sm_90` | GTX 1080 Ti (`sm_61`) | Auto-culled (`exit code 137`) by JupyterHub idle timeout |
| `launch-scipy-ml.sh` | `2.2.1+cu121` | ~4.41–4.44 | `sm_50`–`sm_90` | Avoid for this repo | Crashes on Blackwell (`sm_120`) or Stage 7 pruned decode (`IndexKernel.cu:92`) |

**Note on UCSD login banner typo:** The DSMLP login banner says `launch-sp26-cu128.sh`, which returns `command not found`. Use `/opt/launch-sh/bin/launch-sp26-cuda128.sh`.

## 2. Winning Background-Pod Workflow (Survives SSH Drops)

### Step 1: SSH from local terminal (Windows PowerShell / Mac)
```powershell
ssh <YOUR_UCSD_USERNAME>@dsmlp-login.ucsd.edu
```
*(Do not include `< >` brackets around your username.)*

### Step 2: Launch a persistent background `medium` GPU pod (`-b -S`)
On `dsmlp-login`:
```bash
REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt launch-sp26-cuda128.sh \
  -W LIGN167_FA26_001 -c 4 -m 32 -g 1 -l gpu-class=medium -b -S
```
Wait ~10 seconds until `STATUS` is `Running`, then attach:
```bash
kubectl get pods
kubesh <pod-name>
```

### Step 3: First-time venv setup (inside pod, only needed once)
```bash
cd ~/private/LinguPingu-Final-Project
python -m venv --system-site-packages .venv-cu128
source .venv-cu128/bin/activate
pip install --quiet scikit-learn scipy matplotlib
```

### Step 4: Run the 500/60/300 pipeline in the background (`nohup` + `bfloat16`)
```bash
cd ~/private/LinguPingu-Final-Project

cat << 'EOF' > run_500.sh
#!/usr/bin/env bash
set -euo pipefail
source .venv-cu128/bin/activate
export USE_TF=0
export LINGUPINGU_DTYPE=bfloat16

mkdir -p data/processed data/loo_labels checkpoints results logs

python -u scripts/01_prepare_data.py --n-train 500 --n-dev 60 --n-test 300 --seed 0 2>&1 | tee logs/01_prepare_data_500.log
python -u scripts/02_full_cache_run.py --split dev --n 20 --max-new 32 2>&1 | tee logs/02_full_cache_500.log
python -u scripts/03_loo_labels.py --n-train 500 --n-dev 60 --chunk 2 2>&1 | tee -a logs/03_loo_labels_500.log
python -u scripts/04_train_sup.py --epochs 3 --bs 32 --seed 0 2>&1 | tee logs/04_train_sup_500.log
python -u scripts/05_train_loo.py --epochs 8 --ex-per-step 4 --temp 2.0 --seed 0 2>&1 | tee logs/05_train_loo_500.log
python -u scripts/06_check_scorers.py --split test 2>&1 | tee logs/06_check_scorers_500.log
python -u scripts/07_main_sweep.py --n-test 300 --max-new 32 --seed 0 2>&1 | tee logs/07_main_sweep_500.log
python -u scripts/08_profile_cost.py --n 16 --warmup 2 --max-new 32 2>&1 | tee logs/08_profile_cost_500.log
python -u scripts/09_analyze.py 2>&1 | tee logs/09_analyze_500.log
echo "=== ALL STAGES DONE ==="
EOF

chmod +x run_500.sh
nohup ./run_500.sh > logs/run_500_master.log 2>&1 &
```

### Step 5: Monitor & clean up
- Peek at progress anytime (even after closing your laptop):
  ```bash
  kubesh <pod-name>
  tail -n 30 ~/private/LinguPingu-Final-Project/logs/run_500_master.log
  ```
- Check GPU utilization inside the pod: `nvidia-smi`
- Once you see `=== ALL STAGES DONE ===`, delete the GPU pod from `dsmlp-login`:
  ```bash
  kubectl delete pod <pod-name>
  ```
- To read or push files later without spending GPU quota, launch a **free CPU-only pod** (`-g 0`):
  ```bash
  REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt launch-sp26-cuda128.sh -W LIGN167_FA26_001 -c 2 -m 4 -g 0 -s
  ```
  *(Note: `~/private` is only mounted inside pods, not directly on `dsmlp-login`.)*

## 3. Key Troubleshooting Lessons Learned

1. **Why `-s` pods kept getting deleted (`Normal Killing`):** Interactive `-s` pods are tied to the SSH session; any connection reset immediately triggers `kubectl delete pod`. Switching to `-b -S` + `nohup` kept `hande-2902517` alive through the entire ~50-minute run even when idle `kubesh` views timed out.
2. **Why `bfloat16` + `--chunk 2` + `-m 32`:** On `medium` GPUs, `bfloat16` cuts KV-cache and activation memory in half, runs ~2× faster than `float32` (Stage 3 ran at ~3.8s/example; Stage 7 finished 300 test questions in ~22 minutes), and avoids `float16` NaN overflows.
3. **Resumability:** Both `03_loo_labels.py` and `07_main_sweep.py` append each finished example to `.jsonl` and automatically skip completed IDs on restart. Always archive old `data/loo_labels`, `checkpoints`, and `results` before starting a new split so old rows aren't mixed in.
4. **PowerShell vs. `dsmlp-login`:** Always check that the prompt says `<user>@dsmlp-login:~$` (not `PS C:\Users\...>`) before pasting Linux `REQUESTS_CA_BUNDLE=...` commands.
