# DSMLP Run Summary

## What Done
- got the whole 9 stage pipeline running on ucsd dsmlp with launch-sp26-cuda128.sh on gpu-class=medium and a .venv-cu128 venv (pytorch 2.11.0+cu128, transformers 5.8.1)
- ran a size matched run with Qwen2.5-0.5B-Instruct (float32, max_new=32) on 60 train / 12 dev / 12 test hotpotqa questions (60 train for SUP, 55 labeled for LOO)
- checked evidence retention, qa scores (F1/EM), kv cache memory, and gpu latency across all the baselines and learned scorers

## Main Results
- LOO teacher signal actually works: dropping gold sentences hurt qwen way more than non-gold ones, top delta sentence was gold 69.1% of the time on train (63.6% on dev)
- LOO scales nicely with more data: going from 12 train examples on mac to 55 on dsmlp jumped stage 6 recall@gold from 0.04 to 0.45 and 30% budget gold retention from 36% to 69% (84% at 50% budget)
- learned scorers crush attention baselines on retention: at 30% budget LOO (69%) and SUP (70%) kept like 5x more gold sentences than H2O (14%) and SnapKV (12%), which did worse than random (28%)
- big memory savings for almost no extra time: pruning to 30% cut kv cache memory by ~66% (43.2 MB down to 14.6 MB), and tiny bert scoring only took 11-12 ms on gpu (faster than SnapKV at 16.2 ms)
- generator is the bottleneck for F1: even oracle keeping 100% of gold sentences topped out at 0.18 F1 and got 11/12 wrong here, so Qwen2.5-0.5B is holding back accuracy not the pruner

## Next to do
- scale up to a bigger shared train and test split (like 200-500 train, 100+ test) so the numbers and confidence intervals are way tighter