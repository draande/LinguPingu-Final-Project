# Literature Positioning & Draft 1 Section 1 Fill-Ins

This document organizes all 13 papers from `og-goats.md` and `new-kids-in-town.md`, maps how each relates to **LinguPingu** (external query-conditioned sentence-level KV-cache pruning on a frozen LLM), and provides ready-to-paste text for the three `[NEED MORE EXPLANATION AND LIT SEARCH HERE + CITATIONS]` placeholders in `draft-1.md`.

## 1. Comparative Literature Map

| Paper | Date | Category | Unit | Query-Aware? | Uses Target LLM Internals? | Core Mechanism & Contrast With Our Work |
|---|---|---|---|---|---|---|
| [HotpotQA](https://aclanthology.org/D18-1259/) (Yang et al.) | Oct 2018 | Benchmark | Sentence | — | — | 113k Wikipedia multi-hop QA pairs with sentence-level supporting-fact supervision; defines our task and `SUP` ground-truth labels. |
| [Longformer](https://arxiv.org/abs/2004.05150) (Beltagy et al.) | Dec 2020 | Architecture | Token | No | Modified attention + pretraining | Replaces quadratic self-attention with local windowed + task-motivated global attention; requires architectural changes and continued pretraining, unlike our frozen-LLM post-prefill pruning. |
| [H2O](https://papers.nips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html) (Zhang et al.) | Dec 2023 | Attention eviction | Token | Implicitly (via decode attn) | Yes (attention weights) | Formulates KV eviction as dynamic submodular selection balancing "heavy-hitter" tokens and recent tokens; up to 29× throughput / 1.9× latency gains at 20% heavy hitters, but token-level attention can drop low-attention bridge sentences. |
| [StreamingLLM](https://arxiv.org/abs/2309.17453) (Xiao et al.) | Apr 2024 | Attention eviction | Token | No | No (fixed positions) | Identifies "attention sinks" (initial tokens absorbing softmax mass) and keeps sink + sliding-window tokens for 4M-token streaming (up to 22.2× speedup), but discards middle-context facts needed for QA. |
| [SnapKV](https://arxiv.org/abs/2404.14469) (Li et al.) | Apr 2024 | Attention eviction | Token (clustered) | Yes (observation window) | Yes (per-head prefill attn) | Pools attention from a trailing observation window (the question/instruction) to select key KV clusters once after prefill (scales to 380K tokens on one A100); defines our one-shot post-prefill regime, though still driven by raw attention. |
| [RECOMP](https://openreview.net/forum?id=mlJLVigNHp) (Xu et al.) | May 2024 | Prompt compression | Sentence / summary | Yes | No (external compressor) | Compresses retrieved documents to ~6% of tokens via extractive sentence selection or abstractive summaries before feeding the LM (transfers across LMs). Operates pre-prefill on text rather than post-prefill on KV cache. |
| [Quest](https://arxiv.org/abs/2406.10774) (Tang et al.) | Jun 2024 | Query-aware sparsity | Page | Yes (per decode step) | Yes (min/max keys) | Tracks min/max key values per KV page and dynamically loads top-scoring pages per decode step; avoids permanent eviction errors, but keeps the full KV cache in memory rather than freeing memory. |
| [LongLLMLingua](https://aclanthology.org/2024.acl-long.91/) (Jiang et al.) | Aug 2024 | Prompt compression | Coarse-to-fine tokens | Yes | No (small external LM) | Uses a small external LM for question-aware prompt compression to raise key-info density and mitigate "lost in the middle" bias. Closest in using an external small LM, but compresses input text pre-prefill instead of evicting KV cache. |
| [ChunkKV](https://arxiv.org/abs/2502.00299) (Liu et al.) | Feb 2025 | Semantic KV eviction | Semantic chunk | Task-dependent | Yes | Shows token-level eviction breaks local linguistic continuity; retains/evicts contiguous semantic chunks as atomic units. Motivates our atomic multi-token unit design. |
| [TokenButler](https://arxiv.org/abs/2503.07518) (Akhauri et al.) | Mar 2025 | Learned KV predictor | Token | Yes (via activations) | Yes (hidden states / keys) | Trains a lightweight predictor on the target LLM's internal activations and KV keys to forecast per-token importance under a fixed budget; approaches oracle sparsity but stays coupled to the target LLM's internals. |
| [SentenceKV](https://arxiv.org/abs/2504.00970) (Zhu et al.) | Apr 2025 | Semantic KV eviction | Sentence | Yes | Yes (aggregated K/Q) | Treats complete sentences as semantic caching units across prefill and decode by aggregating internal LLM key/query representations. Shares our sentence-level unit, but uses internal K/Q aggregation rather than an external supervised/LOO encoder. |
| [KVzip](https://arxiv.org/abs/2505.23416) (Kim et al.) | May 2025 | Reconstruction importance | KV pair | Query-agnostic | Yes (context reconstruction) | Scores KV importance by how much each entry is needed to reconstruct the original context (tested on Qwen2.5 and Llama-3.1 up to 170K tokens); beats raw attention heuristics at high compute cost. Parallels our offline ablation-based importance idea (`LOO`). |
| [KVzap](https://arxiv.org/abs/2601.07891) (Jégou & Jeblick) | Jan 2026 | Distilled KV pruning | KV pair | Query-agnostic | Yes (hidden states) | Trains fast linear/MLP surrogates on LLM hidden states to approximate KVzip scores and prunes below a fixed score threshold rather than rigid top-k. Closest conceptual parallel to our `LOO` distillation + planned score-threshold ($\tau$) pruning. |

## 2. Where LinguPingu Sits in the Literature

Our project occupies a specific, under-explored intersection of four threads:

1. **Sentence-level semantic units** (like ChunkKV and SentenceKV) instead of isolated tokens (H2O, SnapKV), preventing fragmented facts—and directly matching HotpotQA's supporting-fact granularity.
2. **External text-level scorer** (like RECOMP and LongLLMLingua) rather than probing internal LLM hidden states or attention weights (TokenButler, KVzap, SnapKV), so the scorer requires zero access to `output_attentions=True` (compatible with FlashAttention) and leaves the generator frozen.
3. **Post-prefill KV-cache eviction** (the SnapKV regime), isolating cache compression from prefill prompt rewriting while preserving original RoPE position IDs.
4. **Direct comparison of free human supervision (`SUP`) vs. model-specific ablation distillation (`LOO`)**, testing the same core premise as KVzip → KVzap (distilling expensive ablation/reconstruction importance into a fast predictor) against free dataset labels.

## 3. Ready-to-Paste Fill-Ins for `draft-1.md` (Section 1)

Replace the third paragraph of Section 1 in `draft-1.md` (the one with the three `[NEED MORE EXPLANATION AND LIT SEARCH HERE + CITATIONS]` markers) with the three concise paragraphs below:

### Fill-In 1: Attention-Based Eviction (SnapKV, H2O, StreamingLLM, Quest)

> Attention-based KV-cache eviction methods decide what to keep from the large model's own attention weights, which are a by-product of reading rather than an explicit judgement of what answers the question. **StreamingLLM** (Xiao et al., 2024) retains initial "attention sink" tokens plus a recent sliding window to stabilize infinite-length generation, but drops middle-context facts required for question answering. **H2O** (Zhang et al., 2023) balances recent tokens with "heavy-hitter" tokens that accumulate high attention mass, while **SnapKV** (Li et al., 2024) pools attention from a trailing observation window—the question and instruction—to select clustered KV positions once after prefill. **Quest** (Tang et al., 2024) avoids permanent eviction by tracking min/max keys per page and dynamically loading query-relevant pages during decoding, trading memory savings for recall. Because isolated token eviction can fragment linguistic context, **ChunkKV** (Liu et al., 2025) and **SentenceKV** (Zhu et al., 2025) group KV entries into semantic chunks or complete sentences—a unit choice we adopt directly.

### Fill-In 2: Learned & Distillation-Based Pruning (TokenButler, KVzip, KVzap)

> A second line of work learns importance predictors rather than relying on raw attention heuristics. **TokenButler** (Akhauri et al., 2025) trains a lightweight predictor on the target LLM's internal activations and keys to forecast per-token importance under a fixed budget. **KVzip** (Kim et al., 2025) shows that ablation/reconstruction-style importance—measuring how much each KV entry is needed to reconstruct the context—outperforms raw attention on models including Qwen2.5, though at high compute cost; **KVzap** (Jégou & Jeblick, 2026) distills those expensive scores into fast linear/MLP surrogates on the LLM's hidden states and prunes entries below a score threshold. Our **LOO** scorer applies the same distillation principle to question-conditioned answer likelihood, while our **SUP** scorer tests whether free supporting-fact labels from **HotpotQA** (Yang et al., 2018) match or beat model-specific ablation labels—using an external encoder over whole sentences rather than internal LLM states.

### Fill-In 3: Architectural & Pre-Prefill Alternatives (Longformer, RECOMP, LongLLMLingua)

> Other long-context approaches modify either the model architecture or the input text before reading. **Longformer** (Beltagy et al., 2020) replaces quadratic self-attention with local windowed plus task-motivated global attention, scaling linearly but requiring architectural changes and continued pretraining. Prompt-compression methods such as **RECOMP** (Xu et al., 2024) and **LongLLMLingua** (Jiang et al., 2024) use a small external model to select sentences or prune tokens before the LLM reads the prompt, cutting both prefill cost and position bias. Our work keeps the external small-model idea but applies it post-prefill to the KV cache of a frozen off-the-shelf LLM, allowing direct comparison against KV-eviction baselines (SnapKV, H2O) under identical cache budgets.

## 4. Verified Citation List (from `og-goats.md` & `new-kids-in-town.md`)

1. Beltagy, I., Peters, M. E., & Cohan, A. (2020). *Longformer: The Long-Document Transformer*. arXiv:2004.05150.
2. Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W., Salakhutdinov, R., & Manning, C. D. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*. EMNLP 2018, 2369–2380.
3. Zhang, Z., et al. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*. NeurIPS 2023.
4. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023/2024). *Efficient Streaming Language Models with Attention Sinks*. arXiv:2309.17453.
5. Xu, F., Shi, W., & Choi, E. (2024). *RECOMP: Improving Retrieval-Augmented LMs with Context Compression and Selective Augmentation*. OpenReview (`mlJLVigNHp`).
6. Li, Y., et al. (2024). *SnapKV: LLM Knows What You Are Looking for Before Generation*. arXiv:2404.14469.
7. Tang, J., et al. (2024). *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*. arXiv:2406.10774.
8. Jiang, H., et al. (2024). *LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression*. ACL 2024, 1658–1677.
9. Liu, X., et al. (2025). *ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context LLM Inference*. arXiv:2502.00299.
10. Akhauri, Y., et al. (2025). *TokenButler: Token Importance Is Predictable*. arXiv:2503.07518.
11. Zhu, Y., Falahati, A., Yang, D. H., & Amiri, M. M. (2025). *SentenceKV: Efficient LLM Inference via Sentence-Level Semantic KV Caching*. arXiv:2504.00970 (COLM 2025).
12. Kim, J.-H., et al. (2025). *KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction*. arXiv:2505.23416 (NeurIPS 2025).
13. Jégou, S., & Jeblick, M. (2026). *KVzap: Fast, Adaptive, and Faithful KV Cache Pruning*. arXiv:2601.07891.