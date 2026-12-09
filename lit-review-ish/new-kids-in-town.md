# SnapKV

| Section | Details |
| --- | --- |
| Title | SnapKV: LLM Knows What You are Looking for Before Generation |
| Date | Apr 2024 |
| Authors | Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, Deming Chen |
| Citation | Li, Yuhong, et al. “SnapKV: LLM Knows What You Are Looking for Before Generation.” arXiv, 22 Apr. 2024, arxiv.org/abs/2404.14469. |
| URL | https://arxiv.org/abs/2404.14469 |
| Best Parts About Abstract | [1) each attention head consistently attends to specific prompt features during generation] ... [2) pools attention weights from a trailing observation window (the prompt's question/instruction) to cluster and select key KV positions once after prefill] ... [3) scales up to 380K tokens on a single A100 with negligible Needle-in-a-Haystack degradation] |

# Quest

| Section | Details |
| --- | --- |
| Title | Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference |
| Date | Jun 2024 |
| Authors | Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han |
| Citation | Tang, Jiaming, et al. “Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference.” arXiv, 16 Jun. 2024, arxiv.org/abs/2406.10774. |
| URL | https://arxiv.org/abs/2406.10774 |
| Best Parts About Abstract | [1) token criticality is inherently query-dependent, so static eviction risks permanently dropping needed facts] ... [2) groups KV cache into pages, tracks min/max key values per page, and dynamically loads only top-scoring pages per decode step] ... [3) accelerates self-attention while keeping full KV cache in memory, contrasting with permanent memory-freeing eviction] |

# ChunkKV

| Section | Details |
| --- | --- |
| Title | ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context LLM Inference |
| Date | Feb 2025 |
| Authors | Xiang Liu, et al. |
| Citation | Liu, Xiang, et al. “ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context LLM Inference.” arXiv, 1 Feb. 2025, arxiv.org/abs/2502.00299. |
| URL | https://arxiv.org/abs/2502.00299 |
| Best Parts About Abstract | [1) evicting isolated tokens breaks local linguistic and semantic continuity inside the KV cache] ... [2) groups tokens into contiguous semantic chunks as the atomic unit of retention and eviction] ... [3) preserves contextual coherence and outperforms token-level eviction baselines on long-context benchmarks] |

# TokenButler

| Section | Details |
| --- | --- |
| Title | TokenButler: Token Importance is Predictable |
| Date | Mar 2025 |
| Authors | Yash Akhauri, Ahmed F. AbouElhamayed, Yifei Gao, Chi-Chih Chang, Nilesh Jain, Mohamed S. Abdelfattah |
| Citation | Akhauri, Yash, et al. “TokenButler: Token Importance Is Predictable.” arXiv, 10 Mar. 2025, arxiv.org/abs/2503.07518. |
| URL | https://arxiv.org/abs/2503.07518 |
| Best Parts About Abstract | [1) trains a lightweight predictor on the target LLM's internal activations and KV keys to forecast per-token importance] ... [2) enables dynamic token selection under a fixed memory budget without relying on raw attention heuristics] ... [3) approaches oracle-level KV-sparsity accuracy while remaining tied to the target model's internal representations] |

# SentenceKV

| Section | Details |
| --- | --- |
| Title | SentenceKV: Efficient LLM Inference via Sentence-Level Semantic KV Caching |
| Date | Apr 2025 |
| Authors | Yuxuan Zhu, Ali Falahati, David H. Yang, Mohammad Mohammadi Amiri |
| Citation | Zhu, Yuxuan, et al. “SentenceKV: Efficient LLM Inference via Sentence-Level Semantic KV Caching.” arXiv, 1 Apr. 2025, arxiv.org/abs/2504.00970. |
| URL | https://arxiv.org/abs/2504.00970 |
| Best Parts About Abstract | [1) treats complete sentences as semantic caching units rather than individual tokens across prefill and decode] ... [2) aggregates internal LLM key/query representations at the sentence level to preserve contextual meaning] ... [3) cuts memory overhead while maintaining long-context generation quality (published at COLM 2025)] |

# KVzip

| Section | Details |
| --- | --- |
| Title | KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction |
| Date | May 2025 |
| Authors | Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, Hyun Oh Song |
| Citation | Kim, Jang-Hyun, et al. “KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction.” arXiv, 29 May 2025, arxiv.org/abs/2505.23416. |
| URL | https://arxiv.org/abs/2505.23416 |
| Best Parts About Abstract | [1) measures KV-pair importance via context reconstruction—how much each entry is needed to reconstruct the original context] ... [2) tested on models including Qwen2.5 and Llama-3.1 up to 170K tokens, outperforming query-aware attention heuristics in multi-query settings] ... [3) shows ablation/reconstruction-style importance beats raw attention, though at high compute cost (NeurIPS 2025)] |

# KVzap

| Section | Details |
| --- | --- |
| Title | KVzap: Fast, Adaptive, and Faithful KV Cache Pruning |
| Date | Jan 2026 |
| Authors | Simon Jégou, Maximilian Jeblick |
| Citation | Jégou, Simon, and Maximilian Jeblick. “KVzap: Fast, Adaptive, and Faithful KV Cache Pruning.” arXiv, 12 Jan. 2026, arxiv.org/abs/2601.07891. |
| URL | https://arxiv.org/abs/2601.07891 |
| Best Parts About Abstract | [1) trains fast linear/MLP surrogate models directly on the LLM's hidden states to approximate expensive KVzip-style importance scores] ... [2) prunes any KV pair below a fixed score threshold rather than a rigid top-k budget] ... [3) achieves adaptive, faithful compression at a fraction of full reconstruction cost—directly paralleling LOO distillation and threshold-based pruning] |