# HotpotQA

| Section | Details |
| --- | --- |
| Title | HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering |
| Date | Oct/Nov 2018 |
| Authors | Ellen Riloff, David Chiang, Julia Hockenmaier, Jun’ichi Tsujii |
| Citation | Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. 2018. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 2369–2380, Brussels, Belgium. Association for Computational Linguistics. |
| URL | https://aclanthology.org/D18-1259/ |
| Best Parts About Abstract | "dataset with 113k Wikipedia-based question-answer pairs with...[1)questions needing finding and reasoning instead of supporting docs]...[2) diverse questions non-constrained to pre-existing knowledge bases]...[3) strong supervision, human level intervention]...[4) factoid(fake news) validation to test ability to extract relvant fax]" |

# Longformer

| Section | Details |
| --- | --- |
| Title | Longformer: The Long-Document Transformer |
| Date | Dec 2020 |
| Authors | Iz Beltagy, Matthew E. Peters, Arman Cohan |
| Citation | Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The Long-Document Transformer. ArXiv. https://arxiv.org/abs/2004.05150 |
| URL | https://arxiv.org/abs/2004.05150 |
| Best Parts About Abstract | "Transformer-based models are unable to process long sequences due to their self-attention operation...[1) quadratic scaling bottleneck with sequence length]...[2) introduces a drop-in attention pattern combining local windowed attention + task-motivated global attention that scales linearly]...[3) handles documents of thousands of tokens via continued pretraining, outperforming RoBERTa on long-document tasks] |

# H2O

| Section | Details |
| --- | --- |
| Title | H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models |
| Date | Dec 2023 |
| Authors | Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen, Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian, Christopher Ré, Clark Barrett, Zhangyang Wang, Beidi Chen |
| Citation | Zhang, Zhenyu, et al. “H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.” Advances in Neural Information Processing Systems, NeurIPS, 15 Dec. 2023, papers.nips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html. |
| URL | https://papers.nips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html |
| Best Parts About Abstract | "Heavy Hitter Oracle (H2O), a KV cache eviction policy that dynamically retains a balance of recent and H2 tokens" ... [1) small subset of "heavy-hitter" tokens accounts for almost all attention mass] ... [2) "We formulate the KV cache eviction as a dynamic submodular problem and prove (under mild assumptions) a theoretical guarantee"] ... [3) with 20% heavy hitters, "improves the throughput over... DeepSpeed Zero-Inference, Hugging Face Accelerate, and FlexGen by up to 29×, 29×, and 3×" and "reduce the latency by up to 1.9×"] |

# StreamingLLM

| Section | Details |
| --- | --- |
| Title | Efficient Streaming Language Models with Attention Sinks |
| Date | Apr 2024 |
| Authors | Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis |
| Citation | Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). Efficient Streaming Language Models with Attention Sinks. ArXiv. https://arxiv.org/abs/2309.17453 |
| URL | https://arxiv.org/abs/2309.17453 |
| Best Parts About Abstract | [1) uncovers the "attention sink" phenomenon: initial tokens absorb disproportionate attention mass regardless of semantic relevance due to softmax normalization] ... [2) keeping initial sink tokens + sliding-window KV states lets LLMs generalize to infinite sequence lengths (tested up to 4M tokens) without fine-tuning] ... [3) "In streaming settings, StreamingLLM outperforms the sliding window recomputation baseline by up to 22.2x speedup"] |

# RECOMP

| Section | Details |
| --- | --- |
| Title | RECOMP: Improving Retrieval-Augmented LMs with Context Compression and Selective Augmentation |
| Date | May 2024 |
| Authors | Fangyuan Xu, Weijia Shi, Eunsol Choi |
| Citation | Xu, Fangyuan, et al. “RECOMP: Improving Retrieval-Augmented LMs with Context Compression and Selective Augmentation.” OpenReview, 15 Mar. 2024, openreview.net/forum?id=mlJLVigNHp. |
| URL | https://openreview.net/forum?id=mlJLVigNHp |
| Best Parts About Abstract | "We propose compressing the retrieved documents into..." [1) concise summaries via extractive (sentence-selecting) and abstractive compressors before prepending to the LM] ... [2) selective augmentation outputs an empty summary when retrieved docs aren't helpful] ... [3) compresses context down to ~6% of original tokens with minimal drop, and "compressors trained for one LM can transfer to other LMs"] |

# LongLLMLingua

| Section | Details |
| --- | --- |
| Title | LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression |
| Date | Aug 2024 |
| Authors | Huiqiang Jiang, Qianhui Wu, Xufang Luo, Dongsheng Li, Chin-Yew Lin, Yuqing Yang, Lili Qiu |
| Citation | Huiqiang Jiang, Qianhui Wu, Xufang Luo, Dongsheng Li, Chin-Yew Lin, Yuqing Yang, and Lili Qiu. 2024. LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1658–1677, Bangkok, Thailand. Association for Computational Linguistics. |
| URL | https://aclanthology.org/2024.acl-long.91/ |
| Best Parts About Abstract | "In long context scenarios, large language models (LLMs) face three main challenges: higher computational cost, performance reduction, and position bias." ... [1) question-aware, coarse-to-fine prompt compression using a small LM to raise key-info density] ... [2) mitigates "lost in the middle" position bias while slashing input tokens and end-to-end inference latency] |