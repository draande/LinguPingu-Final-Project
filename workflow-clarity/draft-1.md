# Draft 1 Content : Query-conditioned sentence scoring for KV-cache pruning

---

## 1. Rationale

 A large language model answering a question about a long text keeps a cache of the keys and values for every token it has read. The cache grows with the text, and every generated token has to look back over all of it. Most of that text is irrelevant to any particular question, and which parts matter changes from one question to the next.

 A reader holding a question does not weigh every word equally. We ask whether a small model, conditioned on the question, can decide which sentences a larger model needs to keep, so that the rest can be dropped from the cache under a fixed memory budget.

 SnapKV and H2O decide what to keep from the large model's own attention [NEED MORE EXPLANATION AND LIT SEARCH HERE + CITATIONS], which is a side effect of reading and not a judgement about what answers the question. Learned approaches such as TokenButler and KVzap predict importance from the model's internal signals [NEED MORE EXPLANATION AND LIT SEARCH HERE + CITATIONS]. Our scorer is trained on the question and on evidence labels, and it works on whole sentences, which are the unit that HotpotQA's evidence labels use. Long-context architectures such as Longformer take a different route: they change the attention pattern of the model itself and need a model built that way [NEED MORE EXPLANATION AND LIT SEARCH HERE + CITATIONS].
 
 Our approach leaves the large model untouched. We use a frozen, already-trained model, [Qwen2.5-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), and prune its cache after it has read the prompt. We chose it because its weights are open, it comes in small sizes that run on a laptop and larger ones in the same family, it follows short-answer instructions, and Hugging Face exposes its cache so entries can be inspected and removed. Pruning after the fact adds no training cost for the large model, but it also does not make reading the prompt cheaper: only the cache kept for answering shrinks.

 Deciding what to keep is a trade-off between two imperfect options. Attention-based pruning is cheap, because the attention is already computed, but it is a by-product of reading and not a judgement of what answers this question. Measuring each sentence's importance directly, by re-running the large model with that sentence removed, is accurate but needs many extra runs per question, which costs more than the pruning saves. A trained scorer acts as a sort of middle ground: the expensive measurements are made once, on training questions, and the scorer then predicts importance cheaply for new ones.

 The task is also close to span question answering (as in SQuAD), where a model picks the evidence that answers a question. Here the unit is the sentence, and the evidence is chosen to decide what the cache can afford to forget.

**Hypotheses.** We expect the scorers to keep more evidence than random pruning. Whether they beat the attention-based baseline methods is unclear: even if a scorer keeps more of the right sentences, Qwen still has to combine them correctly. 

---

## 2. Workflow: from HotpotQA to the answers

**Step 1. Data.**
HotpotQA (distractor setting) gives each question 10 Wikipedia paragraphs, 2 of which hold the needed facts. The dataset marks the exact supporting sentences. We fix the splits by example id once, so every method sees identical questions. Each sentence is mapped to the token positions it occupies in the large model's prompt, which is what lets a sentence-level decision become a cache-level one.

How much of HotpotQA is used depends on the job. The test set is fixed and shared by every method, and its size sets how small a difference can be detected: with 30 questions the uncertainty on exact match is about ±16 points, with 300 about ±5, and with 1,000 about ±3. A few hundred is therefore the practical minimum for comparing methods, and 30 only checks that the code runs. The supporting-fact scorer can use thousands of training questions because its labels are free. The answer-likelihood scorer is limited by the cost of its labels (about 40 Qwen runs per question), so it uses a few hundred, and the supporting-fact scorer is also trained on a matching number to keep the comparison fair. Whether there is anything to measure at all is checked first: full-cache accuracy has to be clearly above no-context accuracy.

**Step 2. The large model reads everything.**
The frozen large model (Qwen; Qwen2.5-0.5B-Instruct in the local trial runs, a larger one if compute allows) reads the full prompt, with the instruction, all the context sentences and then the question. This builds the full cache. This step is the same for every method, and pruning does not make it cheaper. Only the cache kept for answering gets smaller.

![Figure 1: two BERT-style encoders (SUP and LOO) are trained, then score each question's sentences once; every method keeps a different part of the same Qwen cache under the same budget; Qwen's answers are compared on accuracy, evidence kept and cost.](figure_1.svg)

*Figure 1. The whole pipeline on one page. The numbered circles match the stages in the dependency flow (section 6). All cache strips, answers and curves in the figure are a toy illustration for one question, not results.*

**Step 3. A method chooses what to keep.**
Each method produces a different set of cache entries to keep, under the same memory budget:

| Method | How it chooses |
|---|---|
| Full cache | Keeps everything |
| No context | Re-reads a prompt that never contained the context |
| Random | Random sentences until the budget is full |
| Oracle | The gold evidence sentences first |
| TF-IDF | Sentences sharing the most (rare) words with the question |
| SnapKV-style | Tokens the question attends to most, chosen once after reading |
| H2O-style | Half the budget to the most-attended tokens, half to the most recent, chosen once after reading |
| Scorer trained on supporting facts (SUP) | Highest-scoring sentences |
| Scorer trained on answer-likelihood (LOO) | Highest-scoring sentences |

TF-IDF is not retrieval from a corpus, since the context is already given. It is a cheap word-overlap ranker that tests whether a trained scorer is needed at all.

No context is a separate run on purpose: pruning after reading would not give a true floor, because the kept question entries were computed while the model could still see the context.

**How SnapKV and H2O work.** Both treat the attention Qwen already computed while reading the prompt as a vote for which tokens matter, and keep the top-voted tokens.
- *SnapKV:* the question comes last, so what its tokens attend to is what the model looks at to answer. Add up the attention that the last 16 prompt tokens pay to each earlier token, smooth it so neighbouring tokens are kept together, and keep the largest totals.
- *H2O:* some "heavy hitter" tokens are attended to by many positions. Add up the attention each token receives across the whole prompt, spend half the budget on the biggest totals, and half on the most recent context tokens.

Both are simplified here: votes are averaged over layers and heads so every layer keeps the same positions, and the choice is made once after reading. (Published SnapKV chooses per head and published H2O prunes repeatedly while generating, hence the "-style" label.) Attention is a by-product of reading, not a judgement of what answers the question, so a sentence needed for the second hop can receive little of it. Our scorers instead rate whole sentences against the question.

Scoring happens **once**, after the model has read the prompt, and is not repeated during generation. This is the SnapKV regime and is why H2O is adapted to a single pass.

The budget is a share of the context tokens, counted in Qwen's tokens and identical for every method. Sentence-level methods keep whole sentences and can end slightly under budget; token-level methods can spend all of it but may keep only fragments of a sentence.

**Step 4. Prune.**
Everything not chosen is removed from the cache. The instruction and the question are always kept. The removed entries are the same in every layer. New tokens continue from the original position numbers, so the kept entries and the new tokens agree on where they sit.

**Step 5. The large model answers.**
Qwen generates a short answer from the pruned cache. This is repeated for every method and every budget on every test question.

---

## 3. The two scorers

![Figure 2: the two scorers share one BERT-style encoder that turns a question and one sentence into a score z; they differ only in the answer key (supporting-fact labels, or leave-one-out Δ from Qwen) and the loss; at test time z only ranks sentences for pruning.](figure_2.svg)

*Figure 2. The two scorers on one toy question: how a score is produced (A), how each answer key grades it (B), and what happens at test time (C). Numbers are illustrative, not results.*

Both scorers are the same small BERT-style encoder (bidirectional, like MiniLM or DeBERTa-small; not a generative model), trained twice with separate weights. For each sentence the input is the question plus that sentence. The encoder reads them together, and a simple output layer turns its summary of the pair into one score, z. All of a question's sentences go through in one batch. The scorers differ only in the answer key used to grade z during training, and in the loss.

The proposal says "small LM". An encoder is still a language model in the course's sense (S07 lists encoders as one of three architectures) and is far smaller than Qwen. A small decoder (as in the teammate repo, SmolLM2-135M) could be swapped in; the labels, losses, pruning and evaluation would be unchanged.

**How it learns.** Before testing, on training questions: the scorer guesses z, the guess is graded against the answer key, and the weights are nudged so the next guess is closer. The key is never an input.

| | SUP scorer | LOO scorer |
|---|---|---|
| Answer key | Is the sentence HotpotQA evidence? (yes or no) | How much worse Qwen's answer gets without it (graded) |
| Made by | Already in the dataset | Qwen run with each sentence removed, once, offline |
| Cost | Free | About 40 Qwen runs per training question |
| Loss | Yes-or-no cross-entropy, gold sentences weighted up | Ranking loss over the question's sentences |
| Learns | What annotators call evidence | What this Qwen relies on |

**At test time** there is no key and no loss: score every sentence in one batch, rank by z, and keep the highest until the budget is full. Only the order of z matters.

**What this means.** LOO's trial and error is done once, offline. The scorer learns to predict it from the question and sentence, so it is imperfect, and measuring how imperfect is part of the experiment. SUP never uses it. The comparison tests whether the costly key gives a better scorer than the free one; if they perform alike, the free labels win on cost.

**Known risks.**
- Each sentence is scored on its own, so one that matters only through another is harder to rate; multi-hop questions are the weak point. Adding the paragraph title to the input helps.
- If Qwen already knows an answer, removing evidence changes little, so the LOO key is weak for that question.
- Gold labels say nothing about what Qwen already knows.

---

## 4. Downstream: Qwen's predictions

For every method, budget and test question, we record:
- the answer Qwen produced,
- whether it matches the gold answer,
- how much of the context was kept, and how much of the gold evidence survived (including whether all of it did),
- how long each stage took and how much memory the cache used.

This gives one row per method × budget × question. Everything in the analysis comes from these rows.

---

## 5. Metrics of comparison

There are two kinds of "score" in this project. The relevance score is the scorer's internal number for a sentence. The answer score is the metric below, and only the answer score is used to compare methods.

**Accuracy**
- Exact match: whether the answer equals the gold answer after normalising case, punctuation and articles.
- F1: word overlap between the answer and the gold answer, so partial answers get partial credit.
- Answer likelihood (planned, not yet recorded in the sweep): how probable Qwen finds the gold answer. It varies less than exact match and helps when differences are small.

**Retention**
- Share of gold evidence sentences kept.
- Whether all of them were kept, which multi-hop answers usually require.

**Cost**
- Cache size and time for each stage: reading the prompt, scoring, pruning and answering. Peak GPU memory is reported only where the hardware exposes it; the local Apple GPU does not.

**How methods are compared**
- Every method uses the same questions, Qwen, prompt and budgets, so only the choice of what to keep differs.
- Accuracy is averaged over the questions and plotted against the budget. A better method stays high as the budget shrinks. Full cache is the ceiling and no-context is the floor.
- A score-threshold variant is planned as a second sweep: instead of filling a fixed budget, keep every sentence scoring above a cutoff. A higher cutoff keeps less, saving more memory at some cost in accuracy, so sweeping it traces the same trade-off as the budget.
- Differences are checked on the same questions, with confidence intervals, and, where time allows, scorers are trained with several seeds to show run-to-run variation. A difference smaller than that variation is not counted as a win.
- An error breakdown asks, for each wrong answer, whether the method dropped needed evidence or kept it and Qwen still failed.
- A cost comparison asks whether the scorer's extra step is repaid by the smaller cache. Because answers are short, memory savings are likely to matter more than speed.

| Comparison | Question it answers |
|---|---|
| Scorers vs random and no-context | Does selection help at all? |
| SUP vs LOO | Is the costly answer key worth it? |
| Scorers vs SnapKV and H2O | Does a question-aware sentence scorer beat attention? |
| Scorers vs TF-IDF | Is learning needed? |
| Scorers vs oracle | How much room is left? |
| Cost comparison | Does the saving justify the overhead? |

---

## 6. Dependency flow

Stages run in this order. Arrows mean "needs the output of". Each stage is one script, numbered 01 to 09 to match Figure 1, and a small runner script runs them in order.

```
1  Prepare data ────────────────────────────────┐
   (fixed splits, sentence-to-token mapping)    │  everything below reads this
        │                                       │
        ├──► 2  Full-cache test run             │
        │       (fixes the prompt wording;      │
        │        gives ceiling and floor)       │
        │              │                        │
        │              ├──────────────┐         │
        │              ▼              │         │
        ├──► 3  Build LOO answer key  │         │
        │       (needs the fixed      │         │
        │        prompt; slowest)     │         │
        │              │              │         │
        │              ▼              │         │
        ├──► 4  Train SUP scorer      │         │
        │       (independent of 3,    │         │
        │        runs in parallel)    │         │
        │       5  Train LOO scorer ◄─┘         │
        │              │                        │
        │              ▼                        │
        │       6  Check scorers on their own  │
        │          (gate: must beat random      │
        │           and TF-IDF)                 │
        │              │                        │
        └──────────────┴──► 7  Main sweep ◄─────┘
                               (every method × budget × question)
                                   │
                         ┌─────────┴─────────┐
                         ▼                   ▼
                   8  Cost profile     9  Analysis
                      (time, memory)      (metrics, intervals,
                                           error breakdown, figures)
```

**What blocks what**
- Data preparation blocks everything.
- The prompt wording must be fixed before building the LOO answer key, because the labels have to be made with the same prompt Qwen sees at test time.
- The slowest path is data → full-cache run → LOO answer key → LOO scorer → scorer check → main sweep → analysis.
- The SUP scorer and the cost profile sit off that path. The SUP scorer can train while the LOO answer key is still being generated.
- The baselines and the SUP scorer can run in the main sweep before the LOO scorer is ready.

**Shortcuts if time runs short.** Reduce the number of training questions for the LOO answer key and the number of test questions, before anything else. Do not skip the scorer check, the oracle, the no-context run, or the error breakdown, because the argument of the paper depends on them.

