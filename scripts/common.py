"""Shared helpers used by more than one stage script (00-08).

Kept in one file on purpose: the prompt builder, cache pruning and scorer class must be
identical everywhere (LOO labels in 02 must see the same prompt that 06 uses at test time).
Stage-specific logic lives in each numbered script.
"""
import bisect
import collections
import inspect
import json
import os
import random
import re
import string
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from transformers import AutoModel, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "Qwen/Qwen2.5-0.5B-Instruct"
SCORER_BASE = "google/bert_uncased_L-4_H-256_A-4"
MAX_LEN = 256

# ----------------------------------------------------------------------------- environment


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_generator(name=GENERATOR, device=None):
    from transformers import AutoModelForCausalLM

    device = device or get_device()
    dtype = getattr(torch, os.environ.get("LINGUPINGU_DTYPE", "float32"))   # float16 is faster but noisier
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="eager")
    return model.to(device).eval(), tok, device


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ----------------------------------------------------------------------------- data + prompt

INSTRUCTION = (
    "Answer the question using the context. Reply with only the short answer "
    "(a few words, or yes/no), with no explanation."
)
HEAD = INSTRUCTION + "\n\nContext:\n"


def normalize(raw):
    gold = {(t, i) for t, i in zip(raw["supporting_facts"]["title"], raw["supporting_facts"]["sent_id"])}
    sents = []
    for p, (title, ss) in enumerate(zip(raw["context"]["title"], raw["context"]["sentences"])):
        for j, s in enumerate(ss):
            s = s.strip()
            if s:
                sents.append({"k": len(sents), "title": title, "para": p, "sent": j, "text": s,
                              "is_gold": (title, j) in gold})
    return {"id": raw["id"], "type": raw["type"], "question": raw["question"],
            "answer": raw["answer"], "sentences": sents}


def build_prompt(ex, tok, drop=frozenset(), context=True):
    """Chat prompt for Qwen plus a map sentence k -> token positions.

    Every token is either pinned (template, instruction, question) or belongs to exactly one
    sentence. A newline ends each sentence so no token straddles two sentences.
    """
    ctx, char_span = "", {}
    if context:
        for s in ex["sentences"]:
            if s["k"] in drop:
                continue
            line = f"[{s['title']}] {s['text']}\n"
            char_span[s["k"]] = (len(ctx), len(ctx) + len(line))
            ctx += line
    content = HEAD + ctx + f"\nQuestion: {ex['question']}"
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True)
    off = text.index(content) + len(HEAD)
    spans = sorted((a + off, b + off, k) for k, (a, b) in char_span.items())
    starts = [s[0] for s in spans]
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    tok_spans = {k: [] for _, _, k in spans}
    pinned = []
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        j = bisect.bisect_right(starts, a) - 1
        if j >= 0 and a < spans[j][1]:
            tok_spans[spans[j][2]].append(i)
        else:
            pinned.append(i)
    return {"ids": enc["input_ids"], "spans": tok_spans, "pinned": pinned, "n": len(enc["input_ids"])}


# ----------------------------------------------------------------------------- metrics


def normalize_answer(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = ("yes", "no", "noanswer")
    if (p in special or g in special) and p != g:
        return 0.0
    common = collections.Counter(p.split()) & collections.Counter(g.split())
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p.split()), n / len(g.split())
    return 2 * prec * rec / (prec + rec)


def clean_answer(text):
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip().rstrip(".")
    return ""


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


# ----------------------------------------------------------------------------- KV cache


def _cache_kwarg(model):
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


@torch.inference_mode()
def prefill(model, ids, attentions=False):
    kw = {"output_attentions": True} if attentions else {}
    return model(input_ids=ids, use_cache=True, logits_to_keep=1, **kw)


def prune_cache(cache, keep):
    """New cache holding only token positions `keep` (long tensor) in every layer and head."""
    new = DynamicCache()
    for i, layer in enumerate(cache.layers):
        new.update(layer.keys.index_select(2, keep), layer.values.index_select(2, keep), i)
    return new


def cache_bytes(cache):
    return sum((l.keys.numel() + l.values.numel()) * l.keys.element_size() for l in cache.layers)


@torch.inference_mode()
def decode(model, eos_ids, first_logits, cache, start_pos, max_new, device):
    """Greedy decode. New tokens keep ORIGINAL position ids (start_pos = original prompt length)."""
    kw = _cache_kwarg(model)
    toks, t, pos = [], int(first_logits.argmax()), start_pos
    for _ in range(max_new):
        if t in eos_ids:
            break
        toks.append(t)
        out = model(input_ids=torch.tensor([[t]], device=device),
                    position_ids=torch.tensor([[pos]], device=device), use_cache=True, **{kw: cache})
        cache, t, pos = out.past_key_values, int(out.logits[0, -1].argmax()), pos + 1
    return toks


def context_tokens(prompt):
    return sorted(t for v in prompt["spans"].values() for t in v)


def select_sentences(scores, prompt, budget):
    """Fill a token budget with the highest-scoring whole sentences; pinned tokens always kept."""
    cap = int(round(budget * len(context_tokens(prompt))))
    keep, used = set(prompt["pinned"]), 0
    for k in sorted(prompt["spans"], key=lambda k: -scores[k]):
        n = len(prompt["spans"][k])
        if used + n <= cap:
            keep.update(prompt["spans"][k])
            used += n
    return sorted(keep)


def retention_stats(ex, prompt, keep):
    kept, spans = set(keep), prompt["spans"]
    gold = [s["k"] for s in ex["sentences"] if s["is_gold"] and s["k"] in spans]
    frac = [sum(t in kept for t in spans[k]) / max(1, len(spans[k])) for k in gold]
    ctx = context_tokens(prompt)
    return {
        "ctx_total": len(ctx),
        "ctx_kept": sum(t in kept for t in ctx),
        "gold_tok_recall": float(sum(frac) / max(1, len(frac))),
        "gold_sent_recall": float(sum(f == 1.0 for f in frac) / max(1, len(frac))),
        "all_gold_kept": float(all(f == 1.0 for f in frac)),
    }


# ----------------------------------------------------------------------------- baselines


def random_scores(ex, seed=0):
    rng = random.Random(f"{ex['id']}-{seed}")
    return np.array([rng.random() for _ in ex["sentences"]])


def oracle_scores(ex, seed=0):
    gold = np.array([float(s["is_gold"]) for s in ex["sentences"]])
    return gold + 0.01 * random_scores(ex, seed)


def tfidf_scores(ex):
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = [s["text"] for s in ex["sentences"]]
    try:
        vec = TfidfVectorizer(stop_words="english").fit(docs + [ex["question"]])
        d, q = vec.transform(docs), vec.transform([ex["question"]])
        return np.asarray((d @ q.T).todense()).ravel()
    except ValueError:
        return np.zeros(len(docs))


def _cap(prompt, budget):
    return int(round(budget * len(context_tokens(prompt))))


def snapkv_keep(attn, prompt, budget, window=16, pool=7):
    """One-shot SnapKV-style: attention from the last `window` prompt tokens (the question),
    averaged over layers and heads, max-pooled; top tokens among the context. Head-averaged, so
    every layer/head keeps the same positions (same eviction format as the scorers)."""
    acc = torch.zeros(prompt["n"], device=attn[0].device)
    for a in attn:
        acc += a[0, :, -window:, :].float().mean(dim=(0, 1))
    acc = F.max_pool1d(acc[None, None], kernel_size=pool, stride=1, padding=pool // 2)[0, 0]
    top = sorted(context_tokens(prompt), key=lambda t: -float(acc[t]))[: _cap(prompt, budget)]
    return sorted(set(prompt["pinned"]) | set(top))


def h2o_keep(attn, prompt, budget):
    """One-shot H2O-style: half the budget to the most-attended ('heavy hitter') context tokens
    (attention accumulated over the whole prefill), half to the most recent context tokens."""
    acc = torch.zeros(prompt["n"], device=attn[0].device)
    for a in attn:
        acc += a[0].float().sum(dim=1).mean(dim=0)
    ctx, cap = context_tokens(prompt), _cap(prompt, budget)
    n_recent = cap // 2
    recent = ctx[len(ctx) - n_recent:] if n_recent else []
    rest = [t for t in ctx if t not in set(recent)]
    heavy = sorted(rest, key=lambda t: -float(acc[t]))[: cap - n_recent]
    return sorted(set(prompt["pinned"]) | set(recent) | set(heavy))


# ----------------------------------------------------------------------------- scorer


class SentenceScorer(nn.Module):
    """BERT-style encoder; reads [CLS] question [SEP] title: sentence [SEP] -> one score z."""

    def __init__(self, base=SCORER_BASE):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, **x):
        return self.head(self.enc(**x).last_hidden_state[:, 0]).squeeze(-1)


def encode_pairs(tok, questions, sents, device):
    return tok(questions, sents, truncation="only_second", max_length=MAX_LEN, padding=True,
               return_tensors="pt").to(device)


def pair_inputs(ex):
    return [ex["question"]] * len(ex["sentences"]), [f"{s['title']}: {s['text']}" for s in ex["sentences"]]


def score_example(model, tok, ex, device):
    model.eval()
    with torch.inference_mode():
        q, s = pair_inputs(ex)
        return model(**encode_pairs(tok, q, s, device)).float().cpu().numpy()


def save_scorer(model, base, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"base": base, "state": model.state_dict()}, path)


def load_scorer(path, device):
    ck = torch.load(path, map_location="cpu")
    model = SentenceScorer(ck["base"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), AutoTokenizer.from_pretrained(ck["base"])


def eval_scorer(model, tok, examples, device, deltas=None):
    return rank_metrics(examples, [score_example(model, tok, ex, device) for ex in examples], deltas)


def rank_metrics(examples, scores, deltas=None):
    """Intrinsic quality (no Qwen): AUPRC, recall of gold in top-|gold|, Spearman vs LOO delta."""
    gold_all, z_all, rec, top5, rho = [], [], [], [], []
    for ex, z in zip(examples, scores):
        g = np.array([s["is_gold"] for s in ex["sentences"]])
        order, k = np.argsort(-z), int(g.sum())
        rec.append(g[order[:k]].sum() / max(1, k))
        top5.append(float(g[order[:5]].sum() == k))
        gold_all.append(g)
        z_all.append(z)
        if deltas and ex["id"] in deltas:
            r = spearmanr(z, deltas[ex["id"]])[0]
            if not np.isnan(r):
                rho.append(r)
    return {"auprc": float(average_precision_score(np.concatenate(gold_all), np.concatenate(z_all))),
            "recall_at_gold": float(np.mean(rec)), "all_gold_in_top5": float(np.mean(top5)),
            "spearman_vs_delta": float(np.mean(rho)) if rho else None}
