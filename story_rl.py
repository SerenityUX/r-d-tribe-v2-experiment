#!/usr/bin/env python3
"""
Brain-signal RLOO demo (~45 min on one NVIDIA A100 80GB).

RLOO (group REINFORCE) on Qwen2.5-7B + LoRA; reward from TRIBE v2.
4 training prompts × 3 samples × 2 epochs = 8 gradient steps;
6 eval prompts × 2 conditions = 12 TRIBE scorings.

Phases (append/resume via JSONL — delete artifacts to redo):
  1. BUILD   — train dataset scorings
  2. TRAIN   — RLOO updates → experiment_fast/lora_ckpt/
  3. EVAL    — base vs trained scorings (adapter toggled correctly)
  4. REPORT  — experiment_fast/results.md

Run from repo root: python story_rl.py
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer
from nilearn import datasets
from tribev2 import TribeModel

# ─── Paths (relative to this file so cwd-independent) ─────────────────────────
ROOT = Path(__file__).resolve().parent
EXP_DIR = ROOT / "experiment_fast"
DATASET_FILE = EXP_DIR / "dataset.jsonl"
CKPT_DIR = EXP_DIR / "lora_ckpt"
EVAL_BASE = EXP_DIR / "eval_base.jsonl"
EVAL_TRAINED = EXP_DIR / "eval_trained.jsonl"
RESULTS_FILE = EXP_DIR / "results.md"
CACHE_DIR = ROOT / "cache"
PREDS_DIR = ROOT / "cache" / "preds"

K_SAMPLES = 3
EPOCHS = 2
LR = 8e-5
LORA_R = 16
MAX_NEW_TOKENS = 120
SEED = 42

TRAIN_PROMPTS = [
    "Write a 70-word literary fiction passage about a character receiving devastating news.",
    "Write a 70-word literary fiction passage about two people saying goodbye.",
    "Write a 70-word literary fiction passage about discovering an old letter from someone now gone.",
    "Write a 70-word literary fiction passage about realizing you were wrong about someone.",
]

EVAL_PROMPTS = [
    "Write a 70-word literary fiction passage about a child watching their parent cry.",
    "Write a 70-word literary fiction passage about a long-overdue apology.",
    "Write a 70-word literary fiction passage about making peace with a painful memory.",
    "Write a 70-word literary fiction passage about accepting help for the first time.",
    "Write a 70-word literary fiction passage about a parent watching their child leave home.",
    "Write a 70-word literary fiction passage about coming home to an empty house.",
]

SYS = (
    "You are a literary fiction writer. Output only prose — no preamble, "
    "no commentary, no labels, no word counts."
)
STRIP = [
    "<|im_start|>",
    "<|im_end|>",
    "assistant\n",
    "Here is",
    "Here's",
    "Word count",
    "70-word",
    "70 words",
    "Sure,",
    "Certainly,",
]


def pp(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def append_jsonl(path: Path, entry: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def ensure_dirs() -> None:
    for d in (EXP_DIR, CACHE_DIR, PREDS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def clear_cache_locks() -> None:
    for p in CACHE_DIR.rglob("inflight.db"):
        try:
            p.unlink()
        except OSError:
            pass


def clean(raw: str) -> str:
    for prefix in STRIP:
        if prefix in raw:
            raw = raw.split(prefix)[-1]
    return re.sub(r"^[\s\.\,\:\-\*]+", "", raw).strip().strip('"').strip()


def build_masks():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atlas = datasets.fetch_atlas_surf_destrieux()
    labels = [(n.decode() if isinstance(n, bytes) else n) for n in atlas["labels"]]

    def pick_vertices(keywords):
        idx = [i for i, name in enumerate(labels) if any(k in name for k in keywords)]
        return np.concatenate(
            [
                np.isin(atlas["map_left"], idx),
                np.isin(atlas["map_right"], idx),
            ]
        )

    return {
        "tpj": pick_vertices(["G_pariet_inf-Angular", "G_pariet_inf-Supramar", "S_temporal_sup"]),
        "insula": pick_vertices(
            ["S_circular_insula_ant", "S_circular_insula_sup", "G_insular_short"]
        ),
        "motor": pick_vertices(
            [
                "G_precentral",
                "S_precentral-inf-part",
                "S_precentral-sup-part",
                "G_postcentral",
                "S_postcentral",
                "G_pariet_sup",
            ]
        ),
    }


def score_text(tribe: TribeModel, masks: dict, text: str, retries: int = 3):
    """TRIBE predict + composite reward; cache npy under cache/preds/."""
    key = hashlib.md5(text.strip().encode()).hexdigest()
    cache_path = PREDS_DIR / f"{key}.npy"
    preds = None
    if cache_path.exists():
        try:
            preds = np.load(cache_path)
        except OSError:
            cache_path.unlink(missing_ok=True)
    if preds is None:
        for attempt in range(retries):
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False, encoding="utf-8"
            ) as f:
                f.write(text)
                tmp_path = f.name
            try:
                preds, _ = tribe.predict(
                    events=tribe.get_events_dataframe(text_path=tmp_path),
                    verbose=False,
                )
                np.save(cache_path, preds)
                break
            except Exception as exc:
                pp(f"  retry {attempt + 1}: {str(exc)[:80]}")
                time.sleep(2)
                preds = None
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        if preds is None:
            return None

    mu, sd = preds.mean(), preds.std() + 1e-8
    z_tpj = (preds[:, masks["tpj"]].mean() - mu) / sd
    z_ins = (preds[:, masks["insula"]].mean() - mu) / sd
    z_mot = (preds[:, masks["motor"]].mean() - mu) / sd
    composite = z_tpj + z_ins - 0.5 * z_mot
    return {
        "composite": float(composite),
        "tpj": float(z_tpj),
        "insula": float(z_ins),
        "motor": float(z_mot),
    }


def build_ids(tok: AutoTokenizer, prompt: str):
    ids = tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
        return_tensors="pt",
        add_generation_prompt=True,
    )
    return ids.input_ids if hasattr(ids, "input_ids") else ids


def generate(tok: AutoTokenizer, model_, prompt: str, seed=None, temperature: float = 0.95):
    if seed is not None:
        torch.manual_seed(seed)
    ids = build_ids(tok, prompt).to(model_.device)
    model_.eval()
    with torch.no_grad():
        out = model_.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=temperature,
            top_p=0.95,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tok.eos_token_id,
        )
    new_ids = out[0][ids.shape[-1] :]
    text = clean(tok.decode(new_ids, skip_special_tokens=True))
    return text, new_ids.tolist(), ids.shape[-1]


def phase1_build(tribe: TribeModel, masks: dict, tok: AutoTokenizer, base_model) -> None:
    existing = load_jsonl(DATASET_FILE)
    done = {(e["p_idx"], e["k"]) for e in existing}
    target = len(TRAIN_PROMPTS) * K_SAMPLES
    pp(f"PHASE 1: BUILD ({len(existing)}/{target})")
    if len(existing) >= target:
        pp("  ✓ done")
        return
    for p_idx, prompt in enumerate(TRAIN_PROMPTS):
        for k in range(K_SAMPLES):
            if (p_idx, k) in done:
                continue
            seed = SEED + p_idx * 100 + k
            t0 = time.time()
            text, tokens, prompt_len = generate(tok, base_model, prompt, seed=seed)
            gen_time = time.time() - t0
            t0 = time.time()
            sc = score_text(tribe, masks, text)
            score_time = time.time() - t0
            if sc is None:
                pp(f"  [p{p_idx} k{k}] FAIL")
                continue
            append_jsonl(
                DATASET_FILE,
                {
                    "p_idx": p_idx,
                    "k": k,
                    "prompt": prompt,
                    "text": text,
                    "tokens": tokens,
                    "prompt_len": prompt_len,
                    "seed": seed,
                    **sc,
                    "t_gen": gen_time,
                    "t_score": score_time,
                },
            )
            pp(
                f"  [p{p_idx} k{k}] comp={sc['composite']:+.3f} "
                f"({gen_time:.0f}+{score_time:.0f}s)"
            )
    pp("✓ PHASE 1")


def phase2_train(tok: AutoTokenizer, base_model) -> None:
    if CKPT_DIR.exists() and any(CKPT_DIR.iterdir()):
        pp("PHASE 2: ckpt exists, skip")
        return
    pp("PHASE 2: TRAIN (RLOO)")
    data = load_jsonl(DATASET_FILE)
    groups: dict = {}
    for entry in data:
        groups.setdefault(entry["p_idx"], []).append(entry)
    group_list = [g for g in groups.values() if len(g) >= 2]
    pp(f"  {len(group_list)} groups, {sum(len(g) for g in group_list)} samples")

    model = get_peft_model(
        base_model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_R * 2,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        ),
    )
    model.print_trainable_parameters()
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    update_n = 0
    for epoch in range(EPOCHS):
        random.shuffle(group_list)
        for g in group_list:
            rewards = torch.tensor([e["composite"] for e in g], dtype=torch.float32)
            if rewards.std() < 1e-4:
                continue
            n = len(rewards)
            adv = torch.zeros(n)
            for i in range(n):
                loo = torch.cat([rewards[:i], rewards[i + 1 :]])
                adv[i] = rewards[i] - loo.mean()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            opt.zero_grad()
            total = 0.0
            for i, e in enumerate(g):
                ids = build_ids(tok, e["prompt"]).to(model.device)
                gen_ids = torch.tensor([e["tokens"]], device=model.device)
                full = torch.cat([ids, gen_ids], dim=1)
                with torch.amp.autocast("cuda"):
                    logits = model(full).logits[:, :-1, :]
                    targets = full[:, 1:]
                    lp = F.log_softmax(logits, dim=-1)
                    tlp = lp.gather(2, targets.unsqueeze(-1)).squeeze(-1)
                    mask = torch.zeros_like(tlp)
                    mask[:, ids.shape[1] - 1 :] = 1.0
                    seq_lp = (tlp * mask).sum() / mask.sum().clamp(min=1)
                    loss = -(adv[i].to(model.device) * seq_lp) / n
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                total += float(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_n += 1
            pp(
                f"  ep{epoch + 1} p{g[0]['p_idx']} "
                f"r=[{','.join(f'{r:+.2f}' for r in rewards.tolist())}] "
                f"loss={total:+.4f}"
            )
    model.save_pretrained(str(CKPT_DIR))
    tok.save_pretrained(str(CKPT_DIR))
    pp(f"✓ PHASE 2 ({update_n} updates)")


def eval_prompts_batch(tribe: TribeModel, masks: dict, tok: AutoTokenizer, model_, out_file: Path, label: str):
    existing = load_jsonl(out_file)
    done = {e["p_idx"] for e in existing}
    pp(f"  [{label}] {len(existing)}/{len(EVAL_PROMPTS)}")
    for p_idx, prompt in enumerate(EVAL_PROMPTS):
        if p_idx in done:
            continue
        seed = SEED + 9000 + p_idx
        text, _, _ = generate(tok, model_, prompt, seed=seed, temperature=0.7)
        sc = score_text(tribe, masks, text)
        if sc is None:
            pp(f"    [{label} p{p_idx}] FAIL")
            continue
        append_jsonl(out_file, {"p_idx": p_idx, "prompt": prompt, "text": text, "model": label, **sc})
        pp(f"    [{label} p{p_idx}] comp={sc['composite']:+.3f}")


def phase3_eval(tribe: TribeModel, masks: dict, tok: AutoTokenizer, base_model) -> None:
    """
    After training, LoRA is wired into the same module tree as ``base_model``.
    Reload a clean backbone and attach adapters so ``disable_adapter()`` gives a true base-policy eval.
    """
    pp("PHASE 3: EVAL")
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    pp("  reloading Qwen for fair base vs LoRA comparison…")
    eval_lm = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    trained = PeftModel.from_pretrained(eval_lm, str(CKPT_DIR))
    trained.eval()

    pp("  base generations (adapter disabled)")
    with trained.disable_adapter():
        eval_prompts_batch(tribe, masks, tok, trained, EVAL_BASE, "base")

    pp("  trained generations (adapter enabled)")
    eval_prompts_batch(tribe, masks, tok, trained, EVAL_TRAINED, "trained")


def phase4_report() -> None:
    pp("PHASE 4: REPORT")
    bd = load_jsonl(EVAL_BASE)
    td = load_jsonl(EVAL_TRAINED)
    paired = [(b, t) for b in bd for t in td if b["p_idx"] == t["p_idx"]]

    def st(rows, k):
        v = [r[k] for r in rows]
        return (mean(v), stdev(v) if len(v) > 1 else 0.0) if v else (0.0, 0.0)

    bm, bs = st(bd, "composite")
    tm, ts = st(td, "composite")
    delta = tm - bm
    pooled_sd = math.sqrt((bs**2 + ts**2) / 2) + 1e-8
    cohens_d = delta / pooled_sd
    wins = sum(1 for b, t in paired if t["composite"] > b["composite"])

    lines = []
    lines.append("# Brain-Signal RL Demo\n\n")
    lines.append(f"_{datetime.now().strftime('%Y-%m-%d %H:%M')}_\n\n")
    lines.append(
        "**Method:** RLOO (group REINFORCE) on Qwen2.5-7B-Instruct + LoRA r=16  \n"
    )
    lines.append(
        "**Reward:** TRIBE v2 composite (TPJ + insula − 0.5×motor, z-scored)  \n"
    )
    lines.append(
        f"**Training:** {len(TRAIN_PROMPTS)} prompts × {K_SAMPLES} samples × {EPOCHS} epochs\n\n"
    )
    lines.append("## Results\n\n| Metric | Base | Trained | Δ |\n|---|---|---|---|\n")
    lines.append(
        f"| Composite | {bm:+.4f} ± {bs:.3f} | {tm:+.4f} ± {ts:.3f} | **{delta:+.4f}** |\n"
    )
    for name in ("tpj", "insula", "motor"):
        rb, _ = st(bd, name)
        rt, _ = st(td, name)
        lines.append(f"| {name.upper()} | {rb:+.4f} | {rt:+.4f} | {rt - rb:+.4f} |\n")
    lines.append(
        f"\n**Cohen's d:** {cohens_d:+.3f}  •  **Win rate:** {wins}/{len(paired)} "
        f"= {100 * wins / max(len(paired), 1):.0f}%\n\n"
    )

    if paired:
        diffs = sorted([(t["composite"] - b["composite"], b, t) for b, t in paired], reverse=True)
        lines.append("## Best improvements\n\n")
        for d_, b, t in diffs[:2]:
            lines.append(f"**Prompt:** {b['prompt']}\n\n")
            lines.append(f"**Base ({b['composite']:+.3f}):**\n> {b['text']}\n\n")
            lines.append(
                f"**Trained ({t['composite']:+.3f}, Δ{d_:+.3f}):**\n> {t['text']}\n\n---\n\n"
            )
        if any(d_ < 0 for d_, _, _ in diffs):
            lines.append("## Worst regression\n\n")
            d_, b, t = diffs[-1]
            lines.append(f"**Prompt:** {b['prompt']}\n\n")
            lines.append(f"**Base ({b['composite']:+.3f}):** {b['text']}\n\n")
            lines.append(f"**Trained ({t['composite']:+.3f}, Δ{d_:+.3f}):** {t['text']}\n\n")

    RESULTS_FILE.write_text("".join(lines))
    pp(f"✓ {RESULTS_FILE}")
    pp(f"\n{'=' * 60}\nFINAL  base={bm:+.4f}  trained={tm:+.4f}  Δ={delta:+.4f}  d={cohens_d:+.3f}")
    pp(f"       win {wins}/{len(paired)}\n{'=' * 60}")


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    ensure_dirs()
    clear_cache_locks()

    pp("loading TRIBE v2…")
    tribe = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(CACHE_DIR))
    pp("✓ TRIBE")

    masks = build_masks()
    pp(f"✓ masks tpj={masks['tpj'].sum()} ins={masks['insula'].sum()}")

    pp("loading Qwen…")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    pp("✓ Qwen")

    phase1_build(tribe, masks, tok, base_model)
    phase2_train(tok, base_model)
    phase3_eval(tribe, masks, tok, base_model)
    phase4_report()


if __name__ == "__main__":
    main()
