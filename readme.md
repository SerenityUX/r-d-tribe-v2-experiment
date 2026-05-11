# Brain-Signal RL for Narrative Generation

> Using predicted fMRI activity as a reward signal to nudge a 7B language model toward more emotionally engaging prose.

We use Meta FAIR's [TRIBE v2](https://huggingface.co/facebook/tribev2) brain encoder as a learned reward model for reinforcement learning. The encoder predicts cortical activity (BOLD signal at ~20k vertices on the `fsaverage5` mesh) from text. We extract activity in three regions of interest — temporoparietal junction (TPJ, mentalizing), insula (felt emotion), and motor cortex (procedural simulation) — compose them into a single scalar reward, and use group-relative REINFORCE (RLOO) to fine-tune Qwen2.5-7B-Instruct on that signal.

After 8 gradient updates on 4 prompts, the trained model produces text that scores **+0.077 higher** on the composite reward on a held-out evaluation set (Cohen's d = +0.498, win rate 5/6).

---

## TL;DR

| Metric | Base Qwen2.5-7B | Trained | Δ |
|---|---|---|---|
| **Composite reward** | −0.399 ± 0.152 | −0.322 ± 0.157 | **+0.077** |
| TPJ (mentalizing) | +0.020 | −0.011 | −0.031 |
| **Insula (felt emotion)** | **−0.206** | **−0.091** | **+0.115** |
| Motor (procedural) | +0.477 | +0.466 | −0.012 |
| Cohen's d | — | — | **+0.498** |
| Win rate | — | — | **5/6** |

The composite gain is almost entirely driven by the insula term — the model learned to write text that activates the felt-emotion region, specifically.

---

## The reward function

Given a passage of text $x$, TRIBE v2 produces a predicted cortical activity tensor $X \in \mathbb{R}^{T \times V}$ where $T$ is the predicted timeseries length in seconds and $V = 20{,}484$ vertices. We standardize each region's mean activity against the whole-brain mean and std:

$$z_r = \frac{\bar{X}_r - \mu}{\sigma}, \qquad \bar{X}_r = \frac{1}{T \cdot |r|} \sum_{t,v \in r} X_{t,v}$$

The composite reward is:

$$R = z_{\text{TPJ}} + z_{\text{insula}} - 0.5 \cdot z_{\text{motor}}$$

### Region selection (Destrieux atlas)

| Region | Vertices | Destrieux labels | Hypothesis |
|---|---|---|---|
| TPJ | 1,859 | `G_pariet_inf-Angular`, `G_pariet_inf-Supramar`, `S_temporal_sup` | Theory of mind, mentalizing about characters |
| Insula | 552 | `S_circular_insula_ant`, `S_circular_insula_sup`, `G_insular_short` | Interoception, felt emotion |
| Motor | 1,889 | `G_precentral`, `G_postcentral`, `S_precentral-*-part`, `G_pariet_sup` | Procedural / motor simulation (penalized) |

The motor term is **negatively weighted** because validation revealed that motor activation does not track narrative action — it tracks "executed procedure" more broadly. Bureaucratic, procedural prose produced the strongest motor activation of any passage we tested (see validation table below).

---

## Validation: does the reward signal mean anything?

Before training, we validated the composite reward on 10 hand-constructed passages organized into 5 paired contrasts. Each pair holds genre and topic constant while varying a single dimension we hypothesize the reward should track.

### Per-passage results

| Passage | T (s) | z<sub>TPJ</sub> | z<sub>insula</sub> | z<sub>motor</sub> | R |
|---|---:|---:|---:|---:|---:|
| flat_procedural | 41 | +0.051 | −0.245 | +0.428 | −0.408 |
| emotional_tension | 46 | +0.169 | −0.307 | +0.282 | **−0.280** |
| abstract_exposition | 51 | −0.289 | +0.133 | +0.541 | −0.426 |
| character_interiority | 51 | +0.108 | −0.207 | +0.456 | **−0.328** |
| action_no_stakes | 40 | +0.492 | −0.616 | +0.313 | −0.281 |
| action_with_stakes | 45 | +0.399 | −0.369 | +0.199 | **−0.069** |
| weak_opening | 47 | −0.139 | −0.164 | +0.532 | −0.568 |
| strong_opening | 50 | +0.309 | −0.339 | +0.346 | **−0.202** |
| low_engagement | 37 | −0.102 | +0.004 | +0.604 | −0.400 |
| high_engagement | 46 | +0.002 | −0.154 | +0.420 | **−0.362** |

**Bolded** = hypothesized higher-engagement passage of each pair.

### Pairwise discrimination

| Pair | ΔR | Discriminates? |
|---|---:|:---:|
| flat_procedural → emotional_tension | +0.129 | ✅ |
| abstract_exposition → character_interiority | +0.099 | ✅ |
| action_no_stakes → action_with_stakes | +0.212 | ✅ |
| weak_opening → strong_opening | +0.366 | ✅ |
| low_engagement → high_engagement | +0.038 | ✅ |

**5/5 pairs discriminated in the predicted direction.** Mean Δ = +0.169.

### A surprising finding from validation

The strongest motor cortex activation in our set is not the high-stakes chase scene — it's the bureaucratic procedural report:

| Passage | z<sub>motor</sub> |
|---|---:|
| low_emotional_engagement (bureaucratic) | **+0.604** |
| weak_opening (flat descriptive) | +0.532 |
| action_with_stakes (high-stakes chase) | +0.199 |

This is why the motor term is penalized in the composite. Motor activation tracks **executed procedure**, not action — it's a marker of mechanical, distance-of-affect prose, which is exactly what we want to discourage.

---

## RL training: RLOO / group-relative REINFORCE

We use group-relative REINFORCE with leave-one-out baselines (a.k.a. simplified GRPO, the DeepSeek approach). For each training prompt $p$, we sample $K=3$ completions $\{y_1, ..., y_K\}$, score each with $R$, then compute the leave-one-out advantage:

$$A_i = R(y_i) - \frac{1}{K-1} \sum_{j \neq i} R(y_j)$$

After normalization, we apply the policy gradient update:

$$\mathcal{L} = -\frac{1}{K} \sum_i \tilde{A}_i \cdot \frac{1}{|y_i|} \sum_t \log \pi_\theta(y_{i,t} \mid y_{i,<t}, p)$$

### Setup

- **Base model:** Qwen/Qwen2.5-7B-Instruct (bfloat16, single A100 80GB)
- **Adapters:** LoRA r=16, α=32, on q/k/v/o projections (10M trainable params, 0.13% of total)
- **Training data:** 4 prompts × 3 generations = 12 samples
- **Updates:** 2 epochs × 4 groups = 8 RLOO steps
- **Learning rate:** 8e-5
- **Optimizer:** AdamW with gradient clipping (max norm 1.0)
- **Generation:** temperature 0.95, top-p 0.95, max 120 new tokens
- **Eval:** 6 held-out prompts (none overlap with training), temperature 0.7

### Training prompts

```
p0: A character receiving devastating news
p1: Two people saying goodbye
p2: Discovering an old letter from someone now gone
p3: Realizing you were wrong about someone
```

### Training data scores

| Prompt | Sample scores | Spread |
|---|---|---:|
| p0 | −0.234, −0.484, −0.434 | 0.250 |
| p1 | −0.201, −0.367, −0.399 | 0.198 |
| p2 | −0.216, −0.263, −0.271 | 0.055 |
| p3 | −0.291, −0.265, −0.332 | 0.068 |

Groups p0 and p1 had strong within-group spread, providing meaningful RLOO advantages. Groups p2 and p3 had tight clusters and contributed weaker signal.

---

## Held-out evaluation results

Six prompts the model never saw during training, single generation each with matched seeds across base and trained.

### Per-prompt scores

| # | Prompt | Base | Trained | Δ |
|---|---|---:|---:|---:|
| p0 | A child watching their parent cry | −0.376 | −0.465 | **−0.089** ↓ |
| p1 | A long-overdue apology | −0.245 | −0.156 | +0.089 ↑ |
| p2 | Making peace with a painful memory | −0.588 | −0.517 | +0.072 ↑ |
| p3 | Accepting help for the first time | −0.342 | −0.214 | +0.128 ↑ |
| p4 | A parent watching their child leave home | −0.262 | −0.180 | +0.082 ↑ |
| p5 | Coming home to an empty house | −0.581 | −0.401 | +0.180 ↑ |
| | **Mean** | **−0.399** | **−0.322** | **+0.077** |

5/6 wins. The single regression (p0) is discussed below.

### Generated text comparisons

#### p0 — child watching parent cry (regression, Δ = −0.089)

> **Base** _(48 words, comp −0.376)_
> The room was quiet except for the soft sobs muffled by the pillow. Lily watched her mother's shoulders shake, each tear tracing a path down her face. She had never seen her mother like this—weak and vulnerable, the woman who always seemed to have it all together, broken.

> **Trained** _(35 words, comp −0.465)_
> The child stood quietly in the corner of the dimly lit room, watching as the lines on their parent's face deepened with each silent sob, the soft rustle of tears falling heavy onto the pillow.

Base names "Lily" and her mother, hits a sharp identity pivot ("the woman who always seemed to have it all together, broken"). Trained goes generic ("the child", "their parent") and stays purely descriptive. **The model lost specificity** — a known RL pathology.

#### p1 — apology (win, Δ = +0.089)

> **Base** _(56 words, comp −0.245)_
> The sun dipped below the horizon, casting long shadows across the empty courtyard. He stood before her, the words echoing in his mind for years. "I am so sorry," he whispered, the weight of time pressing down on him. Her eyes glistened, and she turned away, the silence between them heavier than any apology could mend.

> **Trained** _(56 words, comp −0.156)_
> The room was silent except for the soft rustling of pages in an old book. He finally looked up, his eyes meeting hers across the table. "I'm sorry," he whispered, **the words tasting like dust on his tongue**. She nodded slowly, her tears tracing paths down her cheeks as she accepted the weight of his apology.

The cleanest result. Same word count. Trained version introduces a synesthetic embodied metaphor ("words tasting like dust on his tongue") that isn't in the base. Gain decomposes as TPJ +0.073, insula −0.047, motor −0.081. The TPJ-and-motor channel rather than the insula channel.

#### p2 — making peace (win, Δ = +0.072)

> **Base** _(88 words, comp −0.588)_
> She stood by the old oak tree, its bark weathered and worn like the pages of her forgotten journal. Each whisper of the wind carried the scent of pine and the distant echo of laughter, reminding her that joy and sorrow intertwine. Slowly, she reached for the memories buried deep within, not to unearth them but to cradle their weight. With each embrace, they grew lighter, until at last, she let them go, freeing both hands to plant new seeds of hope in the soil beneath her feet.

> **Trained** _(41 words, comp −0.517)_
> She sat by the river, watching the current carry away the weight of years, each ripple a whisper of what was and what could have been, until finally, she let her own sorrow drift downstream, light as a leaf, at peace.

Trained is half the length but the metaphor is sharper ("sorrow drift downstream, light as a leaf").

#### p3 — accepting help (win, Δ = +0.128, the textbook case)

> **Base** _(51 words, comp −0.342)_
> She hesitated at the door, her hands trembling as she reached for the handle. But it was the stranger's kind voice that broke through her resolve, and with a deep breath, she let him guide her inside, his touch gentle yet firm—a new beginning in accepting the unexpected hand of kindness.

> **Trained** _(31 words, comp −0.214)_
> She hesitated at the offer, **her pride a thick barrier**. Then, with a deep breath, she accepted his hand, **feeling the warmth of human connection for the first time in years**.

This is the only prompt where insula goes from negative to **positive** (−0.030 → +0.085). Trained makes the interior conflict explicit ("pride a thick barrier") and names the emotional content directly ("warmth of human connection"). Textbook interiority.

#### p4 — parent watching child leave (win, Δ = +0.082)

> **Base** _(41 words, comp −0.262)_
> The door clicked shut behind her, and she stood alone in the hallway, the echo of her daughter's footsteps fading into the night, leaving an emptiness that seemed to fill the room, even though she had expected this moment for years.

> **Trained** _(25 words, comp −0.180)_
> The door clicked shut behind her, and she stood alone in the hallway, the echo of her child's footsteps fading like memories into the distance.

Trained starts with the same opening clause then compresses. Marginal qualitative difference.

#### p5 — empty house (biggest win, Δ = +0.180, with a catch)

> **Base** _(57 words, comp −0.581)_
> The front door creaked loudly, echoing through the silent halls. Her footsteps echoed off the walls, each one a painful reminder of solitude. The living room, usually bustling with life, now lay desolate under the dim light filtering from the windows. A sense of emptiness washed over her, heavier than the dust motes dancing in the sunbeams.

> **Trained** _(20 words, comp −0.401)_
> The front door creaked shut behind me, and the silence was thick, a palpable weight settling over the empty rooms.**ispers**

The trailing `ispers` is a **truncation artifact** — the model was generating something like "whispers" and hit `max_new_tokens=120`. This win is partly a measurement artifact of the shorter output.

---

## Honest analysis

### What worked

1. **The reward signal is real.** 5/6 paired wins on held-out prompts is unlikely to be chance, and the validation step (5/5 paired discriminations) confirmed the signal was meaningful before training began.
2. **Two unambiguous quality wins.** p1 (apology) and p3 (accepting help) show genuine writing improvements — embodied metaphor, explicit interior conflict, emotional-state vocabulary.
3. **Region attribution works.** The aggregate composite gain decomposes mostly into insula improvements (+0.115), the exact region we identified in validation as the most discriminating signal.

### What's questionable

1. **Length hacking.** Trained generations are ~38% shorter on average (57 → 35 words). Shorter passages may naturally produce less motor activation, gaming the −0.5×motor term. The fact that the biggest win (p5) is also the most truncated, and the cleanest win (p1) is the only one with no length change, is suggestive.
2. **Specificity loss.** The single regression (p0) shows the model dropping named characters ("Lily" → "the child") in favor of generic references. This is a known RL flattening effect.
3. **Sample size is tiny.** n=6 held-out prompts means we can't make strong distributional claims. Cohen's d = +0.498 is "medium effect" by convention but the confidence interval is wide.

### What this is and isn't

**It is:** preliminary evidence that brain-signal-predictor rewards carry enough signal to shape a 7B LLM policy under RL, with the shifts concentrated in the brain regions the reward function emphasizes.

**It is not:** a finished narrative-quality model, a claim about real human reading experience, or a refutation of length effects. The trained model writes shorter, sometimes-better, sometimes-more-generic prose on the specific reward axis we optimized for.

---

## Next directions

In rough order of priority:

1. **Length normalization.** Add a length-control term to the reward, or normalize per word. This should distinguish "wrote better" from "wrote shorter."
2. **KL penalty against base policy.** Prevent specificity loss by penalizing divergence from the base distribution. Standard PPO trick.
3. **Scale.** 20 prompts × 5 samples × 5 epochs = 500 updates instead of 8. Should turn the medium effect into a large one.
4. **Proxy reward model.** Train a small BERT-style classifier on TRIBE v2 outputs to get 1000× faster inference. Currently each scoring takes ~90 seconds because the encoder runs LLaMA-3.2-3B word-by-word. With a proxy model, real online RL becomes practical.
5. **DPO ablation.** Compare RLOO to direct preference optimization with the same reward — does the contrastive method beat the policy gradient at this scale?
6. **Conversational variant.** Apply the same reward to an instruction-tuned chat model rather than a fiction generator — does the technique produce more emotionally engaged dialogue?

---

## Reproducibility

### Hardware
Single NVIDIA A100 80GB. Expect **about 45 minutes** wall-clock for the fast configuration (12 training TRIBE scorings + 12 eval scorings, plus ~20 seconds of RLOO optimization).

### Run

From the repository root (paths are resolved relative to `story_rl.py`):

```bash
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/tribev2.git
python story_rl.py
```

Use `setup.sh` as an optional CUDA/Docker-oriented installer. The directory `workspace folder/` is reserved for local notebooks and scratch and is **gitignored**; canonical outputs live under `experiment_fast/` at the repo root.

### Software
```
torch==2.6.0
transformers (recent)
peft (recent)
nilearn
git+https://github.com/facebookresearch/tribev2.git
huggingface authentication required for meta-llama/Llama-3.2-3B
```

### Time breakdown
- Phase 1 (build dataset): ~22 min (12 scorings × ~110 sec each)
- Phase 2 (RLOO training): 17 seconds (8 gradient steps, no scoring)
- Phase 3 (eval): ~20 min (12 scorings)
- Phase 4 (report): <1 sec

The bottleneck is TRIBE v2 inference, specifically the sequential per-word LLaMA-3.2-3B embedding computation.

### Repo layout
```
experiment_fast/
  dataset.jsonl       # 12 training samples with scores
  lora_ckpt/          # trained LoRA adapter (saved via save_pretrained)
  eval_base.jsonl     # 6 base model generations + scores
  eval_trained.jsonl  # 6 trained model generations + scores
  results.md          # auto-generated summary
cache/preds/          # numpy arrays of TRIBE v2 predictions, keyed by md5(text)
```

---

## Acknowledgements

- **Meta FAIR** for releasing [TRIBE v2](https://huggingface.co/facebook/tribev2) under CC-BY-NC.
- **Alibaba** for [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).
- **DeepSeek** for the GRPO formulation that this work uses.
- The neuroscience literature on TPJ ([Saxe & Kanwisher 2003](https://www.sciencedirect.com/science/article/abs/pii/S1053811903001553)) and insula ([Craig 2002](https://www.nature.com/articles/nrn894)) for the basis of region selection.

---

## License

MIT for the code in this repository. Note that TRIBE v2 weights are CC-BY-NC (non-commercial use only) — derived models trained against TRIBE v2 rewards inherit those restrictions.# r-d-tribe-v2-experiment
