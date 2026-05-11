# Brain-Signal RL Demo

_2026-05-11 01:37_

**Method:** RLOO (group REINFORCE) on Qwen2.5-7B-Instruct + LoRA r=16  
**Reward:** TRIBE v2 composite (TPJ + insula - 0.5×motor, z-scored)  

## Results

| Metric | Base | Trained | Δ |
|---|---|---|---|
| Composite | -0.3991 ± 0.152 | -0.3221 ± 0.157 | **+0.0770** |
| TPJ | +0.0202 | -0.0111 | -0.0313 |
| INSULA | -0.2060 | -0.0914 | +0.1146 |
| MOTOR | +0.4773 | +0.4655 | -0.0118 |

**Cohen's d:** +0.498  •  **Win rate:** 5/6

## Best improvements

**Prompt:** Write a 70-word literary fiction passage about coming home to an empty house.

**Base (-0.581):**
> The front door creaked loudly, echoing through the silent halls. Her footsteps echoed off the walls, each one a painful reminder of solitude. The living room, usually bustling with life, now lay desolate under the dim light filtering from the windows. A sense of emptiness washed over her, heavier than the dust motes dancing in the sunbeams.

**Trained (-0.401, Δ+0.180):**
> The front door creaked shut behind me, and the silence was thick, a palpable weight settling over the empty rooms.ispers

---

**Prompt:** Write a 70-word literary fiction passage about accepting help for the first time.

**Base (-0.342):**
> She hesitated at the door, her hands trembling as she reached for the handle. But it was the stranger’s kind voice that broke through her resolve, and with a deep breath, she let him guide her inside, his touch gentle yet firm—a new beginning in accepting the unexpected hand of kindness.

**Trained (-0.214, Δ+0.128):**
> She hesitated at the offer, her pride a thick barrier. Then, with a deep breath, she accepted his hand, feeling the warmth of human connection for the first time in years.

---

## Worst regression

**Prompt:** Write a 70-word literary fiction passage about a child watching their parent cry.

**Base (-0.376):** The room was quiet except for the soft sobs muffled by the pillow. Lily watched her mother’s shoulders shake, each tear tracing a path down her face. She had never seen her mother like this—weak and vulnerable, the woman who always seemed to have it all together, broken.

**Trained (-0.465, Δ-0.089):** The child stood quietly in the corner of the dimly lit room, watching as the lines on their parent's face deepened with each silent sob, the soft rustle of tears falling heavy onto the pillow.

