# Four slides for a three-minute experiment update

Use these four slides only. No title slide or backup slides are needed. The text under **Slide text** is ready to paste into PowerPoint. Timing totals three minutes. The two experiments use different test cohorts and action families.

## 1. Testing whether failure scores can guide interventions — 35 seconds

**Slide text**

- Panda Can manipulation in MuJoCo, using a fixed Diffusion Policy.
- At 2 seconds, score alternative action chunks and execute one 0.4-second chunk.
- Resume the original policy and compare success from the same starting state.

**Question: Can a failure score help choose a better action?**

**Say**

“We built a controlled intervention test in the Panda Can task. We keep the robot policy fixed. At one decision point, we compare alternative short action sequences from exactly the same simulator state. After that short intervention, every branch resumes the original policy. This separates the usefulness of the score from changes to the robot policy itself.”

**Visual:** [Actual simulation still](../presentation-detector-2026-10-29/demo/same-source-state.png). Caption: “Actual Panda Can simulation.”

**Notes/source:** Reduced gripper friction makes the task challenging. The deadline is 20 seconds. [Local protocol](../presentation-detector-2026-10-29/README.md). Base policy: [Diffusion Policy](https://arxiv.org/abs/2303.04137).

## 2. Initial pilot: selecting among policy samples — 45 seconds

**Slide text**

256 fresh test states, three chunks sampled from the same policy.

| Selection rule | Success |
|---|---:|
| Original policy action | 57.0% |
| Random choice, expected | 56.0% |
| Learned failure score | 62.9% |

**Gain: +5.9 percentage points, 95% interval [+0.4, +11.3].**

Exploratory result within this sampled candidate bank.

**Say**

“In the first pilot, the alternatives were the original chunk and two additional samples from the same policy. A learned action-conditioned failure score selected among them. Success increased from 57 to about 63 percent across 256 fresh states. Random selection did not improve performance. This shows some utility for the intervention framework. But it only tests selection among policy samples, with one measured future per candidate. It does not yet show that the score can reliably guide a more general action search.”

**Visual:** [Compact policy-sampling chart](three-minute-visuals/slide2_policy_sampling.png), or the three-row table.

**Notes/source:** The learned score is the predictive GRU, trained on natural rollout outcomes with an auxiliary state-prediction objective. Its advantage over the matched temporal GRU was inconclusive. There were 32 rescues and 17 lost successes. [Verified exploratory results](../presentation-action-utility-2026-10-29/RESULTS.md).

## 3. Paired supervision did not improve action ranking — 55 seconds

**Slide text**

Five smooth x-direction corrections, eight futures per correction, 64 fresh test states.

| Selection rule | Success |
|---|---:|
| Original policy action | 61.1% |
| Standard success/failure training | 60.2% |
| Same data + action-difference loss | 60.2% |

- The extra loss targets which correction improves success over the original action.
- Both trained selectors chose identically on all 64 test states.

**No improvement from the extra loss in this pilot.**

**Say**

“We next used a more controlled action family: five strengths of one smooth position correction, rather than unrelated modifications. We measured eight continuation futures per action. Two matched models trained on exactly the same branch data. One predicted success or failure; the other also learned an explicit difference target between each correction and the original action. On 64 fresh test states, both models made identical choices and achieved about 60 percent success, compared with 61 percent for the original policy. So the additional supervision did not fix the ranking problem in this pilot.”

**Visual:** Use the three-row table. Label this as a separate experiment from slide 2.

**Notes/source:** 128 training states and 32 model-selection states precede the 64 test states. The 512 test futures are nested within those 64 independent states. P minus nominal is −0.98 pp [−9.57, +7.81]. P and B choose full negative x at 63 states and full positive x at one. Identical observed choices do not prove population equivalence. [Verified paired-supervision results](../paired-supervision-2026-10-29/RESULTS.md).

## 4. Learning to select useful corrections remains open — 45 seconds

**Slide text**

Same correction family and test states:

| Selection rule | Success |
|---|---:|
| Original policy action | 61.1% |
| Selection using extra simulator rollouts | 72.7% |

**Gain: +11.5 percentage points, 95% interval [+5.7, +18.0].**

- Choose using four futures and evaluate on four separate futures, then swap halves.
- This diagnostic requires extra simulator outcomes at each test state.

**Takeaway: predicting failure and ranking interventions need separate evaluation.**

**Say**

“The correction family does contain useful choices. If we use four simulator futures to choose a correction and separate futures to evaluate it, success rises to about 73 percent. This is a diagnostic that needs extra simulation, so it is not a learned controller we can directly deploy. Our initial conclusion is that predicting failure and ranking interventions require separate evaluation. The open problem is learning the relative effects of actions well enough to make those choices without extra test-state rollouts.”

**Visual:** [Compact correction-results chart](three-minute-visuals/slide4_correction_results.png), or the two-row table. The chart repeats the learned-selector results to contextualize the simulator diagnostic.

**Notes/source:** Split-half simulator comparison: +11.52 pp [+5.66, +17.97], source-cluster bootstrap, with 74 rescued and 15 lost futures. This does not establish that the learned model's available features are sufficient to identify those corrections. All results remain limited to one task, policy and friction condition. [Verified controls](../paired-supervision-2026-10-29/RESULTS.md). Research work remains paused.
