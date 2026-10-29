# Baselines and their sources

The previous ICE experiment used four detector scores from three frameworks. The new constructive experiment retains diffusion loss and adds matched supervised critics. These are adaptations to the frozen low-dimensional Can policy, not reproductions of the papers' complete benchmarks.

| Method | Previous experiment | Current constructive experiment | Source |
|---|---|---|---|
| Original policy action | Nominal decision baseline | Nominal decision baseline | Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023; https://arxiv.org/abs/2303.04137 |
| Expected diffusion loss | Failure monitoring and candidate ranking | Candidate ranking and nominal failure-AUROC diagnostic | Lee, Kang and Kuo, *Diff-DAgger: Uncertainty Estimation with Diffusion Policy for Robotic Manipulation*, ICRA 2025; https://arxiv.org/abs/2410.14868 |
| Joint observation/action RND | Monitoring and candidate ranking; seeds 11/22/33, budgets 600/3,000/10,000 updates | Not included in the frozen current comparison | Xu et al., *Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies* (FAIL-Detect), RSS 2025; https://arxiv.org/abs/2503.08558 |
| logpZO | Observation-only monitoring | Not included | Same FAIL-Detect paper and released implementation: https://github.com/CXU-TRI/FAIL-Detect |
| STAC / temporal MMD | Monitoring consistency across replanning times | Not included | Agia et al., *Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress* (Sentinel), CoRL proceedings, PMLR 2025; https://proceedings.mlr.press/v270/agia25a.html |
| Uniform random candidate | Expected success within the six-candidate bank | Expected success within the three-candidate bank | Experimental control |
| Best candidate in hindsight | Outcome-informed opportunity bound | Outcome-informed opportunity bound | Diagnostic control; not deployable |
| Binary-only action critic | Not included | Three-member ensemble, with and without a validation-selected gate | Project-defined supervised control |
| Binary plus same-state pairwise action critic | Not included | Proposed three-member ensemble, with and without the gate | Project prototype, not a reproduction of a separately claimed novel algorithm |

RND measures prediction error against a fixed random target network. logpZO uses the released flow-based observation novelty score; that wrapper returns a squared transformed-observation norm, not an exact log likelihood. STAC compares sampled action distributions across replanning times. Neither logpZO nor STAC natively provides an arbitrary-candidate score at a fixed state, so they were not action selectors in the previous table.

The implementation uses Diff-DAgger's diffusion-loss component, not its interactive DAgger loop, and Sentinel's consistency component, not its VLM progress monitor. The Can checkpoint leaves one overlapping future xyz slot for the STAC adaptation.

The current critics learn from both successful and failed branch outcomes. Earlier RND/logpZO fitting used successful data alone. Consequently, beating those detectors would mix the effect of additional supervision with the learning objective. The matched binary-only critic uses exactly the same data, architecture, initializations and sampling schedule as the pairwise critic, providing the key comparison for the extra ranking objective.

The current bank contains the nominal chunk and two additional samples from the frozen policy. The previous main experiment also included three hand-edited chunks. Compare selectors within each common cohort/bank; raw percentages across the two experiments do not isolate a method effect.
