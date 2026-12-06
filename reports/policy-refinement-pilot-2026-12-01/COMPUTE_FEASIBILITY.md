# Deadline feasibility: ICE, Colab and local execution

Checked December 6, 2026, 18:06 Eastern. Deadline interpreted as December 7 at 23:59 Eastern.

**Keep the current ICE allocation.** Job 7595720 actually started at 17:32:59 on an L40S with 12 CPUs / 64 GiB RAM. Controller/platform checks, native 4/8-future parity, exact full-horizon replay/order and full-cohort runtime/storage gates passed. Three development sources are complete; fresh-source collection has not started at this snapshot. This is execution progress, not a scientific conclusion.

The gate projected 22,739.5 seconds from approximately 17:57, including 1.5× runtime margin and 1,800 seconds for the node audit: about00:16 on December 7. Removing only the runtime margin gives about 22:19 on December 6. Plan for download and local verification around 00:30–02:00 December 7, conditional on all checks passing. The actual Slurm cutoff is01:11; the supervisor has its separate 120-second shutdown reserve. This leaves most of December 7 for interpretation and writing if execution succeeds. [Status and gate receipt](status-started-20261206.json).

| Route | Evidence and estimate | Decision |
|---|---|---|
| Current ICE | Already allocated; unchanged engineering and runtime/storage gates passed | Best current route; no purchase or migration |
| Local Mac/MPS | 22.147 h total uninflated; 32.9705 h with required runtime margin | Technically plausible, but unreliable for tomorrow midnight and outside current remaining execution allowance |
| Paid Colab | Roughly 1–3 h to adapt/test orchestration, then hardware-specific engineering and full run | Possible backup; allocated hardware and timing must be verified first |

Local timing is based on the 14-core / 24 GiB Mac and Apple GPU / MPS, not CPU-only execution. The detailed projection is 18.748 h science + 2.899 h engineering + 0.5 h audit; the conservative formula is 1.5 × (science + engineering) + 0.5 h. It is not a measured full run. The existing full-horizon selected-action tests passed, but do not substitute for a complete 18-candidate bank gate. Local free disk is about 186.5 GiB. See `runs/policy-refinement-2026-12-06-repair/local-runtime-projection.json` and `local-integration-verification.json` in the original local checkout.

Colab requires about 15.5 GB input/checkpoint downloads before packages, more than 60 GiB temporary free space and the 12 GiB output budget. Prior host memory reached 33–40 GiB, so an approximately 64 GiB high-RAM allocation with an A100-class GPU is a defensible target. Ordinary low-RAM GPU access is not enough evidence. The current Slurm/Lustre/module launcher and hard-coded quota check need a portable equivalent, with a recorded new orchestration identity and unchanged scientific code/protocol, replay, storage and budget criteria. Completed sources support hash-bound resume; an interrupted incomplete source requires recovery rather than overwrite.

A rough purchase allowance is $20–50, not a guaranteed job quote. A September 2026 US price review reports $9.99 / 100 compute units pay-as-you-go, $9.99/month Pro, and $49.99/month Pro+. The official checkout currently requires sign-in, so current account/region pricing was not verified. Actual unit consumption depends on the assigned runtime. Google's FAQ confirms paid GPU/high-memory access remains subject to availability; general sessions are at most 12 hours, and Pro+ supports up to 24 hours continuous execution with sufficient units. These limits make Colab a contingency rather than a deadline guarantee. No purchase, extra allocation, duplicate run, budget increase or experiment change was made.

Sources: [Google Colab FAQ](https://research.google.com/colaboratory/faq.html), [official checkout](https://colab.research.google.com/signup), [dated US price comparison](https://gpuperhour.com/blog/google-colab-alternatives).
