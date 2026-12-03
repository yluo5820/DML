# Cluster storage review — November 1, 2026

The user requested storage cleanup before submitting the Mulligan pilot, including inspection of VLM and other project folders. **Recovered 3.88 GiB using only regenerable package-download files. No research artifacts were removed.**

## Completed cleanup

| Storage pool | Removed files | Allocated space recovered | Verified free quota afterward |
|---|---:|---:|---:|
| Project storage: VLM pip download cache | 168 | 2.88 GiB | 3.87 GiB |
| Home: Conda compressed installer archives | 535 | 1.00 GiB | 2.49 GiB |

Exact removed bytes: **4,168,359,936**. Free space comes from user quotas, not filesystem-wide `df` availability. Project quota has 974,365 of 1,000,000 inodes in use; avoid unnecessarily large file counts. Home quota can change as the active VLM evaluation writes results.

Removed only regular, singly linked files with recorded ownership, exact absolute paths, inode, size and modification time. Pip files were last modified September 24 or earlier; Conda archives June 16, 2025 or earlier. Rechecked identities before unlinking each file. Conda cleanup removed only `.conda`/`.tar.bz2` files directly inside its package cache; extracted packages and metadata remain. Future installations may need to download those archives again.

Manifests and completed receipts are adjacent to this report. Both installed Python executables still answer version checks. VLM evaluation **6745492** remained RUNNING and comparison **6745493** remained PENDING on its dependency. Neither job was changed. Those status/version checks do not constitute a full environment or model regression test.

## Larger folders inspected and retained

| Location/category | Measured size | Assessment |
|---|---:|---|
| VLM Hugging Face base-model cache | About 19 GiB total | Includes SpatialEvo 7.6 GiB, LFM2.5 3.0 GiB, and SmolVLM2 8.4 GiB. SpatialEvo/LFM belong to the current evaluation. SmolVLM2 is not referenced by the two current job entry points and could be re-downloaded if its cached weights were removed; all retained here. |
| Home `vlm-continuations` | About 7.9 GiB | Includes results, selected adapters and resume checkpoints; not all redundant. |
| VLM `training.pt` files within those campaigns | 4.47 GiB across 29 files | These preserve optimizer/RNG training state. Latest endpoints and selected checkpoints require explicit retention; deleting old states sacrifices historical resumption unless first archived. They are not disposable download caches. |
| Home DML initial Can training | About 6.5 GiB | About 6.4 GiB in fitted baseline checkpoints. The inspected `budget-600/RND-11.pt` has link count 2 and shares storage with another name. Apparent copies cannot be summed as independent reclaimable bytes. Retained. |
| Project `public-datasets` | About 27 GiB | Shared dataset/model export packages, including CLEVR and PGM exports. Retained; availability to other users was not assessed. |
| Home Anaconda installation | About 12 GiB before archive cleanup | Installed environment retained. Only its approximately 1 GiB compressed download archives were removed. |
| Project VLM installed environment | About 5.5 GiB | Used by current jobs; retained. |

The two broad recursive directory scans were deliberately stopped after several minutes waiting on filesystem metadata. Their partial listing is saved and labeled incomplete. Targeted cache/checkpoint/output inventories and quota readings above completed. This is not a complete duplicate-content audit of all benchmark images or an assertion that every unlisted folder is needed.

## Pilot status

No Mulligan job or scientific cohort has started. The new headroom improves feasibility of the already planned persistent outputs; temporary runtime/model downloads should still live on the compute node. Full-horizon CUDA replay, final execution checks and the measured whole-cohort time/storage gate remain required. No previous experiment directory, frozen checkout, model weight, dataset, result or running job was deleted or modified.
