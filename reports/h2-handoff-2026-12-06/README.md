# H2 teammate handoff

The complete existing-data bundle is uploaded and independently verified. It supports investigation of whether paired action-outcome supervision improves action selection relative to natural-rollout supervision under matched conditions.

[Download the draft release](https://github.com/yluo5820/DML/releases/tag/untagged-ce19959132e52f8ab11b). Accept the DML write-collaborator invitation and sign into GitHub first. The 560 MB archive is a release attachment, outside Git history.

Start with [ready-to-forward instructions](TEAMMATE_INSTRUCTIONS.txt), [the complete handoff guide](HANDOFF.txt), and [offline training recipes](TRAINING.txt). The archive contains a self-contained source snapshot; use a new extraction directory rather than overwriting ongoing work.

```bash
gh release download h2-artifacts-2026-12-06 --repo yluo5820/DML --dir h2-download
cd h2-download
shasum -a 256 -c SHA256SUMS
tar -xzf dml-h2-full-2026-12-06.tar.gz
cd DML-H2
python3 VERIFY_H2.py
```

Included: 1,536 natural rollouts; 448 physical branch sources and 1,920 candidate trajectories; original GRUs, paired/BCE critics and exploratory models; compact arrays, raw snapshots/proposals and study receipts; DML source; and the frozen policy with restorable pinned upstream source. All 14,410 packaged files passed hash verification; the downloaded archive matches the local checksum and GitHub digest. See [data completeness](data-completeness.json), [download verification](download-verification.json) and [delivery receipt](delivery.json).

The natural GRUs use 127D causal histories and failure labels; the compact paired MLP arrays use 126D features and success labels. Direct paired-GRU training needs a causal input adapter. Preserve split roles, including the historical test-to-development reclassification, and keep future observations out of decision inputs. The supplied artifacts do not constitute a completed matched-cost H2 result. A new confirmatory study needs a frozen evaluation plan and fresh sources.

The unrelated 2.27 GB RND/logpZO checkpoint set and installed environments are excluded. The supplied CPU workflow is scoped to the natural GRUs and paired MLP critics. No new training or simulation was run for this handoff.

## Additional geometry input bundle

The same draft release now also contains `geometry-fresh-2026-11-01-inputs.tar.gz` (1.87 MB), independently downloaded and checksum verified. It restores the 13 original model/input files to `runs/geometry-fresh-2026-11-01-inputs/`. See the [download and restoration instructions](../geometry-fresh-2026-11-01/INPUTS_HANDOFF.txt) and [delivery verification](../geometry-fresh-2026-11-01/inputs-handoff-20261206.json). This is a separate attachment; the original H2 archive is unchanged. The geometry input bundle contains frozen models and development references, not fresh evaluation rollout banks.
