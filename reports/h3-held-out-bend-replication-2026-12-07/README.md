# Fresh replication of Can transfer to a held-out bend profile

In 128 fresh Can episodes, the object-centered selector's advantage over the
absolute-coordinate selector was **8.20 percentage points smaller** on the
held-out S-bends than on the seen lateral pulses (95% paired interval for
held-out minus seen **[−14.26, −2.34] pp**). This tests transfer of the
representation advantage. Both selectors use the same branch supervision.

| Actions | Native | Absolute coordinates | Object centered | Centered minus absolute, 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Seen pulses | 66.4% | 69.1% | 75.6% | +6.45 pp [+2.54, +10.74] |
| Held-out bends | 66.4% | 65.4% | 63.7% | −1.76 pp [−6.05, +2.34] |

The [original 64-episode experiment](../h3-held-out-bend-2026-12-06/README.md)
gave a −7.81 pp estimate for the same change in advantage
[−17.19, +0.78]. The two cohorts remain separate.

## Protocol and interpretation

Freeze the original Can policy, both geometry ensembles, decision step 40,
and seen/held-out candidate banks. Use fresh seeds 70900–71027 and four
matched continuation streams for each of nine unique candidate commands.
The primary comparison is held-out minus seen object-centered advantage.
Average futures within each source and resample the 128 paired sources.
All sources were eligible, all 4,608 main rollouts completed, and eight
reversed-order replays passed on four sources. The Windows CPU run finished
at 07:11 Eastern on December 7 after about eight hours.

A secondary simulator-informed check chose on two futures and evaluated on
the other two, averaging all six directed splits. Gain over native was
**+8.33 pp** on seen pulses and **+3.52 pp** on held-out bends. This shows
less observed opportunity in the held-out bank under this procedure. It
does not identify how much of the transfer gap is due to the candidate bank
or to learned scoring.

## Reproduction

From the repository root, set `GEOMETRY_BUNDLE`, `H2_ASSETS`, and
`DIFFUSION_POLICY_SOURCE` to the paths documented in the
[original study](../h3-held-out-bend-2026-12-06/README.md#reproduction).
Pass the [frozen replication config](../../configs/h3_held_out_bend_replication_2026-12-07.json)
to the runner, then build the replication summary from its episode results.

```bash
protocol=configs/h3_held_out_bend_replication_2026-12-07.json
report=reports/h3-held-out-bend-replication-2026-12-07
run=runs/h3-held-out-bend-replication

mkdir -p runs
python scripts/run_h3_held_out_bend.py --protocol "$protocol" --output "$run" \
  --geometry-bundle "$GEOMETRY_BUNDLE" --assets "$H2_ASSETS" \
  --policy-source "$DIFFUSION_POLICY_SOURCE"
python "$report/verify_results.py" "$protocol" "$run/results.json" \
  --write-results "$run/replication-results.json"
```

The run was collected with the original runner at local revision `cc3d490`,
using the replication config through a workspace launcher. The repo option
passes the same config through the public runner interface.

[Episode-level results](results.json) contain the frozen choices and
terminal outcomes. Run `python "$report/verify_results.py" "$protocol" "$report/results.json"`
to check the published replication estimates directly. The
[verification receipt](verification.json) records those checks. Raw
trajectories and model assets are retained outside Git.
