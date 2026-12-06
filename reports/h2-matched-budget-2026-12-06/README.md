# H2 with a common transition cap and a fresh Can test bank

## Frozen comparison

Train two matched 126-feature MLP ensembles for the same 300 BCE updates per
member. The independent-state arm uses one policy-sampled action per
state. The paired arm uses the native action and two policy samples per
state. Both use the same model initialization seeds, architecture, optimizer,
normalization procedure, and 24,000-transition cap per fit.

The training allocations replay data acquisition on the archived Can
development bank. Each admitted source pays for the 40-step prefix once,
followed by the recorded continuation cost of the selected actions. Before
each group, reserve enough of the cap for its maximum possible cost. The
allocation order and one-action slot assignment are independent of outcomes.
The final unspent balance can differ by arm because a whole group must fit.
Record transitions charged, labels, unique states, and unused budget.

The training bank uses development seeds 7000–7031 and 8000–8127. The new
evaluation uses 64 disjoint Can seeds 70600–70663, with two excluded engineering
seeds starting at 70590. The collector uses exact nominal replay, order checks,
one continuation per candidate, and the same fixed policy and three candidates
as the archived bank. Write the model freeze before engineering and scientific
collection. The primary comparison is paired-arm minus independent-state-arm
terminal success, with a paired interval over the 64 fresh episode seeds.

This protocol estimates the effect of different acquisition allocations
replayed on an existing training bank. The outcome comparison uses fresh
simulator data. The inference interval reflects variation across test states
conditional on the frozen fits.

## Run

Use the verified H2 release as the input root. Fit with
`scripts/run_h2_fresh.py --assets ASSET_ROOT --output NEW_RUN --fit-only`.
For simulator evaluation, pass `--policy-source PINNED_DIFFUSION_POLICY_CHECKOUT`
and omit `--fit-only`. Use the Can simulator environment from
`requirements/baselines.txt` and a new output directory. The engine writes
`models/model-freeze.json`, `engineering.json`, a raw and audited test bank,
and a final `results.json` when all test seeds have verified.
