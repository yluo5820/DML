### Method Design and Mechanism Expert Round 2

#### Key Judgments

The Chair’s questions can be resolved with one restricted action family and a fully specified comparison. The following is a **proposed engineering specification**, not an established implementation or optimal design. Its purpose is interpretable scientific learning; positive headroom is unnecessary.

#### Main Problems / Opportunities

**1. Execution and randomness contract.** At a chunk boundary, ingest the current observation once, generate nominal A₀ once, and retain the resulting policy memory. Fork alternatives from that same physical/controller state and policy memory. Execute eight absolute position/rotation/gripper commands, one per control step, stopping early only for the common termination rule. Preserve the original episode deadline; admit start times with eight steps remaining. After each step, append the actual returned observation, and executed action if required, exactly once. Advance policy memory through an observation-ingestion operation without generating replacement commands. Discard any remaining cached chunk after intervention; request fresh continuation actions from actual history. Nominal follows this identical protocol. Verify that this observation-ingestion schedule matches the backend before freezing it; otherwise specify its supported cadence explicitly and test nominal equivalence.

Exact replay restores recorded random states. Repeated evaluation restores the same nonrandom snapshot and assigns independently seeded future environment and policy streams, separate from optimizer proposal randomness. Pair candidates using the same stream identifiers within each repetition; verify the coupling rather than assuming identical seeds guarantee aligned draws. Keep reevaluation streams separate from discovery. If dynamics and continuation are deterministic, evaluate each distinct branch once: duplicates add no probability information. These branches measure q(x,A), not the hidden-state average Q(h,A).

**2. One map and score interface.** Use z∈[−1,1]³ and pⱼ(z)=pⱼ⁰+bⱼDz, j=1,…,8, where bⱼ=sin²(πj/9), D contains three physical displacement limits, and rotations/gripper remain nominal. This smooth, fixed envelope defines a three-dimensional continuous correction; z=0 recovers A₀. The diagnostic slice is z=αeₖ with α∈{−1,−½,0,½,1}; select axis k from a geometric hypothesis before outcomes.

The score receives the same permitted history h and the complete candidate eight-by-ten absolute policy representation, with the model’s frozen coordinate order, rotation encoding, and normalization. Preserve nominal rotation encodings instead of perturbing them. Declare any required deterministic adapter before testing; an incompatible checkpoint is an interface gap, not permission to invent a new trained scorer. A history-only score cannot rank these candidates. Call the output an intervention score: useful ranking requires neither probability calibration nor the unproven uniform-error bound.

**3. Complete bounded comparison.** Provisional defaults: 16 score queries per method, including A₀. Nonadaptive sampling uses 15 draws from N(0,0.5²I), restricted to the admissible region. CEM uses three batches of five, starting from that same distribution. Its first batch can share proposal draws with the nonadaptive method. Each update uses that batch plus the cached incumbent; two elite units determine weighted mean and diagonal variance. Candidates tied at the elite boundary share fractional weight. Skip updates when all pool scores tie. Blend old and elite means/variances with weight 0.5; clamp coordinate standard deviations to [0.1,1]. Update after batches one and two only. Nonfinite scores stop the comparison as an interface failure.

Reject inadmissible proposals without scoring; cap attempts at 100 per slot, then use cached nominal as that slot’s fallback. Record failures and actual queries; both methods have the same cap, without pretending failed proposals are fresh information. Reject nonfinite commands, workspace violations and prescribed command-change violations; do not silently clip. Retain the best scored incumbent, initialized to nominal; replace only on strict score improvement, resolving other ties by earliest proposal. Execute that incumbent without further tuning.

#### Agreements or Disagreements

I agree with Round 2 narrative: a predicted/observed mismatch alone does not establish adaptive exploitation. The matched nonadaptive comparison is necessary. Nominal retention supplies a fallback, not a safety guarantee.

#### Concrete Recommendations

Before freezing, inspect controller units, frames, workspace/command limits, internal clipping, conversion consistency, and policy-memory/cache semantics. Set D and admissibility from those findings; no defensible centimeter limits are established here. Repair execution discrepancies; for unresolved outcomes choose one measurement change; retain local effects or equality; investigate adaptation only through matched comparisons. None requires a positive gain.
