# Matched object-centered geometry pilot

Authorized October 31 and executed November 1, 2026. The prior diagnosis found repeatable within-snapshot action effects but weak transfer across nearby recorded features. This pilot tests whether making object-relative translations explicit improves the learned state–action relation under a matched training recipe. It uses only the existing 128 training sources 28000–28127 and 32 reused development sources 28200–28231, five fixed world-x corrections and eight continuations per correction. No old test outcomes or new simulation.

## One change with an information-matched control

Both arms receive the same frozen 64-dimensional nominal-history context, current object world xyz O, current gripper end-effector world xyz E, nominal eight-step xyz chunk A0, and candidate correction A−A0. Only existing pre-action observations and plans are used. In each 23-dimensional observation, object world position is columns 0:3 and end-effector world position is 14:17; the current observation is the second frame in the last query's 46-coordinate history. Verify these semantics from the pinned adapter and robosuite source, and check the recorded gripper-relative object position against the quaternion-based transform. No simulator-only state is fed to either head.

The raw observations already contain relative pose information, available indirectly through the frozen history encoder. This pilot tests direct access and parameterization; it does not introduce a new sensor. Both new arms get the same direct positions, so their comparison isolates the parameterization. Historical context-only heads have fewer inputs and 11,457 parameters; changes relative to them cannot be attributed solely to geometry.

Let s=0.01 m, and use training-only position means. Write o=(O−mean(O))/s, e=(E−mean(E))/s, n=(A0−mean(A0))/s, and r=(A−A0)/s. The arms are:

- Absolute control: [context, o, e, n, r].
- Object-centered: [context, o, e−o, n−repeat(o,8), r].

Object-centered relationships retain world-axis orientation; there is no rotation into an object body frame. The nominal plan relative to the object plus r gives the candidate plan relative to the object. The object world anchor and frozen context are retained: the continuation policy and target bin need not be translation invariant. The relative blocks, not the entire score, are invariant to a common translation of object, gripper and plans with fixed normalizers.

This is an invertible linear coordinate transformation on the normalized inputs, with equal physical scales and information. Each head is MLP(118,64,64,1), exactly 11,841 trainable parameters. For each seed, initialize the absolute head once, then transform its first-layer object-position weights as Wobj_centered = Wobj_absolute + Weef_absolute + sum_j Wnominal_absolute[j]. All other weights and biases remain unchanged. Thus initial functions and representable function classes match. The intended difference is the coordinate-dependent optimizer trajectory; this pilot does not claim added expressivity or enforced invariance of the whole score.

## Fixed fitting and evaluation rules

Exactly six fits, two arms × seeds 11/22/33, retaining every member. Same frozen parents and contexts, objective (BCE plus unit-weight nominal-relative probability-difference MSE), 2,000 full-batch updates, AdamW lr 1e-3, zero weight decay and clip norm 5. Reuse the verified fixed-budget trainer unchanged. Save updates 0,1,10,50,100,250,500,1000,2000. Compute all development metrics after sealing all six training fits. No early stopping, selected checkpoint, discarded member, extra representation or extended budget. The reported endpoint is always 2000, even if earlier curves look better.

Primary exploratory comparison: object-centered minus absolute ensemble development action-difference MSE at update 2000. Lower is better. Ensembles average all three success logits; exact ties prefer nominal. Report full training/development curves, each member, action-effect RMS, pair concordance with source/pair/tie denominators, choices, and descriptive selected versus nominal success. The 32 development sources have been reused, so no confirmatory intervals or fresh-test utility claims. Eight futures per action are nested under sources, not independent episodes.

The earlier fixed-budget results may be shown only as historical context. The new direct state inputs, parameter count and initialization differ; only the two new arms form the matched geometry comparison. No result is required to be positive. Do not change the representation or training after inspecting the outcomes.

## Verification, limits and resources

Before fitting, test physical extraction, invertibility, common-translation behavior, equal capacity, equal initial functions and the gradient chain rule under the first-layer basis transformation. Verify all read input hashes and complete IDs. Preserve both frozen source and raw outputs. Independently reconstruct the features from raw arrays and original parent models; check observation-frame geometry, training-only means, all 54 checkpoints, initial transformation, input/source/model hashes, six exact update counts and separately recomputed metrics. The protocol is bounded to this one representation comparison; it does not establish rotation/contact invariance or generalization to other action families.

Local one-thread computation with a ten-minute supervisor cap; no GPU, simulator or new cluster job. Update RESEARCH_PROGRESS.md with the outcome and limitations. A fresh evaluation or new scientific variant requires a separate protocol; none is launched here.
