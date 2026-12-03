### Method Design and Mechanism Expert Round 1

#### Key Judgments

The first method contribution should be a well-defined intervention experiment. A coherent action map and continuation contract matter before choosing CEM. Simulator rollouts can diagnose whether that experiment has measurable action effects; they cannot automatically certify either the learned score or an optimizer.

#### Main Problems / Opportunities

1. **Define two targets and one execution contract.** Let x contain the restored physical, controller, and policy state; let h contain only information available to the score. Define q(x,A) as success probability under the specified future randomness, and Q(h,A) as its average over states compatible with h. Repeating branches from one x estimates q, not Q. Specify the intervention start, exactly eight executed commands, fixed episode deadline, termination rule, and continuation restart. Policy memory must incorporate the observations actually produced by the intervention under an explicit update schedule; cached nominal actions and diffusion samples require a stated retain/discard rule. Nominal execution must follow the same protocol. Otherwise the treatment changes more than A.

2. **Separate replay randomness from evaluation randomness.** Exact replay restores every recorded random state. Independent repetitions restore the same nonrandom snapshot but assign a new, documented future random stream. Separate proposal randomness from continuation and environment randomness. Within a repetition, shared random draws across candidates can improve comparison precision when the coupling is implemented consistently; repetitions must use independent streams. Verify which stochastic sources actually affect outcomes. If continuation and dynamics are deterministic, repeated identical branches contain no additional information, and injecting noise would define a different target. These are implementation requirements, not currently established capabilities.

3. **Choose an interpretable executable space before a general optimizer.** A proposed first space is a three-parameter Cartesian correction to the absolute position commands: p_j(z)=p_j(0)+b_j z, with one fixed smooth temporal envelope b across the eight steps. Keep nominal rotations and gripper commands initially; bound z and reject chunks violating prespecified workspace or command-change constraints. The zero vector exactly recovers nominal execution. This is a coherent restriction of the control problem, not evidence that rotation or grasp timing is unimportant. Choose the envelope and bounds from controller semantics before inspecting outcomes. Do not perturb the raw 6D rotation representation or silently apply BC-RNN delta-action conventions.

4. **Binary simulator scores may offer almost no optimization signal.** With a few continuations, many candidates will have identical estimated success; selecting the largest estimate also selects favorable noise. CEM updates can therefore collapse around arbitrary elites. Begin with a fixed geometric probe and inspect ties, repeat variability, and action-dependent outcomes. If an iterative search is later justified, predefine tie handling, sampling budget, and independent reevaluation. Dense progress measurements can explain failures, but replacing terminal success with them changes the objective and requires separate validation.

#### Agreements or Disagreements

I agree with the narrative reviewer’s information boundary and capability ladder. I extend its warning about optimizer dogma: simulator-estimated search should not become a compulsory “oracle passes first” gate. Failure to find improvement can reflect limited space, sparse feedback, or insufficient budget; it does not establish absent headroom. Retaining nominal execution only provides an option, not protection from scoring error.

#### Concrete Recommendations

Propose four development snapshots selected without branch outcomes. After replay and randomness checks, examine five prespecified corrections along one geometrically justified axis, using eight paired future streams when stochasticity exists. Independently reevaluate nominal and the discovery-selected action with eight fresh streams. This 224-continuation diagnostic addresses mechanism questions. Record whether it resolves execution correctness, measurable action effects, or neither. Then choose between broader coordinates, better measurement, or learned-score comparisons; no positive gain is required.
