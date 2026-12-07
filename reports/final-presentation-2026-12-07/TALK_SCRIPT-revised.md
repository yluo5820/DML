# Failure prediction for robot action selection

## Ten-minute read-aloud script

Estimated at about 128 spoken words per minute with brief pauses. Read the paragraphs aloud. The slide headings and times are rehearsal cues. The two appendix lines are included in the ten minutes.

## Presenter 1 · 0:00–5:00

### Slide 1 · Failure prediction for robot action selection · 0:00–0:18

When a robot is about to miss a grasp, an alarm might give us time to step in. Our project asks whether the same detector can help the robot choose a better action on its own.

### Slide 2 · Background and motivation · 0:18–1:02

Imagine the robot on its way to pick up a can. The fingers are starting to close, but the can is a little off-center. A detector might recognize that this looks like the start of a failed grasp. That’s useful if all we want is an alarm.

Now suppose the robot has three options. It can keep reaching, shift its wrist sideways, or try a different approach. All three start from the same awkward position. Which one gives the robot the best chance of finishing the task?

### Slide 3 · Related work and experimental baselines · 1:02–1:49

Diff-DAgger uses a diffusion policy’s denoising loss to decide when to ask an expert for help. FAIL-Detect learns what successful demonstrations look like and flags unfamiliar behavior. We adapted three of those scores and added four networks of our own for pick-and-place.

For assembly, we used Mulligan’s released controller, reconstructed Foresight’s visual failure scorer, and built a FIERCE-inspired scorer that learns progress and failure risk.

Mulligan already uses a critic to rank proposed actions. We test whether a score picks actions that actually work by restoring the same simulator state and executing each alternative.

### Slide 4 · Problem statement · 1:49–2:24

We evaluate each detector in two ways. First, across ordinary episodes, does it give a higher risk score to runs that eventually fail? That’s what we measure with A-U-R-O-C. Then we hold the starting state fixed and let the detector rank several proposed actions. The test that matters for the robot is whether its chosen action finishes the task more often than the action its policy was already going to take.

### Slide 5 · Experimental approach · 2:24–3:17

At the dot in the diagram, we pause the simulator and save the robot and controller state. The scorer chooses before we see any outcomes. Then we run every option, matching the random seeds and deadline across branches.

Here’s the replay. Both branches start from the same saved state. On the left, the robot uses the original action and the can slips. On the right, we shift the wrist one centimeter sideways. That changes only the first zero point four seconds. The same policy continues afterward, and the can reaches the bin. We selected this example for its outcome. The results count every starting state.

### Slide 6 · Results of the detector benchmark · 3:17–4:09

In pick-and-place, the state-only network had the highest failure-detection score, about zero point six five. But each candidate gave it exactly the same input. All three tied, so it kept the policy’s original action in every episode.

The predictive G-R-U could see the action. It gained almost six percentage points over the policy in the first study. On just over a thousand new episodes, the gain was two point three four points. The ninety-five percent paired interval ran from minus zero point two nine to plus five point zero eight, so the gain was uncertain. The history G-R-U reached the same success rate.

### Slide 7 · Intervention timing and training data · 4:09–5:00

We tried moving the decision earlier in assembly. Even with separate rollout outcomes to guide the choice, the gain stayed below one point at both times.

For pick-and-place, we compared training on three actions per state with training on one action in more states, under the same simulator budget. Three actions minus one gave minus three point one percentage points. The ninety-five percent paired interval ran from minus nine point four to plus three point one. We saw no clear advantage from collecting more branches per state.

What happens if we change the actions themselves? My teammate will take it from here.

## Presenter 2 · 5:00–10:00

### Slide 8 · Generalization to a new action family · 5:00–5:57

We tested whether the advantage of object-centered geometry transfers to a different kind of correction. Both scorers used the same branch supervision. One described the wrist in world coordinates. The other measured its position relative to the can.

On familiar sideways pulses, the object-centered scorer led by six and a half points. On held-out S-bends, it trailed by nearly two. Our primary result is the change between those comparisons. The advantage declined by eight point two zero percentage points. The ninety-five percent paired interval was two point three four to fourteen point two six points of decline.

The bend-only comparison remained inconclusive. What we can say is that the geometry advantage was smaller on bends.

### Slide 9 · Policy-generated candidates · 5:57–6:45

We then looked at what the assembly policy itself proposed. At each of a hundred and twenty-eight starting states, we ran all thirty-two candidates with matched continuations. At eighty-nine states, every rollout succeeded. At twelve, every rollout failed. That left only twenty-seven states where we observed a difference in success rates between candidates.

That helps explain the graph on the right. Even a selector that picked on half the rollouts and was tested on the other half gained less than one point over Mulligan’s critic. So we tried changing the way we generated the alternatives.

### Slide 10 · Policy-centered refinement · 6:45–7:35

Both drawings start with the policy’s own path. On the left, we shift the endpoint sideways. On the right, we bend the middle of the path and return to the original target. G-T-Dynamics fits a joint trajectory for each edit. We convert it back to commands the same controller can execute, keeping the gripper command and timing fixed.

On forty development states, we trained two scorers using the same visual features. One predicts whether a candidate will succeed. The other predicts how much better it will do than the original action. That second model switches only when it predicts a gain.

### Slide 11 · Results of the refinement experiment · 7:35–8:23

In the first pilot, a selector that could consult separate rollout outcomes reached about seventy-nine percent success, versus sixty-nine percent for the original action. The learned visual scorer reached about seventy-one percent.

On sixty-four new states, the relative scorer switched actions in fifty-three. It rescued fourteen failures and lost twenty successes across the paired trials. Its success rate was one point one seven percentage points below the original policy’s. The ninety-five percent paired interval for that difference ran from minus six point four five to plus three point five two. We couldn’t establish a gain from switching.

### Slide 12 · Discussion and limitations · 8:23–9:02

We also gave the three original assembly scorers more choices from the same set. From six candidates to eighteen, none showed a clear improvement. The dashed green line is the reference that gets to use rollout outcomes. It improved by less than one point.

Running eight trials per action helps us estimate what happens at each starting state. We still have only sixty-four independent states, and these findings apply to the particular policies and actions we tested.

### Slide 13 · Conclusions and future work · 9:02–9:44

What we take away is that we need to test a failure detector on the decision we want it to make. A good alarm can tie every action. Even a scorer that finds useful corrections can lose its advantage when the shape of those corrections changes.

The next test we’d run is to train one scorer on pulses alone and another on both pulses and bends, with the same label budget. Testing both on identical new actions would tell us whether broader training coverage helps.

### Slide 14 · Appendix A. Assembly results by method · 9:44–9:51

This appendix gives the full assembly comparison, including the references that use rollout outcomes.

### Slide 15 · Appendix B. Adaptive action search · 9:51–10:00

This last slide compares adaptive search with a grid at the same budget. We’re happy to take questions.
