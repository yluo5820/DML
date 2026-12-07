# Failure prediction for robot action selection

## Ten-minute read-aloud script

Estimated at about 128 spoken words per minute with brief pauses. Read the paragraphs aloud. The slide headings and times are rehearsal cues. The two appendix lines are included in the ten minutes.

## Presenter 1 · 0:00–5:00

### Slide 1 · Failure prediction for robot action selection · 0:00–0:18

When a robot is about to miss a grasp, an alarm might give us time to step in. Our project asks whether the same detector can help the robot choose a better action on its own.

### Slide 2 · Background and motivation · 0:18–1:01

Imagine the robot on its way to pick up a can. The fingers are starting to close, but the can is a little off-center. A detector might recognize that this looks like the start of a failed grasp. That’s useful if all we want is an alarm.

Now suppose the robot has three options. It can keep reaching, shift its wrist sideways, or try a different approach. All three start from the same awkward position. Which one gives the robot the best chance of finishing the task?

### Slide 3 · Related work and experimental baselines · 1:01–1:51

The papers on this slide use scores for different decisions. Diff-DAgger uses a diffusion policy’s denoising loss to decide when to ask an expert for help. FAIL-Detect learns what successful demonstrations look like and flags unfamiliar behavior. We adapted three scores from those papers and added four small networks of our own for pick-and-place.

For assembly, Mulligan already has a critic that ranks actions. Foresight estimates risk from what it predicts the robot will see. FIERCE uses progress and failure feedback to train a policy. We used Mulligan’s released controller, reconstructed the Foresight scorer, and built a FIERCE-inspired scorer.

### Slide 4 · Problem statement · 1:51–2:26

We evaluate each detector in two ways. First, across ordinary episodes, does it give a higher risk score to runs that eventually fail? That’s what we measure with A-U-R-O-C. Then we hold the starting state fixed and let the detector rank several proposed actions. The test that matters for the robot is whether its chosen action finishes the task more often than the action its policy was already going to take.

### Slide 5 · Experimental approach · 2:26–3:20

Here’s how we make that comparison. At the dot on the left, we pause the simulator and save the robot and controller state. On one branch, we execute the short sequence of commands the policy proposed. On the others, we restore that snapshot and try an alternative. The scorer has to choose before seeing any of the outcomes.

After that brief intervention, the same policy finishes every branch. We match the random seeds and deadline across branches. We test two tasks with a Panda arm. In pick-and-place, we lower the friction to make grasping the can harder. In assembly, the arm places a square nut on a peg.

### Slide 6 · Results of the detector benchmark · 3:20–4:15

In pick-and-place, look at the state-only network. It had the highest failure-detection score in the table, about zero point six five. But when we showed it three actions from the same state, its input was identical every time. All three tied, so it kept the original action in every episode.

The predictive G-R-U could see the action. Its gain over the original policy was nearly six percentage points in our first study. On the larger test of just over a thousand new episodes, the gain shrank to two point three percentage points, and we couldn’t rule out chance variation. The history G-R-U reached exactly the same success rate.

### Slide 7 · Intervention timing and training data · 4:15–5:00

We checked two possible explanations. In assembly, choosing with access to separate rollout outcomes gave less than a point of improvement at both decision times. Moving earlier didn’t reveal much extra room to improve. In pick-and-place, we spent the same training budget on one action in more states or three actions in fewer states. The first model succeeded in thirty-six of sixty-four episodes, the second in thirty-four.

Those tests changed the timing and the training data. What happens if we change the actions themselves? My teammate will take it from here.

## Presenter 2 · 5:00–10:00

### Slide 8 · Generalization to a new action family · 5:00–5:51

We tested that idea by giving the same scorers two kinds of correction. On the left are familiar sideways pulses. One scorer describes the wrist in world coordinates. The other describes its position relative to the can. Using the can as the reference improved success by about six and a half percentage points over using world coordinates.

On the right, we tested those same scorers on the same episodes, but offered S-shaped bends. The object-centered scorer now trailed by nearly two points. The bends also offered less room for improvement, so training coverage is one possible explanation for the drop.

### Slide 9 · Policy-generated candidates · 5:51–6:39

We then looked at what the assembly policy itself proposed. At each of a hundred and twenty-eight starting states, we ran all thirty-two candidates with matched continuations. At eighty-nine states, every rollout succeeded. At twelve, every rollout failed. That left only twenty-seven states where we observed a difference in success rates between candidates.

That helps explain the graph on the right. Even a selector that picked on half the rollouts and was tested on the other half gained less than one point over Mulligan’s critic. So we tried changing the way we generated the alternatives.

### Slide 10 · Policy-centered refinement · 6:39–7:31

Both drawings start with the policy’s own path. On the left, we shift the endpoint sideways. On the right, we bend the middle of the path and return to the original target. G-T-Dynamics fits a joint trajectory for each edit. We convert it back to commands the same controller can execute, keeping the gripper command and timing fixed.

On forty development states, we trained two scorers using the same visual features. One predicts whether a candidate will succeed. The other predicts how much better it will do than the original action. That second model switches only when it predicts a gain.

### Slide 11 · Results of the refinement experiment · 7:31–8:21

In the first pilot, a selector that could consult separate rollout outcomes reached about seventy-nine percent success. Keeping the original action gave sixty-nine percent. That suggested there were useful alternatives. The learned visual scorer, which had to choose before execution, reached about seventy-one percent.

The figure shows the follow-up on sixty-four new states. Keeping the policy’s original action succeeded about eighty-six percent of the time. The relative scorer reached about eighty-five percent. It changed the action in fifty-three states. Across the paired trials, that rescued fourteen failures but lost twenty successes. There was no clear overall gain from switching.

### Slide 12 · Discussion and limitations · 8:21–9:00

We also gave the three original assembly scorers more choices from the same set. From six candidates to eighteen, none showed a clear improvement. The dashed green line is the reference that gets to use rollout outcomes. It improved by less than one point.

Running eight trials per action helps us estimate what happens at each starting state. We still have only sixty-four independent states, and these findings apply to the particular policies and actions we tested.

### Slide 13 · Conclusions and future work · 9:00–9:44

What we take away is that we need to test a failure detector on the decision we want it to make. A good alarm can tie every action. Even a scorer that finds useful corrections can lose its advantage when the shape of those corrections changes.

The next test we’d run is to train one scorer on pulses alone and another on both pulses and bends, with the same label budget. Testing both on identical new actions would tell us whether broader training coverage helps.

### Slide 14 · Appendix A. Assembly results by method · 9:44–9:51

This appendix gives the full assembly comparison, including the references that use rollout outcomes.

### Slide 15 · Appendix B. Adaptive action search · 9:51–10:00

This last slide compares adaptive search with a grid at the same budget. We’re happy to take questions.
