# Failure prediction for robot action selection

**Recording script for the 13 slides in the shared PowerPoint.** Read the paragraphs aloud. Slide headings and italicized directions are cues. Test both clips on slide 5 in the shared PowerPoint before recording. The spoken portion takes about 11–12 minutes at a steady pace, plus playback and the handoff.

## Presenter 1

### Slide 1 — Failure prediction for robot action selection

When a robot is about to miss a grasp, a failure alarm can tell us when to intervene. Our question is whether that same score can help the robot decide what to do next. We connect imitation learning for robot control with learned failure prediction, then test what happens when we use a failure score to choose an action.

### Slide 2 — Background and motivation

Imagine a robot about to pick up a can. The fingers are closing, and the can is slightly off center. A detector might recognize a risky grasp. Now suppose the robot can keep reaching, shift the wrist sideways, or try a different approach. Each option starts from the same state. Knowing that the state is risky tells us why we might want to intervene. It still leaves the robot with a choice to make.

### Slide 3 — Related work and experimental baselines

Prior work uses learned scores for several different decisions. Diff-DAgger uses a diffusion policy’s denoising loss to decide when to ask an expert for help. FAIL-Detect learns from successful demonstrations and flags unfamiliar behavior. For Can pick-and-place, we adapted three scores from those papers and compared them with four small learned networks.

For square-nut assembly, we used Mulligan’s released controller, reconstructed the visual scorer from Foresight, and built a FIERCE-inspired scorer. Mulligan’s critic already ranks action proposals. Foresight predicts visual features to estimate failure risk. FIERCE uses progress and failure feedback to train a policy.

Our contribution is a controlled test of when a failure score helps a robot choose its next action. We replay alternative motions from the same simulator state and use separate rollouts to estimate how much improvement the available actions offer. This lets us ask whether the candidates contain a better move and whether a learned scorer can find it. We then test how to spend a fixed budget for collecting training data and whether an advantage carries over to a motion family the scorer has never seen.

### Slide 4 — Problem statement

We ask three questions. First, does a detector that predicts failure on ordinary rollouts also choose good actions? We measure rollout discrimination with A-U-R-O-C and measure action choice by the success of the selected branch. Second, under a fixed collection budget, should we try more actions in each state or cover more states? Third, when a scorer has an advantage on familiar corrections, does that advantage survive a change in the available motions?

### Slide 5 — Experimental approach

At the dot on the diagram, we pause the simulator and save the robot and controller state. From that snapshot, we run the original action and each alternative. The scorer makes its choice before it sees any outcomes. Each branch resumes the same frozen policy after the short change, and we match continuation seeds and the task deadline.

Here’s what that looks like on our two tasks. On the left, a Panda arm has to pick up a can and place it in the target bin. On the right, it has to place a square nut over a peg. In each case, we change a short motion at the decision point and let the original policy finish the attempt.

*Play the Can replay on the left, then the Square-Narrow replay on the right. Resume once both clips end. If playback is unavailable, show both stills and continue.*

We selected these two examples to illustrate the method. In the experiments, we score the choices before execution and count every test state, including cases where all the options work or all of them fail.

### Slide 6 — Results of the detector benchmark

On a thousand and twenty-four fresh Can episodes, the state-only network had the highest observed failure A-U-R-O-C, about zero point six five. At any given state, all three candidates gave it the same input. It tied every candidate and kept the policy’s original action.

The predictive G-R-U could see the proposed action. In the original pilot it gained almost six percentage points over the policy. On the larger fresh test, the estimate was plus two point three four points. The ninety-five percent paired interval ran from minus zero point two nine to plus five point zero eight. The history G-R-U reached the same success rate. That’s the evidence for our first question. A good score for flagging risky episodes can give you no information about which action to take.

### Slide 7 — Intervention timing and training data

We ran two separate follow-ups. On Square-Narrow, we moved the decision from step sixty to step thirty-six. Even with separate simulator outcomes to guide the choice, the gain over the original action stayed below one point at both times.

On Can, we compared three training actions per state with one action in more states, under the same twenty-four-thousand-transition cap. The three-action selector succeeded in thirty-four out of sixty-four fresh episodes. The one-action selector succeeded in thirty-six. The paired estimate was minus three point one percentage points, and the interval ranged from minus nine point four to plus three point one. At this budget, we found no clear advantage from collecting multiple actions per state.

What happens when we keep the scorers fixed and change the action family? My teammate will take it from here.

*Hand off to Presenter 2 and advance to slide 8.*

## Presenter 2

### Slide 8 — Generalization to a new action family

We tested whether the geometry advantage transfers. Both scorers used the same branch supervision. One describes the wrist and proposed path in world coordinates. The other describes their positions relative to the can. We froze their weights and tested both on the same hundred and twenty-eight fresh episodes.

On familiar sideways pulses, the object-centered scorer led by six point four five percentage points. On held-out S-bends, it trailed by one point seven six. The main result is the difference between those two comparisons. The advantage **fell by eight point two percentage points**, with a ninety-five percent paired interval of **two point three to fourteen point three points of decline**.

The bend-only comparison leaves open which scorer is better on bends. The bends also offered less measured room for improvement. We can tell that the geometry advantage shrank, while the relative roles of training coverage and candidate quality remain open.

### Slide 9 — Policy-generated candidates

That brings us to the candidates themselves. For square-nut assembly, we evaluated all thirty-two proposals at each of a hundred and twenty-eight starting states, with matched continuations. In the futures we ran, every candidate succeeded at eighty-nine states and every candidate failed at twelve. At the other twenty-seven, success rates varied across candidates.

The plot on the right shows how much that particular bank had to offer. Even a selector that chose using one half of the simulator outcomes and was evaluated on the other half gained less than one percentage point over Mulligan’s critic. That gave us a reason to test a different way of generating candidate motions.

### Slide 10 — Policy-centered refinement

Both drawings start from the policy’s proposed motion. On the left, we shift its target sideways. On the right, we bend the middle of the path and aim at the original endpoint. G-T-Dynamics fits a joint trajectory for each edit. We convert the result into commands for the original controller and leave the rotation, gripper commands, and timing fixed.

We also trained two scorers on forty development states using the same visual features. One predicts the success of each candidate. The other predicts its gain over the original action and switches only when it predicts a positive gain. We then froze both for the fresh test.

### Slide 11 — Results of the refinement experiment

In the first thirty-two-state pilot, a selector that could choose using separate simulator outcomes reached about seventy-nine percent success, versus sixty-nine percent for the original action. That showed the structured bank contained useful alternatives. The learned Foresight scorer, which had to choose before seeing any outcomes, reached about seventy-one percent.

On sixty-four fresh states, the relative scorer switched at fifty-three. Across the paired futures, it rescued fourteen failures but lost twenty successes. The result was one point one seven percentage points below the original policy, with a ninety-five percent paired interval from minus six point four five to plus three point five two. The fresh test gave no clear evidence that switching improved success.

### Slide 12 — Discussion and limitations

We also tested whether a wider bank helped the three original assembly scorers. Expanding from six to eighteen candidate slots gave no clear gain to any of them. The outcome-informed reference gained less than one point.

The eight continuations help us estimate what different actions do from the same state. We still have sixty-four independent starting states in that comparison. The results apply to the policies and motion choices we tested. A different candidate bank can change both the room for improvement and how hard it is for the scorer to find it.

### Slide 13 — Conclusions and future work

In Can pick-and-place, the best failure detector gave all three actions the same score. Extra branches showed no clear benefit at the tested budget, and the geometry advantage shrank on held-out bends. In square-nut assembly, changing how we generated candidates exposed useful alternatives in the pilot. On fresh states, the learned refinement scorer showed no clear gain over the original policy. Together, these results show why we need to measure both the quality of the available actions and the scorer’s ability to choose among them.

A next test would hold the label budget fixed and train one scorer on pulses alone and another on both pulses and bends. Evaluating both on the same fresh bends would tell us whether broader training coverage helps.

The takeaway is to evaluate a failure score on the decision you actually want it to make, with the actions it will actually have available. Thank you.
