# First cluster detector comparison

Validation selected diffusion loss by failure AUROC and diffusion loss by action-selection success.

On 128 fresh final episodes, mean selected-action success was 57.8% and 57.8%, respectively. The paired utility-minus-monitoring difference was 0.00 percentage points (95% episode-bootstrap interval: 0.00 to 0.00).

RND outcomes average all three training seeds; uncertainty is conditional on those fits. This is a modest single-task study with one continuation per candidate.

See [full results](result.json), [locked choices](selection.json), and [frozen protocol](frozen_protocol.json). Per-budget monitoring and action-selection tables, scores, collection audits and logs are retained alongside these files.
