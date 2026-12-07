// Native editable body for the early seven-score benchmark slide.
// The parent builder owns the title, subtitle, speaker notes and slide number.
// Values are from the frozen ungated comparison, not gated secondary selectors.
export const earlyResultsQA = {
  sources: {
    fresh: 'reports/action-utility-replication-2026-11-02/replication_results.json',
    freshInterpretation: 'reports/action-utility-replication-2026-11-02/RESULTS.md',
    original: 'reports/presentation-action-utility-2026-10-29/results.json',
    originalInterpretation: 'reports/presentation-action-utility-2026-10-29/RESULTS.md',
  },
  freshStates: 1024,
  nominalSuccesses: 604,
  nominalSuccessRate: 0.58984375,
  candidatesPerState: 3,
  continuationsPerCandidate: 1,
  continuationCount: 3072,
  earlySuccessExclusions: 0,
  rows: [
    {key: 'diffusion_loss', label: 'Diffusion denoising loss', auroc: 0.478161463260801, successes: 622},
    {key: 'RND', label: 'Random network novelty (RND)', auroc: 0.4954824976348155, successes: 603},
    {key: 'logpZO', label: 'Flow novelty (logpZO)', auroc: 0.5254888047934405, successes: 604},
    {key: 'state_mlp', label: 'State-only network', auroc: 0.6482182276884264, successes: 604},
    {key: 'action_mlp', label: 'State + action network', auroc: 0.6122989593188268, successes: 623},
    {key: 'action_gru', label: 'History GRU', auroc: 0.616607537054557, successes: 628},
    {key: 'predictive_gru', label: 'Predictive GRU', auroc: 0.6242667928098392, successes: 628},
  ],
  primary: {
    method: 'predictive_gru_ungated',
    original: {states: 256, nominalSuccesses: 146, selectedSuccesses: 161,
      gainPP: 5.859375, paired95PP: [0.390625, 11.328125], rescues: 32, losses: 17},
    fresh: {states: 1024, nominalSuccesses: 604, selectedSuccesses: 628,
      gainPP: 2.34375, paired95PP: [-0.29296875, 5.078125], rescues: 115, losses: 91},
  },
  notes: [
    'AUROC uses nominal scores against unmodified rollout outcomes on the same fresh 1,024 source episodes used for selected-action success.',
    'The seven scores are adapted scoring components and local prototypes, with different training data and supervision. They are not seven full-system reproductions.',
    'State-only MLP and logpZO are candidate-invariant and retain nominal in all 1,024 states under the frozen tie rule.',
    'One realized continuation per candidate cannot identify true per-action success probabilities. Episodes, not 3,072 candidate outcomes, are the sampling units.',
    'The original 256-source action pilot and fresh 1,024-source cohort are separate. No outcomes are pooled, no models are retrained.',
    'Fresh paired uncertainty includes zero: positive primary utility is not established. This does not establish equivalence or contradict the original estimate.',
    'Predictive and history GRU both select 628 successes. Predictive minus history is 0 pp with paired 95% interval [-1.26953125,1.3671875] pp.',
    'The fresh primary contrast is shown with its paired 95% interval.',
  ],
};

export function drawEarlyResults(s, {tx, table, C}) {
  const d = earlyResultsQA;
  tx(s, 'Panel heading', 'Same 1,024 starting states', 64, 177, 764, 33, 21, C.ink, true);

  const values = [
    ['Score', 'Failure\nAUROC', 'Selected\nsuccess'],
    ...d.rows.map(r => [r.label, r.auroc.toFixed(3), `${(100 * r.successes / d.freshStates).toFixed(1)}%`]),
  ];
  const t = table(s, values, 64, 216, 764, 358, [410, 172, 182], 20, 5);
  t.rows[0].height = 64;
  for (let r = 1; r < values.length; r++) t.rows[r].height = 42;
  // Mark the prespecified primary without implying it beat the history GRU.
  for (let c = 0; c < 3; c++) {
    t.getCell(7, c).fill = C.light;
    t.getCell(7, c).text.bold = true;
  }
  tx(s, 'Retained nominal baseline', 'Original policy: 59.0% success (604 / 1,024)',
    64, 584, 764, 35, 19, C.ink, true);

  tx(s, 'Panel heading', 'Predictive GRU gain', 862, 177, 354, 34, 21, C.ink, true);
  tx(s, 'Primary comparison', 'over the original policy', 862, 217, 354, 33, 18, C.muted);
  tx(s, 'Original pilot cohort', 'Original pilot: 256 states', 862, 278, 354, 32, 18, C.muted);
  tx(s, 'Original pilot primary gain', '+5.9 pp', 862, 310, 354, 55, 31, C.ink, true);
  tx(s, 'Fresh replication cohort', 'Fresh test: 1,024 states', 862, 385, 354, 32, 18, C.muted);
  tx(s, 'Fresh primary gain and interval', '+2.34 pp [−0.29, +5.08]', 862, 421, 354, 45, 23, C.teal, true);
  tx(s, 'Interval definition', '95% paired interval', 862, 469, 354, 30, 16, C.muted);
  tx(s, 'Fresh primary inference', 'The interval includes zero.', 862, 519, 354, 66, 19, C.ink, true);
  tx(s, 'Fresh paired outcomes', '115 failures rescued,\n91 successes lost', 862, 582, 354, 62, 17, C.muted);

  tx(s, 'State-only tie behavior', 'State-only scoring tied all three candidates and retained the original action in every episode.',
    64, 626, 1152, 26, 16, C.muted);
}
