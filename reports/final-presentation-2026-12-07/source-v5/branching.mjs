/**
 * Editable schematic for slide 3. Coordinates assume a 1280 × 720 slide.
 * Uses only the native-shape helpers from source/build.mjs.
 * All three result labels describe possible outcomes; no outcome is assigned.
 */
export function drawBranches(s, { tx, curve, line, dot, arrow, C }) {
  const rows = [300, 430, 560];
  const junction = { x: 244, y: 430 };
  const chunkX = 350;
  const chunkW = 235;
  const continuationX = 639;
  const continuationW = 367;
  const colors = [C.nominal, C.teal, C.blue];
  const labels = ['Original chunk', 'Alternative chunk 1', 'Alternative chunk 2'];

  // Stage labels remain inside the requested diagram area, below the subtitle.
  tx(s, 'Branching — saved-state stage', 'Run the policy',
    64, 195, 230, 38, 22, C.ink, true);
  tx(s, 'Branching — candidate stage', 'Rank the chunks',
    350, 195, 270, 38, 22, C.ink, true);
  tx(s, 'Branching — continuation stage', 'Resume the same policy',
    639, 195, 370, 38, 22, C.ink, true);
  tx(s, 'Branching — paired randomness', 'Match the rollout seeds',
    639, 237, 370, 30, 17, C.muted);
  tx(s, 'Branching — outcome stage', 'Record outcome',
    1018, 195, 203, 38, 19, C.ink, true);

  // One actual junction: every branch originates at these exact coordinates.
  // Draw the connectors first so the shared dot sits cleanly on top.
  curve(s, 'Branching — restore snapshot for original',
    junction.x, rows[0], chunkX - junction.x, junction.y - rows[0], C.grid,
    [
      { moveTo: { x: 0, y: junction.y - rows[0] } },
      { cubicBezTo: {
        x1: 70, y1: junction.y - rows[0],
        x2: 42, y2: 0,
        x: chunkX - junction.x, y: 0,
      } },
    ], 3);
  curve(s, 'Branching — restore snapshot for alternative 1',
    junction.x, junction.y, chunkX - junction.x, 1, C.grid,
    [
      { moveTo: { x: 0, y: 0 } },
      { cubicBezTo: { x1: 35, y1: 0, x2: 70, y2: 0, x: chunkX - junction.x, y: 0 } },
    ], 3);
  curve(s, 'Branching — restore snapshot for alternative 2',
    junction.x, junction.y, chunkX - junction.x, rows[2] - junction.y, C.grid,
    [
      { moveTo: { x: 0, y: 0 } },
      { cubicBezTo: {
        x1: 70, y1: 0,
        x2: 42, y2: rows[2] - junction.y,
        x: chunkX - junction.x, y: rows[2] - junction.y,
      } },
    ], 3);
  dot(s, 'Branching — shared saved-state junction',
    junction.x, junction.y, 10, C.ink);

  curve(s, 'Policy rollout before the decision', 65, 378, 179, 69, C.nominal, [
    { moveTo: { x: 0, y: 56 } },
    { cubicBezTo: { x1: 80, y1: -15, x2: 125, y2: 19, x: 179, y: 52 } }
  ], 4);
  tx(s, 'Saved state label', 'Save the state', 70, 466, 182, 52, 19, C.ink);

  rows.forEach((y, i) => {
    tx(s, 'Branching — ' + labels[i] + ' label', labels[i],
      chunkX, y - 55, 280, 34, 20, colors[i], true);

    // Each chunk begins exactly where its snapshot connector ends.
    // Small shape differences indicate alternative commands, not measured paths.
    const middle = i === 0 ? 20 : i === 1 ? 0 : 40;
    curve(s, 'Branching — ' + labels[i] + ' commands',
      chunkX, y - 20, chunkW, 40, colors[i],
      [
        { moveTo: { x: 0, y: 20 } },
        { cubicBezTo: {
          x1: 68, y1: middle,
          x2: 164, y2: middle,
          x: chunkW, y: 20,
        } },
      ], 5);
    arrow(s, chunkX + chunkW, y - 10,
      continuationX - (chunkX + chunkW), C.muted);

    // Same continuation policy and paired seed, but branch-dependent trajectories.
    const high = [4, 0, 8][i];
    const low = [37, 32, 40][i];
    curve(s, 'Branching — same-policy continuation ' + (i + 1),
      continuationX, y - 20, continuationW, 40, C.muted,
      [
        { moveTo: { x: 0, y: 20 } },
        { cubicBezTo: { x1: 66, y1: high, x2: 119, y2: low, x: 183, y: 20 } },
        { cubicBezTo: { x1: 246, y1: high, x2: 305, y2: low, x: continuationW, y: 20 } },
      ], 3);
    arrow(s, continuationX + continuationW, y - 10, 30, C.muted);
    tx(s, 'Branching — possible task outcome ' + (i + 1), 'Success / failure',
      1046, y - 15, 185, 52, 17, C.ink);
  });
}
