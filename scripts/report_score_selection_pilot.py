"""Independent prospective score-selection audit; never runs a simulator or fits a model."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

from report_mechanism_pilot import (Auditor as MechanismAuditor, AuditError, ORDER,
    require, sha, same_bits, independent_seed, paired_summary, write_json)

METHODS = ('nominal', 'score', 'uniform')
COMPARISONS = {'score_vs_nominal': ('nominal', 'score'),
               'score_vs_uniform': ('uniform', 'score'),
               'uniform_vs_nominal': ('nominal', 'uniform')}
LIMITATIONS = [
    'Eight allocated development source episodes at most. Future streams are paired and nested within sources, not independent source episodes.',
    'Comparisons are descriptive. No population gain, significance, or population confidence interval is claimed.',
    'The score rule fixes one argmax correction per source; the uniform control draws a new correction independently for each source/stream, including nominal. Its observed rate is a realized stochastic-control result, not an exact uniform expectation.',
    'Only the distinct candidates needed by the three rules at each source/stream are executed; identical choices share execution. No five-way outcome oracle or discovery selection is used.',
    'This prospective development study follows the earlier geometric pilot. Geometry and checkpoints are held fixed; it is not a final confirmatory test or a continuous-optimizer comparison.',
    'Selection-before-evaluation evidence consists of frozen control flow, choice/input hashes and a local ordered event log. The log is not an externally timestamped or tamperproof chronology.',
    'Success and termination labels are checked against saved receipts and lengths. The simulator is not rerun to independently adjudicate success.',
    'Future policy seed keys are independently recomputed. Individual environment random draws, full future predictions and per-step controller goals were not saved; those aspects additionally rely on frozen code and runtime receipts.',
    'Source-prefix steps are accounted separately. Restarted prefixes and unfinished attempts may have unrecorded extra time or steps.',
]


def independent_selection(config, source, scores):
    """Derive the complete prospective schedule without collector helper imports."""
    values = np.asarray(scores, dtype=np.float64)
    require(values.shape == (5,) and np.isfinite(values).all(), 'Invalid selector scores')
    selected = max(range(5), key=lambda i: float(values[i]))
    schedule = []
    for stream in config['evaluation_streams']:
        payload = [config['rng_root'], 'selector-uniform', 'evaluation', int(source), int(stream), 40]
        seed = int.from_bytes(hashlib.sha256(json.dumps(payload).encode()).digest()[:4], 'little')
        index = random.Random(seed).randrange(5)
        schedule.append({'stream': stream, 'selector_seed': seed, 'index': index, 'candidate_id': ORDER[index]})
    return selected, schedule


def validate_choice(config, source, scores, choice, input_hashes):
    selected, schedule = independent_selection(config, source, scores)
    expected = {'schema': 'dml-score-selection-choice-v1', 'seed': source, 'candidate_order': ORDER,
                'selected_index': selected, 'selected_id': ORDER[selected],
                'negative_mean_failure_logit': scores, 'uniform_schedule': schedule,
                'nominal_first_ties': True, 'locked_before_evaluation': True,
                'input_sha256': input_hashes}
    require(choice == expected, 'Choice differs from independently recomputed prospective selection')
    return selected, schedule


def expected_executions(selected, schedule):
    """One physical execution per distinct source/stream/candidate, never cross-stream reuse."""
    return {f'evaluation-{row["stream"]}-{ORDER[i]}': (row['stream'], i)
            for row in schedule for i in sorted({0, selected, row['index']})}


def summarize_comparison(rows, baseline, candidate):
    basic = paired_summary([row[baseline]['success'] for row in rows],
                           [row[candidate]['success'] for row in rows])
    basic['baseline_method'] = baseline
    basic['candidate_method'] = candidate
    basic['baseline_successes'] = basic.pop('nominal_successes')
    basic['candidate_successes'] = basic.pop('chosen_successes')
    basic['baseline_rate'] = basic.pop('nominal_rate')
    basic['candidate_rate'] = basic.pop('chosen_rate')
    return basic


def aggregate_states(states):
    done = [s for s in states if s['phase'] == 'pilot' and s['status'] == 'complete' and s['eligible']]
    if not done:
        return None
    rows = [row for s in done for row in s['evaluation_outcomes']]
    aggregate = {'independent_source_states': len(done), 'pairs': len(rows), 'comparisons': {},
                 'method_successes': {m: sum(row[m]['success'] for row in rows) for m in METHODS},
                 'source_equal_weight_rates': {m: float(np.mean([sum(row[m]['success'] for row in s['evaluation_outcomes']) / len(s['evaluation_outcomes']) for s in done])) for m in METHODS}}
    for key, (baseline, candidate) in COMPARISONS.items():
        comparison = summarize_comparison(rows, baseline, candidate)
        comparison['source_equal_weight_difference'] = float(np.mean([s['comparisons'][key]['paired_difference'] for s in done]))
        comparison['descriptive_source_difference_range'] = [min(s['comparisons'][key]['paired_difference'] for s in done), max(s['comparisons'][key]['paired_difference'] for s in done)]
        aggregate['comparisons'][key] = comparison
    return aggregate


class Auditor(MechanismAuditor):
    def audit_inputs(self):
        launch = self.read(self.launch_path)
        self.config = self.read(self.run / 'protocol.json')
        c = self.config
        require(c['schema'] == 'dml-score-selection-pilot-v1', 'Unexpected prospective protocol schema')
        require(c['task'] == 'Can' and c['source_step'] == 40 and c['deadline'] == 400, 'Task or time contract changed')
        require(c['candidate_order'] == ORDER, 'Candidate order changed')
        require(c['preflight_seeds'] == [27100, 27101] and c['pilot_seeds'] == list(range(27110, 27118)), 'Source allocation changed')
        require(c['evaluation_streams'] == list(range(100, 108)) and c['preflight_future_streams'] == [200, 201], 'Stream allocation changed')
        require(c.get('discovery_streams', []) == [] and c['rng_root'] == 2026102902, 'Discovery enabled or RNG root changed')
        require(c['probe_axis'] == 0 and c['correction_limits_m'] == [.01, .01, .01], 'Geometry changed')
        require(c['collection']['difficulty'] == {'grip_friction_scale': .07}, 'Difficulty changed')
        require(c['max_terminal_executions'] == {'preflight': 8, 'pilot': 192}, 'Execution caps changed')
        self.source_root = Path(launch['source_path'])
        require(Path(launch['run_path']).resolve() == self.run, 'Launch identifies another run')
        require(not (self.run / 'recovery_inputs.json').exists(), 'An unreviewed recovery cannot inherit this audit')
        manifest = self.read(self.run / 'inputs.json')
        self.input_manifest = manifest
        require(manifest['git_revision'] == launch['source_revision'], 'Source revision mismatch')
        require(self.hashed(self.run / 'protocol.json') == manifest['protocol_sha256'], 'Protocol hash mismatch')
        require(self.read(self.source_root / 'configs/score_selection_pilot_2026-10-29.json') == c, 'Archived protocol differs')
        for path, digest in manifest['files'].items():
            require(self.hashed(path) == digest, f'Frozen input changed: {path}')
        required = [c['collection']['checkpoint'], c['collection']['env_metadata'], *c['score_models']]
        require(all(str(self.resolve_input(p)) in manifest['files'] for p in required), 'Unfrozen required input')
        members = self.audit_archive(self.run / 'source.tar', self.source_root, launch['source_archive_sha256'])
        self.checked('input_and_source_bundle_hashes', source_revision=manifest['git_revision'], source_members=members)
        self.audit_model_provenance()
        self.audit_selection_control_flow()

    def audit_selection_control_flow(self):
        path = self.source_root / 'scripts/run_score_selection_pilot.py'
        source = path.read_text()
        tree = ast.parse(source)
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        require('worker' in functions and 'freeze_choice' in functions, 'Missing prospective control flow')
        nodes = list(ast.walk(functions['worker']))
        def calls(name):
            return [n for n in nodes if isinstance(n, ast.Call) and ast.unparse(n.func) == name]
        selections, locks, simulations = calls('make_choice'), calls('freeze_choice'), calls('base.run_once')
        loops = [n for n in nodes if isinstance(n, ast.For) and ast.unparse(n.iter) == "choice['uniform_schedule']"]
        require(len(selections) == len(locks) == len(simulations) == len(loops) == 1,
                'Unrecognized selection/execution control flow')
        require(selections[0].lineno < locks[0].lineno < loops[0].lineno < simulations[0].lineno,
                'Choice is not locked before continuation loop')
        require('discovery-' not in source, 'Prospective collector contains discovery trajectory execution')
        freeze_calls = [n for n in ast.walk(functions['freeze_choice']) if isinstance(n, ast.Call)]
        writes = [n for n in freeze_calls if ast.unparse(n.func) == 'base.atomic_json']
        events = [n for n in freeze_calls if ast.unparse(n.func) == 'append_event']
        require(len(writes) == len(events) == 1 and writes[0].lineno < events[0].lineno,
                'Selection event is not after choice write')
        require(ast.literal_eval(events[0].args[1]) == 'selection_locked', 'Selection event kind changed')
        self.checked('prospective_collector_source', runner_sha256=self.hashed(path),
                     selection_line=selections[0].lineno, lock_line=locks[0].lineno,
                     evaluation_loop_line=loops[0].lineno, external_chronology=False)

    def seed_schedule(self, source, phase):
        # Parent helper checks streams against all three environment/policy namespaces.
        c = self.config
        self.config = {**c, 'discovery_streams': []}
        try:
            return super().seed_schedule(source, phase)
        finally:
            self.config = c

    def audit_events(self, folder, choice_hash, records, complete):
        path = folder / 'events.jsonl'
        if not path.exists():
            self.missing.append(str(path.relative_to(self.run)))
            require(not complete, 'Complete source lacks event log')
            return
        self.hashed(path)
        raw = path.read_text()
        require(raw.endswith('\n'), 'Truncated final event record')
        events = [json.loads(line) for line in raw.splitlines()]
        require(bool(events), 'Empty event log')
        require(events[0]['event'] == 'selection_locked', 'First event is not selection lock')
        names = set()
        for i, event in enumerate(events):
            require(event['sequence'] == i and event['choice_sha256'] == choice_hash, 'Event sequence/choice hash differs')
            require(np.isfinite(event['created_unix']) and event['created_unix'] > 0, 'Invalid event time')
            require(i == 0 or event['event'] == 'evaluation_complete', 'Unexpected event kind/order')
            if i:
                name = event['name']
                require(name not in names and name in records, 'Duplicate or unbacked evaluation event')
                require(event['metadata_sha256'] == self.hashed(folder / f'{name}.json') and event['trace_sha256'] == self.hashed(folder / f'{name}.npz'), 'Event artifact hash differs')
                names.add(name)
        missing = set(records) - names
        if missing:
            self.missing.extend(f'{folder.relative_to(self.run)}/events.jsonl:{name}' for name in sorted(missing))
        require(not complete or names == set(records), 'Completed source lacks evaluation events')
        self.checked('local_event_order_and_hashes', folder=str(folder.relative_to(self.run)), events=len(events), externally_timestamped=False)

    def episode(self, phase, source):
        if phase == 'preflight':
            return super().episode(phase, source)
        folder = self.run / phase / f'episode-{source}'
        result = {'seed': source, 'phase': phase, 'status': 'missing', 'eligible': None}
        if not (folder / 'source.json').exists():
            self.missing.append(f'{phase}/episode-{source}/source.json')
            return result
        receipt, arrays, bank, zs = self.audit_source(folder, source, phase)
        result['eligible'] = receipt['eligible']
        complete = self.read(folder / 'complete.json') if (folder / 'complete.json').exists() else None
        if complete:
            require(complete['seed'] == source and complete['phase'] == phase and complete['eligible'] == receipt['eligible'], 'Completion identity mismatch')
        else:
            self.missing.append(f'{phase}/episode-{source}/complete.json')
        if not receipt['eligible']:
            require(not list(folder.glob('*.npz')) and not list(folder.glob('attempt-*.json')), 'Ineligible source has executions')
            result.update(status='ineligible' if complete else 'incomplete', reason=receipt['reason'], source_prefix_control_steps=receipt['steps'])
            return result
        result['source_prefix_control_steps'] = 40
        required = ['candidate_manifest.json', 'candidate_inputs.npz', 'choice.json']
        absent = [name for name in required if not (folder / name).exists()]
        if absent:
            self.missing.extend(f'{phase}/episode-{source}/{name}' for name in absent)
            require(not complete, 'Complete source lacks selection inputs')
            return result
        manifest = self.read(folder / 'candidate_manifest.json')
        require(manifest['ids'] == ORDER and manifest['sha256'] == self.hashed(folder / 'candidate_inputs.npz'), 'Candidate manifest differs')
        require(manifest['score_role'] == 'prospective_selection', 'Score role changed')
        candidates = self.arrays(folder / 'candidate_inputs.npz')
        require(set(candidates) == {'full', 'z'} and same_bits(candidates['full'], bank) and same_bits(candidates['z'], zs), 'Candidate correction map differs')
        score = manifest['scores']
        result['score_diagnostic'] = self.audit_scores(score, arrays['x'], bank)
        result['score_diagnostic']['used_for_selection'] = True
        choice = self.read(folder / 'choice.json')
        hashes = {name: self.hashed(folder / name) for name in ['source.json', 'candidate_inputs.npz', 'candidate_manifest.json']}
        selected, schedule = validate_choice(self.config, source, score['negative_mean_failure_logit'], choice, hashes)
        result['selected_id'] = ORDER[selected]
        result['uniform_schedule'] = schedule
        expected = expected_executions(selected, schedule)
        known = {'source', 'complete', 'status', 'candidate_manifest', 'choice'} | set(expected)
        actual_json = {p.stem for p in folder.glob('*.json') if not p.name.startswith('attempt-')}
        require(actual_json <= known, f'Unexpected source receipt: {sorted(actual_json - known)}')
        actual_npz = {p.stem for p in folder.glob('*.npz')} - {'source_inputs', 'candidate_inputs'}
        require(actual_npz <= set(expected), 'Unexpected extra execution, including discovery')
        records = {}
        for name, (stream, index) in expected.items():
            if not (folder / f'{name}.json').exists():
                self.missing.append(f'{phase}/episode-{source}/{name}.json')
                continue
            action = arrays['nominal'].copy()
            action[:, :3] = bank[index, 1:9, :3]
            records[name], _ = self.audit_outcome(folder, name, stream, source, action)
        if complete:
            require(set(records) == set(expected), 'Complete source lacks expected executions')
        self.audit_events(folder, self.hashed(folder / 'choice.json'), records, bool(complete))
        result['cost'] = self.audit_attempts(folder, expected, records)
        result['expected_trajectory_matrix'] = [{'name': name, 'stream': stream, 'candidate_id': ORDER[i], 'present': name in records} for name, (stream, i) in expected.items()]
        result['seed_schedule'] = self.seed_schedule(source, phase)
        result['status'] = 'complete' if complete else 'incomplete'
        result['evaluation_outcomes'] = []
        for row in schedule:
            ids = {'nominal': 0, 'score': selected, 'uniform': row['index']}
            names = {method: f'evaluation-{row["stream"]}-{ORDER[i]}' for method, i in ids.items()}
            if not all(name in records for name in names.values()):
                continue
            result['evaluation_outcomes'].append({'stream': row['stream'], **{method: {'candidate_id': ORDER[ids[method]], 'success': records[name]['success']} for method, name in names.items()}})
        result['comparisons'] = {name: summarize_comparison(result['evaluation_outcomes'], *methods) for name, methods in COMPARISONS.items()}
        if complete:
            require(complete['choice'] == choice and complete['score_diagnostic'] == score, 'Complete source differs from frozen choice/scores')
            require(complete['evaluation'] == result['evaluation_outcomes'], 'Complete outcomes differ from raw receipts')
            require(len(result['evaluation_outcomes']) == 8, 'Missing paired stream')
        self.checked('prospective_source_evidence', seed=source, status=result['status'], trajectories=len(records))
        return result

    def run_audit(self):
        self.audit_inputs()
        states = []
        for phase, ids in [('preflight', self.config['preflight_seeds']), ('pilot', self.config['pilot_seeds'])]:
            allowed = {self.run / phase / f'episode-{seed}' for seed in ids}
            require({p for p in (self.run / phase).glob('episode-*') if p.is_dir()} <= allowed, 'Unexpected allocated source directory')
            for pattern in ['*.npz', 'complete.json', 'attempt-*.json', 'events.jsonl']:
                require(all(p.parent in allowed for p in (self.run / phase).rglob(pattern)), 'Evidence outside allocated sources')
            states.extend(self.episode(phase, seed) for seed in ids)
        workflow = self.read(self.run / 'workflow_status.json')
        if workflow.get('state') != 'complete':
            self.missing.append('workflow_status:complete')
        gate = self.run / 'preflight_passed.json'
        if gate.exists():
            passed = self.read(gate)
            require(passed['passed'] is True and passed['sources'] == self.config['preflight_seeds'], 'Preflight gate differs')
            require(all(s['status'] == 'complete' and s.get('exact_replay') for s in states if s['phase'] == 'preflight'), 'Preflight gate lacks completed exact replay')
        else:
            self.missing.append('preflight_passed.json')
        require(not any(s['phase'] == 'pilot' and s['eligible'] is not None for s in states) or gate.exists(), 'Pilot source exists before preflight gate')
        costs = {}
        for phase, limit in self.config['max_terminal_executions'].items():
            rows = [s for s in states if s['phase'] == phase]
            fields = ['saved_terminal_trajectories', 'completed_terminal_attempts', 'all_attempt_receipts', 'completed_terminal_control_steps', 'completed_terminal_seconds']
            cost = {k: sum(s.get('cost', {}).get(k, 0) for s in rows) for k in fields}
            cost['unfinished_attempts'] = [name for s in rows for name in s.get('cost', {}).get('unfinished_attempts', [])]
            require(cost['all_attempt_receipts'] <= limit, 'Allocated execution attempt cap exceeded')
            cost['allocated_terminal_execution_cap'] = limit
            cost['source_prefix_control_steps_recorded_minimum'] = sum(s.get('source_prefix_control_steps', 0) for s in rows)
            costs[phase] = cost
        self.checked('source_coverage_and_execution_caps', costs=costs)
        return {'schema': 'dml-score-selection-report-v1', 'status': 'incomplete' if self.missing else 'complete',
                'run': str(self.run), 'protocol': self.config, 'states': states, 'aggregate': aggregate_states(states),
                'costs': costs, 'limitations': LIMITATIONS, 'workflow_status': workflow}


def markdown(result):
    lines = ['# Prospective frozen-score selection pilot', '', f"Status: **{result['status'].upper()}**.", '',
             'Primary comparison: frozen-score selection versus nominal. Secondary: score versus uniform and uniform versus nominal. All comparisons are descriptive, with future streams nested in source episodes.', '',
             'The score chooses one action per source before outcomes. The uniform control independently chooses a new action per source/stream, including nominal. No discovery rollouts select actions.', '',
             '## Source coverage', '', '| Phase | Source | Status | Eligible |', '|---|---:|---|---|']
    for s in result['states']:
        lines.append(f"| {s['phase']} | {s['seed']} | {s['status']} | {s['eligible']} |")
    lines += ['', '## Source-level results', '', '| Source | Score choice | Paired streams | Nominal successes | Score successes | Uniform successes | Score rescues / lost vs nominal |', '|---:|---|---:|---:|---:|---:|---|']
    for s in result['states']:
        if s['phase'] != 'pilot' or not s.get('evaluation_outcomes'):
            continue
        rows = s['evaluation_outcomes']; n = len(rows); c = s['comparisons']['score_vs_nominal']
        counts = [sum(row[m]['success'] for row in rows) for m in METHODS]
        lines.append(f"| {s['seed']} | {s['selected_id']} | {n} | {counts[0]}/{n} | {counts[1]}/{n} | {counts[2]}/{n} | {c['rescues']} / {c['lost_successes']} |")
    a = result['aggregate']
    if a:
        lines += ['', f"Completed eligible source states: **{a['independent_source_states']}**; paired streams: **{a['pairs']}**. These are distinct sample sizes.", '',
                  '| Comparison | Candidate successes | Baseline successes | Difference | Rescues | Lost successes | Observed source difference range |', '|---|---:|---:|---:|---:|---:|---|']
        for name, c in a['comparisons'].items():
            low, high = c['descriptive_source_difference_range']
            lines.append(f"| {name} | {c['candidate_successes']}/{c['pairs']} | {c['baseline_successes']}/{c['pairs']} | {c['source_equal_weight_difference']:+.4f} | {c['rescues']} | {c['lost_successes']} | [{low:+.3f}, {high:+.3f}] |")
        lines += ['', 'Ranges describe these source states; they are not confidence intervals. Equal-source averages are used. No hypothesis test or population claim is made.']
    lines += ['', '## Every paired outcome', '', 'Format: candidate ID, success (1/0). Identical choices at the same source/stream share one execution.', '',
              '| Source | Stream | Nominal | Score | Uniform |', '|---:|---:|---|---|---|']
    for s in result['states']:
        for row in s.get('evaluation_outcomes', []):
            cells = [f"{row[m]['candidate_id']}, {int(row[m]['success'])}" for m in METHODS]
            lines.append(f"| {s['seed']} | {row['stream']} | {' | '.join(cells)} |")
    lines += ['', '## Frozen scores', '', 'Negative mean failure logits, ordered highest first. Choices are independently reconstructed; model inference is independently recomputed unless explicitly disabled.', '']
    for s in result['states']:
        d = s.get('score_diagnostic')
        if d:
            order = ', '.join(f"{name} ({d['values'][ORDER.index(name)]:.6f})" for name in d['descending_order'])
            lines.append(f"- {s['phase']} {s['seed']}: {order}. Inference recomputed: {d['inference_recomputed']}.")
    lines += ['', '## Recorded costs', '', '| Phase | Saved trajectories | Completed attempts | All attempts / cap | Terminal control steps | Rollout seconds | Prefix steps minimum |', '|---|---:|---:|---:|---:|---:|---:|']
    for phase, c in result['costs'].items():
        lines.append(f"| {phase} | {c['saved_terminal_trajectories']} | {c['completed_terminal_attempts']} | {c['all_attempt_receipts']} / {c['allocated_terminal_execution_cap']} | {c['completed_terminal_control_steps']} | {c['completed_terminal_seconds']:.2f} | {c['source_prefix_control_steps_recorded_minimum']} |")
        if c['unfinished_attempts']:
            lines += ['', 'Unfinished attempts with unknown extra cost: ' + ', '.join(c['unfinished_attempts']) + '.']
    lines += ['', 'Rollout seconds sum measured wall times across workers and are not elapsed job time. Setup, scoring, resets and repeated prefixes are additional costs.', '', '## Limits', '']
    lines += [f'- {limitation}' for limitation in result['limitations']]
    lines += ['', 'Complete raw artifact hashes and check results are in `verification.json`; seed schedules and machine-readable outcomes are in `results.json`.', '']
    return '\n'.join(lines)


def plot_results(result, output):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'dml-score-selection-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [s for s in result['states'] if s['phase'] == 'pilot' and s.get('evaluation_outcomes')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), constrained_layout=True)
    if rows:
        xs = np.arange(len(rows))
        for offset, method, color in [(-.24, 'nominal', '#65758b'), (0, 'score', '#16827e'), (.24, 'uniform', '#c59337')]:
            axes[0].bar(xs + offset, [sum(r[method]['success'] for r in s['evaluation_outcomes']) for s in rows], .23, label=method.capitalize(), color=color)
        axes[0].set_xticks(xs, [str(s['seed']) for s in rows], rotation=45)
        axes[0].set_ylim(0, 8.8); axes[0].set_ylabel('Successes (of 8 when complete)'); axes[0].legend(frameon=False)
        from matplotlib.colors import ListedColormap, BoundaryNorm
        matrix = np.full((len(rows), 8), np.nan)
        for i, s in enumerate(rows):
            for row in s['evaluation_outcomes']:
                matrix[i, row['stream'] - 100] = int(row['score']['success']) - int(row['nominal']['success'])
        axes[1].imshow(matrix, cmap=ListedColormap(['#b94b50', '#e8e9ec', '#16827e']), norm=BoundaryNorm([-1.5, -.5, .5, 1.5], 3), aspect='auto')
        axes[1].set_xticks(range(8), range(100, 108)); axes[1].set_yticks(range(len(rows)), [str(s['seed']) for s in rows])
        for i, s in enumerate(rows):
            for row in s['evaluation_outcomes']:
                axes[1].text(row['stream'] - 100, i, f"{int(row['nominal']['success'])}/{int(row['score']['success'])}", ha='center', va='center', fontsize=8)
        axes[1].set_xlabel('Stream; cell = nominal / score')
    else:
        for ax in axes:
            ax.text(.5, .5, 'No paired outcomes yet', ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
    axes[0].set_title('Fixed score choice vs stochastic uniform control', fontsize=11)
    axes[1].set_title('Score vs nominal: teal rescue, red lost success', fontsize=11)
    fig.suptitle(f"Prospective score-selection pilot — {result['status']} — descriptive only", fontsize=12)
    path = output / 'score_selection_pilot.png'
    fig.savefig(path, dpi=180); plt.close(fig)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path); p.add_argument('--output', required=True, type=Path)
    p.add_argument('--launch', type=Path); p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--skip-score-recompute', action='store_true')
    a = p.parse_args(argv)
    output = a.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[1]
    auditor = Auditor(a.run, a.launch or project / 'reports' / a.run.name / 'launch.json', not a.skip_score_recompute)
    verification = {'schema': 'dml-score-selection-verification-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'reporter_sha256': sha(__file__), 'shared_auditor_sha256': sha(Path(__file__).with_name('report_mechanism_pilot.py')),
                    'run': str(a.run.resolve()), 'passed': False}
    try:
        result = auditor.run_audit()
        verification.update(status=result['status'], passed=not auditor.missing, checks=auditor.checks,
                            missing=auditor.missing, raw_artifact_sha256=auditor.hashes, warnings=auditor.warnings)
        write_json(output / 'verification.json', verification)
        if auditor.missing and not a.allow_incomplete:
            print('Refusing results: incomplete allocated cohort or evidence. See verification.json.', file=sys.stderr)
            return 2
        result['verification_passed'] = verification['passed']
        write_json(output / 'results.json', result)
        (output / 'RESULTS.md').write_text(markdown(result))
        figure = plot_results(result, output)
        require(figure.stat().st_size > 1000, 'Empty figure')
        verification['report_artifact_sha256'] = {name: sha(output / name) for name in ['results.json', 'RESULTS.md', 'score_selection_pilot.png']}
        write_json(output / 'verification.json', verification)
        require(json.loads((output / 'results.json').read_text()) == result, 'Results JSON round-trip failed')
        print(json.dumps({'status': result['status'], 'verification_passed': verification['passed'], 'output': str(output)}))
        return 0
    except (AuditError, KeyError, ValueError, OSError, StopIteration) as error:
        verification.update(status='failed', error=str(error), checks=auditor.checks, missing=auditor.missing, raw_artifact_sha256=auditor.hashes)
        write_json(output / 'verification.json', verification)
        print(f'Audit failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
