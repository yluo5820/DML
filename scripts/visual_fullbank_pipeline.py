"""Overlap independent simulator groups; preserve each native inference batch exactly."""
import multiprocessing as mp
import time
import traceback
import numpy as np
from visual_fullbank_runtime import PortableSquare
from mulligan_runtime import Farm, seed_for, trace_arrays


class TimedSquare(PortableSquare):
    def timed_commands(self, commands, full):
        start = time.perf_counter()
        result = self.commands(commands, full)
        result['worker_seconds'] = time.perf_counter() - start
        return result


def pipeline_worker(pipe, portability):
    env = None
    try:
        env = TimedSquare(portability)
        pipe.send(('ok', True))
        while True:
            name, args = pipe.recv()
            if name == 'close':
                break
            pipe.send(('ok', getattr(env, name)(*args)))
    except BaseException:
        try:
            pipe.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        pipe.close()


class AsyncFarm(Farm):
    def __init__(self, lanes, portability):
        self.pipes, self.processes, self.pending = [], [], False
        ctx = mp.get_context('spawn')
        try:
            for _ in range(lanes):
                a, b = ctx.Pipe()
                p = ctx.Process(target=pipeline_worker, args=(b, portability))
                p.start(); b.close()
                self.pipes.append(a); self.processes.append(p)
            for pipe in self.pipes:
                self.receive(pipe)
        except BaseException:
            self.close()
            raise

    def submit(self, name, args):
        assert not self.pending, 'Each group has only one in-flight simulator request'
        assert len(args) == len(self.pipes)
        self.pending = True
        for pipe, a in zip(self.pipes, args):
            pipe.send((name, a))

    def finish(self):
        assert self.pending
        rows = [self.receive(pipe) for pipe in self.pipes]
        self.pending = False
        return rows

    def call(self, name, args):
        self.submit(name, args)
        return self.finish()

    def close(self):
        # A failed in-flight call may leave workers blocked on sending a large trace.
        # Terminate only this object's workers in that case, never unrelated processes.
        if self.pending:
            for p in self.processes:
                if p.is_alive(): p.terminate()
            for p in self.processes: p.join(10)
        else:
            super().close()
        for pipe in self.pipes: pipe.close()


def rollout_pair(policy, farms, snapshot, commands, futures, end_step=400, full=True):
    """Round-robin two candidates, each with its original entire future batch.

    Only scheduling changes: observation, future/step seed, model batch, commands,
    terminal handling and trace assembly match the original serial rollout.
    """
    assert 1 <= len(commands) <= len(farms) <= 2
    b = len(futures)
    assert all(len(f.pipes) == b for f in farms)
    assert 60 < end_step <= 400
    start = time.perf_counter()
    groups = []
    for farm, command in zip(farms, commands):
        obs = farm.call('restore', [(snapshot,)] * b)
        groups.append(dict(obs=obs, traces=[[] for _ in futures], states=[[] for _ in futures],
                           chunk=0, inference_seconds=0., physics_seconds=0., receive_wait_seconds=0.,
                           queries=0, done=False, rows=None))
    restore_seconds = time.perf_counter() - start
    for farm, command in zip(farms, commands):
        farm.submit('timed_commands', [(command[:min(6, end_step-60)], full)] * b)
    while not all(g['done'] for g in groups):
        for farm, g in zip(farms, groups):
            if g['done']: continue
            before = time.perf_counter()
            rows = farm.finish()
            g['receive_wait_seconds'] += time.perf_counter() - before
            g['physics_seconds'] += max(r['worker_seconds'] for r in rows)
            g['rows'] = rows
            for i, row in enumerate(rows):
                g['traces'][i].extend(row['trace']); g['states'][i].extend(row['integration'])
            if all(row['success'] or row['step'] >= end_step for row in rows):
                g['done'] = True
                continue
            g['chunk'] += 1
            g['obs'] = [r['obs'] for r in rows]
            before = time.perf_counter()
            bank = policy.bank(g['obs'], [seed_for('continuation', snapshot['source'], int(f), g['chunk']) for f in futures])
            actions = bank['commands'][np.arange(b), bank['choices']]
            g['inference_seconds'] += time.perf_counter() - before
            g['queries'] += 1
            step = min(6, end_step - (60 + 6*g['chunk']))
            assert step > 0
            farm.submit('timed_commands', [(a[:step], full) for a in actions])
    results = [dict(rows=g['rows'], traces=[trace_arrays(t) for t in g['traces']],
                    integration=[np.asarray(x) for x in g['states']],
                    inference_seconds=g['inference_seconds'], physics_seconds=g['physics_seconds'],
                    queries=g['queries']) for g in groups]
    wall = time.perf_counter() - start
    for r in results: r['elapsed'] = wall
    timing = dict(pair_wall_seconds=wall, restore_seconds=restore_seconds,
                  group_chunks=[g['chunk']+1 for g in groups],
                  inference_seconds=[g['inference_seconds'] for g in groups],
                  worker_seconds=[g['physics_seconds'] for g in groups],
                  receive_wait_seconds=[g['receive_wait_seconds'] for g in groups])
    return results, timing


def execution_contract(cfg, original):
    """Only resource/scheduling fields may differ from the approved protocol."""
    assert {k:v for k,v in cfg.items() if k not in ('resources', 'pipeline')} == {
        k:v for k,v in original.items() if k != 'resources'}
    r = cfg['resources']; p = cfg['pipeline']
    assert r['gpus'] == 1 and r['cpus'] == 32 and r['memory_GiB'] == 96
    assert r['wall_seconds'] == 57300 and r['no_automatic_retries']
    assert p['previous_gpu_seconds'] == 207 and p['groups'] == 2 and p['lanes_per_group'] == 16
    assert r['wall_seconds'] + p['previous_gpu_seconds'] <= original['resources']['wall_seconds']
    assert r['cpus'] * r['wall_seconds'] / 60 <= 30720
    assert p['profile_pair_slots'] == [[0, 1], ['native', 0], [0, 'native'], [1, 0]]
    assert p['profiling_rule'] == 'maximum_all_pairs_wall_plus_write_times_57_over_minimum_group_chunks'
    return True


def pipeline_gate(cfg, profile, remaining_seconds, space):
    samples = profile['pair_samples']
    assert len(samples) == 4 * len(cfg['engineering_sources'])
    assert all(len(s['group_chunks']) == 2 and min(s['group_chunks']) > 0 for s in samples)
    rates = [(s['pair_wall_seconds'] + s['serialization_seconds']) * 57 / min(s['group_chunks']) for s in samples]
    assert np.isfinite(rates).all() and min(rates) > 0
    pairs = (len(cfg['source_ids']) + len(cfg['order_checks'])) * ((cfg['candidates']+1)//2)
    overhead = max(s['source_setup_seconds'] for s in profile['sources']) * len(cfg['source_ids'])
    required = (max(rates)*pairs + overhead)*cfg['gate']['time_safety_multiplier'] + cfg['gate']['audit_reserve_seconds'] + cfg['gate']['stop_reserve_seconds']
    storage_ok = (space['free_bytes'] >= cfg['gate']['conservative_output_bytes']+cfg['gate']['project_reserve_bytes'] and
                  space['free_inodes'] >= cfg['gate']['conservative_output_inodes']+cfg['gate']['project_reserve_inodes'])
    return dict(passed=required < remaining_seconds and storage_ok,
                scientific_collection_started=False, pair_groups=pairs,
                all_normalized_pair_seconds=rates, maximum_pair_seconds=max(rates),
                source_setup_total_seconds=overhead, projected_seconds=required,
                remaining_seconds=remaining_seconds, storage_passed=storage_ok, space=space,
                cold_start_seconds=profile['cold_start_seconds'],
                cold_start_already_charged_to_deadline=True,
                previous_gpu_seconds=cfg['pipeline']['previous_gpu_seconds'])
