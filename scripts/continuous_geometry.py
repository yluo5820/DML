"""Frozen geometry scoring and the approved one-dimensional search rules.

No simulator outcomes are accepted by this module. All action queries share
the unchanged nominal history/context and the same executable rounding path.
"""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtr, ndtri, expit
import torch

from geometry_fresh import Detector, GeometryHead, verify_bundle
from dml_pilot.mechanism_actions import correct_chunk, audit_correction

ANCHORS = (0., -1., -.5, .5, 1.)
METHODS = ('nominal', 'grid5', 'uniform37', 'cem37')
MANIFEST = '2bda16343348deca3e5be3b156541ef73a49f410231a2a8653062a3316151049'


def search_seed(source):
    key = json.dumps([2026110102, 'continuous-search', int(source)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


class FrozenScore:
    def __init__(self, bundle, nominal_features, full):
        self.full = np.asarray(full).copy()
        self.x = np.asarray(nominal_features).copy()
        assert self.x.shape == (6, 127) and self.x.dtype == np.float32
        assert self.full.shape == (10, 10) and self.full.dtype == np.float32
        np.testing.assert_array_equal(self.x[-1, 46:126], self.full[1:9].ravel())
        self.bundle = Path(bundle)
        self.heads, self.common = [], []
        # Loading a frozen model must not change the continued policy's RNG.
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            for seed in (11, 22, 33):
                saved = torch.load(self.bundle/f'object_centered-{seed}.pt', map_location='cpu', weights_only=False)
                assert saved['representation'] == 'object_centered' and saved['update'] == 100 and saved['seed'] == seed
                p = saved['parent']; parent = Detector(p['hidden'], p['norm'])
                parent.load_state_dict(p['state']); parent.eval()
                v = torch.from_numpy(self.x[None])
                h = parent.encoder((v-parent.mean)/parent.scale)
                h, _ = parent.recurrent(torch.cat([h, parent.future(h)], -1))
                n = saved['context_normalization']
                context = ((h[0, -1].numpy()-n['mean'])/n['scale']).astype(np.float32).astype(float)
                m = saved['position_means']; obj = (self.x[-1, 23:26].astype(float)-m['object'])/.01
                eef = (self.x[-1, 37:40].astype(float)-m['eef'])/.01
                nominal = (self.full[1:9, :3].ravel().astype(float)-m['nominal'])/.01
                common = np.r_[context, obj, eef, nominal]
                common[67:70] -= obj; common[70:94] -= np.tile(obj, 8)
                head = GeometryHead(); head.load_state_dict(saved['head']); head.eval()
                self.common.append(common); self.heads.append(head)
        self.reset_cache()

    def reset_cache(self):
        self.cache = {}; self.head_evaluations = 0

    def candidate(self, z):
        if not np.isfinite(z) or not -1 <= z <= 1:
            raise ValueError('Correction amplitude must be finite and in [-1,1]')
        return correct_chunk(self.full, np.array([z, 0., 0.]), np.full(3, .01))

    def query(self, z):
        candidate = self.candidate(float(z))
        digest = hashlib.sha256(candidate.tobytes()).hexdigest()
        if digest not in self.cache:
            residual = (candidate[1:9, :3].astype(float)-self.full[1:9, :3].astype(float)).ravel()/.01
            logits = []
            with torch.inference_mode():
                for common, head in zip(self.common, self.heads):
                    # Fixed one-row inference for every query: ordering and query
                    # batch sizes cannot change the floating-point evaluation path.
                    feature = np.r_[common, residual].astype(np.float32)
                    logits.append(float(head(torch.from_numpy(feature[None]))[0]))
            self.cache[digest] = logits; self.head_evaluations += 1
        logits = self.cache[digest]
        score = float(np.mean(logits))
        return {'z': float(z), 'action_sha256': digest, 'member_success_logits': logits,
                'score': score, 'probability': float(expit(score))}


def best(rows):
    return min(rows, key=lambda row: (-row['score'], row['slot']))


def search(score, method, source):
    assert method in METHODS
    score.reset_cache(); start = time.perf_counter(); queries = []; rounds = []
    def query(z):
        row = dict(score.query(z)); row['slot'] = len(queries); queries.append(row); return row
    for z in ANCHORS[:1] if method == 'nominal' else ANCHORS:
        query(z)
    incumbent = best(queries)
    if method == 'uniform37':
        for k in range(37):
            if k not in (0, 9, 18, 27, 36): query(-1+k/18)
        incumbent = best(queries)
    elif method == 'cem37':
        rng = np.random.default_rng(search_seed(source)); mu, sigma = 0., .5
        for iteration in range(4):
            lo, hi = float(ndtr((-1-mu)/sigma)), float(ndtr((1-mu)/sigma))
            assert hi > lo
            uniforms = rng.uniform(lo, hi, 8)
            uniforms = np.clip(uniforms, np.nextafter(0., 1.), np.nextafter(1., 0.))
            proposals = np.clip(mu+sigma*ndtri(uniforms), -1., 1.)
            previous = incumbent; population = [query(z) for z in proposals]
            ranked = sorted([previous, *population], key=lambda row: (-row['score'], row['slot']))
            elites, seen = [], set()
            for row in ranked:
                if row['action_sha256'] not in seen:
                    elites.append(row); seen.add(row['action_sha256'])
                if len(elites) == 2: break
            before = [mu, sigma]
            if len(elites) == 2:
                values = [r['z'] for r in elites]
                mu = .5*mu + .5*float(np.mean(values))
                sigma = max(.05, .5*sigma+.5*float(np.std(values)))
            incumbent = best(queries)
            rounds.append({'iteration': iteration, 'distribution_before': before,
                           'uniform_cdf_draws': uniforms.tolist(), 'proposal_slots': [r['slot'] for r in population],
                           'elite_slots': [r['slot'] for r in elites], 'distribution_after': [mu, sigma],
                           'incumbent_slot': incumbent['slot']})
    assert len(queries) == {'nominal': 1, 'grid5': 5, 'uniform37': 37, 'cem37': 37}[method]
    return {'method': method, 'seed': search_seed(source) if method == 'cem37' else None,
            'queries': queries, 'rounds': rounds, 'choice': dict(incumbent),
            'score_slots': len(queries), 'unique_head_evaluations': score.head_evaluations,
            'duplicate_slots': len(queries)-score.head_evaluations,
            'seconds': time.perf_counter()-start}


def choices(score, source):
    records = {m: search(score, m, source) for m in METHODS}
    selected = {m: records[m]['choice'] for m in METHODS}
    for m in ('uniform37', 'cem37'):
        assert selected[m]['score'] >= selected['grid5']['score']
    for row in selected.values():
        audit_correction(score.full, score.candidate(row['z']), [row['z'], 0, 0], [.01]*3)
    return records


def sweep(score):
    score.reset_cache()
    rows = [dict(score.query(z), slot=i) for i, z in enumerate(np.linspace(-1, 1, 1001))]
    return {'points': rows, 'best': best(rows), 'approximate_only': True}


def without_timing(value):
    if isinstance(value, dict): return {k: without_timing(v) for k, v in value.items() if k != 'seconds'}
    if isinstance(value, list): return [without_timing(v) for v in value]
    return value
