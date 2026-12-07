"""Relative comparison orchestration with deterministic simulator doubles."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest

import run_policy_refinement_pilot as runner
from test_run_policy_refinement_pilot import Services, Scorer, IDENTITY


def config():
    path = Path(__file__).resolve().parents[1] / 'configs/relative_refinement_2026-12-06.json'
    value = json.loads(path.read_text())
    value['relative_model_manifest_sha256'] = 'a' * 64
    value['mulligan_policy_sha256'] = IDENTITY
    return value


class Original(Scorer):
    def score(self, prefix_path, observation, commands):
        result = super().score(prefix_path, observation, commands)
        result['test_command_x'] = commands[:, 0, 0].copy()
        return result


class Relative:
    def score(self, original):
        x = original['test_command_x'].astype(float)
        return {'scores_relative': x-x[0], 'scores_absolute': x,
                'receipt': {'training_performed': False, 'continuation_outcomes_are_inputs': False}}


def test_new_config_is_exactly64_fresh_and_freezes_model():
    cfg = config(); runner.validate_protocol(cfg)
    for mutate in [lambda c: c['sources']['fresh'].pop(),
                   lambda c: c['sources']['fresh'].__setitem__(0, 69100),
                   lambda c: c.update(relative_model_manifest_sha256='PENDING'),
                   lambda c: c.update(primary='foresight_minus_uniform'),
                   lambda c: c.update(bootstrap_seed=2026120101),
                   lambda c: c['relative_scorer_training']['development_source_ids'].append(69200)]:
        changed = copy.deepcopy(cfg); mutate(changed)
        with pytest.raises(ValueError): runner.validate_protocol(changed)


def test_relative_and_absolute_choices_lock_before_first_outcome(tmp_path):
    cfg=config(); services=Services(failure_slot=3)
    services.scorer=runner.RelativeScoringExtension(Original(), Relative())
    original_rollout=services.rollout
    def checked(*args):
        lock=runner.read(services.directory/'choice-lock.json')
        for name in ('relative', 'absolute', 'endpoint_relative', 'endpoint_absolute'):
            assert lock['choices'][name] == 2
        assert lock['choices']['bend_relative'] == 10
        assert lock['choices']['bend_absolute'] == 10
        recorded=np.load(services.directory/'scores.npz')
        assert recorded['scores_relative'][0] == recorded['scores_relative'][1] == recorded['scores_relative'][3] == 0
        return original_rollout(*args)
    services.rollout=checked
    result=runner.run_source(69200,'fresh',tmp_path/'source',cfg,IDENTITY,services,check_order=True)
    assert result['complete'] and result['futures'] == list(range(100,108))
    assert result['unique_executable_chunks'] == 2 and services.rollout_calls == 5
    assert runner.read(tmp_path/'source/score-receipt.json')['relative_scorer']['training_performed'] is False


def test_empty_runtime_dev_is_frozen_without_new_training(tmp_path):
    cfg=config(); lock=runner.freeze_development(tmp_path,cfg)
    assert lock['sources'] == [] and lock['completed_source_sha256'] == {}
    assert not lock['settings_changed'] and not lock['added_methods']
    assert (tmp_path/'dev').is_dir()


def test_resource_gate_counts64_and_preserves_full_horizon_margin():
    cfg=config(); measurement={'prefix_seconds':1.,'construction_scoring_seconds':2.,
        'outcome_seconds':1.,'outcome_executed_steps':2720,'lanes':8,
        'prefix_construction_bytes':1000,'outcome_bytes':1000}
    gate=runner.project_resources(measurement,cfg,10000,
        {'available_bytes':10**10,'available_inodes':10000})
    assert gate['science_sources'] == gate['fixed_cohort_sources'] == gate['fresh_sources'] == 64
    assert gate['development_sources'] == 0 and gate['projected_inodes'] == 4598
    assert gate['projected_seconds_including_reserve'] == 1.5*(64*21+2*19+4*40)+1800
    assert gate['passed']
    measurement['outcome_executed_steps']=272
    padded=runner.project_resources(measurement,cfg,100000,
        {'available_bytes':10**10,'available_inodes':10000})
    assert padded['full_horizon_scaling'] == 10


def test_relative_bad_nominal_and_duplicate_scores_fail_before_execution(tmp_path):
    class Broken(Relative):
        def score(self, original):
            result=super().score(original);result['scores_relative'][0]=1.;return result
    services=Services();services.scorer=runner.RelativeScoringExtension(Original(),Broken())
    with pytest.raises(ValueError,match='Identical commands|Nominal improvement'):
        runner.run_source(69200,'fresh',tmp_path/'source',config(),IDENTITY,services)
    assert services.rollout_calls == 0
