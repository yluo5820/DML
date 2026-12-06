import copy
import json
from pathlib import Path

import numpy as np
import pytest

from check_policy_refinement_workflow import emitted_bank, validate_scope, FIXED_SLOTS


def test_excluded_scope_only():
    config = json.loads(Path('configs/policy_refinement_pilot_2026-12-01.json').read_text())
    validate_scope(config, 66990, FIXED_SLOTS)
    validate_scope(config, 66991, FIXED_SLOTS)
    for source in (69000, 69100, 66992):
        with pytest.raises(ValueError, match='excluded engineering'):
            validate_scope(config, source, FIXED_SLOTS)
    with pytest.raises(ValueError, match='Fixed engineering chunks'):
        validate_scope(config, 66990, (0, 3, 11))


def test_engineering_rejects_fallback_and_command_changes():
    nominal = np.zeros((6, 7), dtype=np.float32)
    proposals = [{'accepted': True, 'commands': nominal.copy(), 'receipt': {},
                  'rejection_reason': None} for _ in range(18)]
    bank, rows = emitted_bank(proposals, nominal)
    assert bank.shape == (18, 6, 7) and len(rows) == 18
    changed = copy.deepcopy(proposals)
    changed[2]['accepted'] = False
    with pytest.raises(ValueError, match='rejected slot2'):
        emitted_bank(changed, nominal)
    changed = copy.deepcopy(proposals)
    changed[2]['commands'][0, 3] = 0.1
    with pytest.raises(ValueError, match='Rotation/gripper'):
        emitted_bank(changed, nominal)
    changed = copy.deepcopy(proposals)
    changed[0]['commands'][0, 0] = 0.1
    with pytest.raises(ValueError, match='Nominal bypass'):
        emitted_bank(changed, nominal)
    changed = copy.deepcopy(proposals)
    changed[2]['commands'][0, 0] = 1.1
    with pytest.raises(ValueError, match='Invalid emitted'):
        emitted_bank(changed, nominal)
