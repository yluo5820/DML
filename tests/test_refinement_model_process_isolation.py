"""MuJoCo compiler isolation regression, without advancing any simulation."""
from pathlib import Path
import subprocess
import sys

import pytest


NATIVE = '<mujoco model="native"><worldbody><geom name="native_geom" type="sphere" size=".1"/></worldbody></mujoco>'
PREDICTOR = '<mujoco model="predictor"><worldbody><geom name="predictor_geom" type="box" size=".1 .2 .3"/></worldbody></mujoco>'


def saved_xml(mujoco, model, path):
    mujoco.mj_saveLastXML(str(path), model)
    return Path(path).read_bytes()


def test_second_model_in_same_process_changes_native_last_xml(tmp_path):
    mujoco = pytest.importorskip('mujoco')
    native = mujoco.MjModel.from_xml_string(NATIVE)
    before = saved_xml(mujoco, native, tmp_path / 'before.xml')
    mujoco.MjModel.from_xml_string(PREDICTOR)
    after = saved_xml(mujoco, native, tmp_path / 'after.xml')
    assert before != after
    assert b'predictor' in after and b'native' in before


def test_isolated_model_construction_preserves_native_xml_bytes(tmp_path):
    mujoco = pytest.importorskip('mujoco')
    native = mujoco.MjModel.from_xml_string(NATIVE)
    before = saved_xml(mujoco, native, tmp_path / 'before.xml')
    subprocess.run([sys.executable, '-c', 'import mujoco,sys;mujoco.MjModel.from_xml_string(sys.argv[1])',
                    PREDICTOR], check=True, timeout=30)
    after = saved_xml(mujoco, native, tmp_path / 'after.xml')
    assert before == after
