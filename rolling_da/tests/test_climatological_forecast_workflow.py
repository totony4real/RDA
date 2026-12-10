from types import SimpleNamespace
from unittest.mock import Mock

import hypothesis
import hypothesis.strategies as st
import pytest

import rolling_da.workflows.climatological_forecast as workflow
from rolling_da.workflows import get_workflow_builder


@hypothesis.given(alt_id=st.from_regex(r'exp_[0-9a-f]{8}', fullmatch=True))
def test_workflow_is_one_decode_trajectory_task(alt_id):
    # Its outputs sit where every decoded trajectory's do.
    forecast = Mock()
    context = SimpleNamespace(experiment=SimpleNamespace(alt_id=alt_id), output_dir='out')
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(workflow, 'climatological_forecast', forecast)
        task = get_workflow_builder('climatological_forecast')(SimpleNamespace(alt_id=alt_id))
        task.function(context)

    assert task.name == 'decode_trajectory'
    assert not task.dependencies
    forecast.assert_called_once_with(alt_id, 'out')
