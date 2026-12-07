import json
import subprocess
from types import SimpleNamespace

import pytest
from bioalgo.copykat_panel import require_previous_copykat_terminal


@pytest.fixture
def prior(tmp_path):
    marker=tmp_path/'attempt-000/copykat/container-id.txt'
    marker.parent.mkdir(parents=True)
    marker.write_text('a'*64)
    return tmp_path


@pytest.mark.parametrize('running,status',[(True,'running'),(False,'created'),(True,'restarting')])
def test_live_or_unstarted_container_must_not_be_duplicated(prior,monkeypatch,running,status):
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:SimpleNamespace(stdout=json.dumps([
        {'Id':'a'*64,'State':{'Running':running,'Status':status}}])))
    with pytest.raises(RuntimeError,match='do not relaunch'):
        require_previous_copykat_terminal(prior)


def test_observation_failure_cannot_be_treated_as_terminal(prior,monkeypatch):
    def unavailable(*a,**k):
        raise subprocess.CalledProcessError(1,a[0])
    monkeypatch.setattr(subprocess,'run',unavailable)
    with pytest.raises(RuntimeError,match='cannot be verified'):
        require_previous_copykat_terminal(prior)


def test_verified_exit_permits_journal_retry(prior,monkeypatch):
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:SimpleNamespace(stdout=json.dumps([
        {'Id':'a'*64,'State':{'Running':False,'Status':'exited','ExitCode':1}}])))
    require_previous_copykat_terminal(prior)
