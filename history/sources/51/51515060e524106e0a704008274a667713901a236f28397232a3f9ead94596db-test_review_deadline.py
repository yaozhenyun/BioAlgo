from pathlib import Path

import pytest
import yaml

from bioalgo import copykat_campaign as campaign
from bioalgo.campaign_limits import RoundDeadline, RoundDeadlineExceeded, campaign_limits


@pytest.mark.parametrize("has_parent,reserve", [(False, 240), (True, 300)])
@pytest.mark.parametrize("timing", ["unrestricted", "absent", "below", "exact", "above", "expired"])
def test_boundary_review_admission(has_parent, reserve, timing):
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "dual.yaml").read_bytes())
    unrestricted = campaign_limits(config)["round_timeout_seconds"]
    assert config["engineering_limits"]["mode"] == "unrestricted" and unrestricted is None
    seconds = {"unrestricted": unrestricted, "absent": None, "below": reserve - 1,
               "exact": reserve, "above": reserve + 1, "expired": 0}[timing]
    deadline = None if timing == "absent" else RoundDeadline(seconds, clock=lambda: 0)
    parent = {"id": "seed", "correctness": "passed", "code": {"sha256": "parent"}} if has_parent else {}
    stages = []

    def stage(name, inputs, execute):
        stages.append((name, inputs["parent"]))
        return {"status": "admitted"}

    def run():
        return campaign.boundary_review_evidence({}, parent, stage=stage, name="boundary",
            image="test", limits={}, timeout=600, round_deadline=deadline)

    if timing == "expired":
        with pytest.raises(RoundDeadlineExceeded):
            run()
        assert not stages
    elif timing == "below":
        assert run()["status"] == "not_run"
        assert not stages
    else:
        assert run()["status"] == "admitted"
        assert stages == [("boundary", "parent" if has_parent else None)]
