from hashlib import sha256
import json

import pytest

from bioalgo import candidate_submission as submission
from bioalgo import partition_pilot


def test_unchanged_measured_submission_remains_in_the_edit_session(tmp_path):
    src='"""Old docs."""\nvalue=1\n'
    digest=sha256(src.encode()).hexdigest()
    packet=partition_pilot.authorize_trial({'candidate_sha256':digest,'partition_pilot':{'candidate_sha256':digest}})
    fields={'candidate.py':src,'experiment-evidence.json':json.dumps(packet)}
    baseline=submission._measured_trial_parent(fields)
    (tmp_path/'candidate.py').write_text('"""New docs."""\n# only a comment\nvalue = 1\n')
    (tmp_path/'design.md').write_text("Revised notes")
    submitted=[]
    tool=submission.make_candidate_submission(tmp_path,submitted,trial_parent=baseline)
    rejected=tool.invoke({})
    assert 'unchanged executable' in str(rejected).lower() and not submitted
    accepted=tool.invoke({'candidate_content':'value=2\n'})
    assert submitted or 'accepted' in str(accepted).lower()


def test_only_source_bound_development_trials_require_new_programs():
    assert submission._measured_trial_parent({'experiment-evidence.json':'{}'}) is None
    assert submission._measured_trial_parent({'experiment-evidence.json':'[]'}) is None
    text='x=1\n'
    digest=sha256(text.encode()).hexdigest()
    e=partition_pilot.authorize_trial({'candidate_sha256':digest,'partition_pilot':{'candidate_sha256':digest}})
    with pytest.raises(ValueError,match='measured parent'):
        submission._measured_trial_parent({'candidate.py':'x=2\n','experiment-evidence.json':json.dumps(e)})
    assert 'Promotion requires' in e['development_trial']['permission']
