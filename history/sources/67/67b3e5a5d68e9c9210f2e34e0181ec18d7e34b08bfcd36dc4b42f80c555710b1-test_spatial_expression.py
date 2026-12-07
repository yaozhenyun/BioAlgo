from pathlib import Path
import ast
import hashlib
import pytest
from bioalgo import workers, copykat_campaign

ROLES=('idea_generator','experiment_manager','developer','code_reviewer','performance_analyst')

@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('round_number',[1,3])
def test_fusion_is_live_for_both_routes(role,round_number):
    for lane in ('parent','denovo'):
        prompt,files=workers.dual_development_context(lane,round_number,role,'TASK',{})
        assert prompt.startswith('TASK')
        assert 'locally denoised RNA features' in prompt
        assert 'within-section graph' in prompt
        assert 'number of groups data-driven' in prompt
        assert 'favorable silhouette alone' in prompt
        assert 'within-section expression or neighbor coordinates shuffled' in prompt
        assert 'do not smooth discovery and validation features together' in prompt
        assert workers._SPATIAL_EXPRESSION_ROLE[role] in prompt
        if lane=='denovo':
            assert not files and workers.PARENT_PARTITION_REFERENCE not in prompt
        elif round_number==1 and role in ('experiment_manager','developer','code_reviewer'):
            card=files[workers.PARENT_PARTITION_REFERENCE]
            assert hashlib.sha256(card.encode()).hexdigest()==workers._PARENT_PARTITION_REF_SHA

def test_controller_passes_guidance_before_developer_context():
    module=ast.parse(Path(copykat_campaign.__file__).read_text())
    stage=next(n for n in ast.walk(module) if isinstance(n,ast.FunctionDef) and n.name=='model_stage')
    calls={n.func.id:n for n in ast.walk(stage) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
    assert calls['dual_development_context'].lineno<calls['focused_developer_handoff'].lineno
