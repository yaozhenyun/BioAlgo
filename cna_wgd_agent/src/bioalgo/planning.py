"""Deterministic validation of the frozen two-candidate planning contract."""
from .contracts import TaskSpec


def plan_submission_schema() -> dict:
    """Expose the frozen contract in the tool schema, not just in prose."""
    schema = TaskSpec.model_json_schema()
    definitions = schema.pop('$defs', {})
    fields = schema['properties']
    fields['id'] = {'type': 'string', 'enum': ['research', 'develop-a', 'develop-b', 'evaluate', 'critic']}
    fields['output_contract'] = {'type': 'object', 'properties': {
        'requires_artifacts': {'type': 'boolean', 'const': True}},
        'required': ['requires_artifacts'], 'additionalProperties': False}
    fields['input_artifacts'] = {'type': 'array', 'maxItems': 0, 'items': {'type': 'string'}}
    fields['execution_status'] = {'type': 'string', 'const': 'pending'}
    fields['scientific_outcome'] = {'type': 'string', 'const': 'not evaluated'}
    schema['required'] = sorted(set(schema.get('required', [])) | {
        'id', 'question', 'dependencies', 'executor_role', 'output_contract'})
    return {'type': 'object', 'properties': {'tasks': {
        'type': 'array', 'minItems': 5, 'maxItems': 5, 'items': schema,
        'description': 'Exactly one research, develop-a, develop-b, evaluate and critic task. '
        'Dependencies respectively: [planning], [research], [research], [develop-a, develop-b], [evaluate]. '
        'Roles respectively: researcher, developer, developer, deterministic, critic.'}},
        'required': ['tasks'], 'additionalProperties': False, '$defs': definitions}


PLAN_CORRECTION = (
    'Plan validation failed. Submit a complete replacement with exactly five distinct tasks: '
    'research (researcher, dependencies [planning]); develop-a and develop-b '
    '(developer, dependencies [research]); evaluate (deterministic, dependencies [develop-a, develop-b]); '
    'critic (critic, dependencies [evaluate]). Every output_contract must be exactly '
    '{"requires_artifacts":true}. No input_artifacts; execution_status pending; '
    'scientific_outcome not evaluated. Keep each question concise. No artifact was saved.'
)


def validate_plan_document(document: dict) -> list[TaskSpec]:
    proposal = [TaskSpec.model_validate(item) for item in document['tasks']]
    expected = {'research': ['planning'], 'develop-a': ['research'], 'develop-b': ['research'],
                'evaluate': ['develop-a', 'develop-b'], 'critic': ['evaluate']}
    roles = {'research': 'researcher', 'develop-a': 'developer', 'develop-b': 'developer',
             'evaluate': 'deterministic', 'critic': 'critic'}
    if len(proposal) != len(expected) or {task.id for task in proposal} != set(expected):
        raise ValueError('Plan must contain exactly the five distinct approved tasks')
    for task in proposal:
        if set(task.dependencies) != set(expected[task.id]) or task.executor_role != roles[task.id]:
            raise ValueError('Plan violates the frozen dependencies or executor roles')
        if task.execution_status != 'pending' or task.scientific_outcome != 'not evaluated':
            raise ValueError('Planner cannot predeclare execution or scientific outcomes')
        if task.output_contract != {'requires_artifacts': True} or task.input_artifacts:
            raise ValueError('Planner cannot bypass artifact checks or add input files')
    return proposal
