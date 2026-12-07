"""Compile-only candidate validation; no candidate code is executed/imported."""
import ast
import json

import pytest

from bioalgo.autonomous import check_candidate_code
from bioalgo.candidate_submission import make_candidate_submission


@pytest.mark.parametrize('source,message', [
    ('value = 1\nreturn value\n', "'return' outside function"),
    ('break\n', "'break' outside loop"),
    ('def infer():\n    nonlocal missing\n', 'no binding for nonlocal'),
])
def test_compiler_semantic_errors_are_rejected_without_rewriting(tmp_path, source, message):
    # These are the gap: each is a valid AST, but not a valid Python module.
    assert isinstance(ast.parse(source), ast.Module)
    path = tmp_path / 'candidate.py'
    path.write_text(source, encoding='utf-8')
    before = path.read_bytes()

    result = check_candidate_code(path)

    assert result['passed'] is False
    assert result['reason'].startswith('SyntaxError line ')
    assert message in result['reason']
    assert path.read_bytes() == before


def test_valid_candidate_function_is_accepted(tmp_path):
    path = tmp_path / 'candidate.py'
    path.write_text('import math\n\ndef infer(value):\n    return math.isfinite(value)\n',
                    encoding='utf-8')
    assert check_candidate_code(path)['passed'] is True


def test_screen_never_imports_or_executes_candidate(tmp_path):
    path = tmp_path / 'candidate.py'
    path.write_text('import nonexistent_candidate_dependency_for_compile_test\n'
                    'raise AssertionError("candidate must not execute during screening")\n',
                    encoding='utf-8')
    assert check_candidate_code(path)['passed'] is True


@pytest.mark.parametrize('source', [
    'import bioalgo\n',
    'from st_cnabench import evaluator\n',
    'import requests as client\n',
    'from urllib.request import urlopen\n',
    'import socket\n',
    'def infer():\n    import subprocess\n',
])
def test_compile_check_preserves_direct_import_guards(tmp_path, source):
    path = tmp_path / 'candidate.py'
    path.write_text(source, encoding='utf-8')
    result = check_candidate_code(path)
    assert result['passed'] is False
    assert 'prohibited project/network/process dependency' in result['reason']


def test_submission_rejects_module_return_and_keeps_draft_editable(tmp_path):
    path = tmp_path / 'candidate.py'
    source = 'return 1\n'
    path.write_text(source, encoding='utf-8')
    (tmp_path / 'design.md').write_text('Fixture design, not a scientific result.', encoding='utf-8')
    submitted = []
    submit = make_candidate_submission(tmp_path, submitted)

    response = json.loads(submit.invoke({}))

    assert response['accepted'] is False
    assert response['errors'][0]['file'] == 'candidate.py'
    assert "'return' outside function" in response['errors'][0]['reason']
    assert submitted == []
    assert path.read_text(encoding='utf-8') == source
    path.write_text('def infer():\n    return 1\n', encoding='utf-8')
    submit.invoke({})
    assert len(submitted) == 1
