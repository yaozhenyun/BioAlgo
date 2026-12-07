"""Replay bounded traceback metadata; no scientific/model calls or new arrays."""
from pathlib import Path
import hashlib,json
import pytest
from bioalgo.campaign_evidence import execution_summary,semantics_feedback
from bioalgo.campaign_feedback import encode_feedback

R=Path(__file__).resolve().parents[1]
def app(tmp_path,text,status='failed'):
    p=tmp_path/'process.log';p.write_text(text)
    return {'status':status,'job':{'log_path':str(p),'exit_code':0 if status=='completed' else 1}}
def expected(line=421):
    return {'exception_class':'_UFuncNoLoopError','candidate_line':line,
            'provenance':'candidate_writable_python_traceback'}
@pytest.mark.parametrize('prefix',['numpy._core._exceptions','numpy.core._exceptions'])
def test_allowlisted_numpy_class_reaches_feedback_without_private_payload(tmp_path,prefix):
    text=('Traceback (most recent call last):\n'
          '  File "/PRIVATE_PATIENT/candidate.py", line 421, in SECRET_FUNCTION\n'
          '    np.min(PRIVATE_INPUT)\n'
          '  File "/PRIVATE_LIBRARY/numpy.py", line 98, in PRIVATE_LIBRARY_FUNCTION\n'
          +prefix+'._UFuncNoLoopError: PRIVATE_PATIENT sk-secret [1,2,3]\n')
    result=semantics_feedback({'checks':{'execution':{'status':'failed'}},
                              'cases':{'original':app(tmp_path,text)}})
    assert result['execution']['case_diagnostics']['original']['python_exception']==expected()
    encoded=encode_feedback({'input_semantics':result},10000)
    assert json.loads(encoded)['input_semantics']['execution']['case_diagnostics']['original']['python_exception']==expected()
    for forbidden in ('PRIVATE','SECRET','sk-secret','[1,2,3]','numpy.', 'np.min'):
        assert forbidden not in encoded

@pytest.mark.parametrize('error',[
    'PRIVATE._UFuncNoLoopError',
    'numpy._core._exceptions.PRIVATE_PATIENTError',
    'numpy._core._exceptions._UFuncNoLoopErrorExtra',
    'numpy._core._exceptions._UFuncNoLoopError.PRIVATE',
    'evil.numpy._core._exceptions._UFuncNoLoopError',
    'numpy._core._exceptions._UFuncNoLoopErrorSuffixError',
    'PRIVATE._UFuncNoLoopErrorException',
    '_UFuncNoLoopError',
])
def test_unknown_names_never_leak_or_reuse_candidate_frame(tmp_path,error):
    text='  File "/work/candidate.py", line 421\n'+error+': private\n'
    summary=execution_summary(app(tmp_path,text))
    assert summary['python_exception'] is None
    assert 'PRIVATE' not in json.dumps(summary)
    # Every syntactic exception terminator must consume the frame.
    if error.rsplit('.',1)[-1].endswith(('Error','Exception')):
        assert execution_summary(app(tmp_path,text+'ValueError: secret\n'))['python_exception'] is None

@pytest.mark.parametrize('text',[
    'numpy._core._exceptions._UFuncNoLoopError: secret\n',
    '  File "/work/other.py", line 421\nnumpy._core._exceptions._UFuncNoLoopError: secret\n',
    '  File "/work/candidate.py", line 0\nnumpy._core._exceptions._UFuncNoLoopError: secret\n',
    '  File "/work/candidate.py", line 421\n'+'x\n'*129+'numpy._core._exceptions._UFuncNoLoopError: secret\n',
])
def test_numpy_error_requires_nearby_valid_candidate_frame(tmp_path,text):
    assert execution_summary(app(tmp_path,text))['python_exception'] is None

def test_completed_numpy_error_is_not_reported(tmp_path):
    text='  File "/work/candidate.py", line 421\nnumpy._core._exceptions._UFuncNoLoopError: secret\n'
    assert 'python_exception' not in execution_summary(app(tmp_path,text,status='completed'))

def test_numpy_chain_reports_last_attributable_class(tmp_path):
    text=('  File "/work/candidate.py", line 17\nValueError: private\n'
          '  File "/work/candidate.py", line 421\nnumpy._core._exceptions._UFuncNoLoopError: secret\n'
          '  File "/work/other.py", line 5\nRuntimeError: unknown\n')
    assert execution_summary(app(tmp_path,text))['python_exception']==expected()

def test_actual_ten_failed_input_receipts_recover_candidate_line_without_changing_verdicts():
    replay=json.loads((R/'evidence/diagnostic-replay.json').read_text())
    for p,h in replay['sources'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    path=next(Path(p) for p in replay['sources'] if p.endswith('/round-001-semantics/attempt-000/result.json'))
    raw=json.loads(path.read_text())
    assert 'cases' in raw and 'checks' in raw
    before=json.loads(json.dumps(raw))
    safe=semantics_feedback(raw)
    assert raw==before
    assert {k:v for k,v in safe.items() if k!='execution'}=={k:v for k,v in raw['checks'].items() if k!='execution'}
    diagnostics=safe['execution']['case_diagnostics']
    assert len(diagnostics)==10
    assert all(v['python_exception']==expected() for v in diagnostics.values())
    assert safe['execution']['status']=='failed'
    # Same bounded safe packet reaches the model; no host logs or source text.
    encoded=encode_feedback({'input_semantics':safe},100000)
    recovered=json.loads(encoded)['input_semantics']['execution']['case_diagnostics']
    assert all(v['python_exception']==expected() for v in recovered.values())
    for secret in ('/storage/','np.min','<U17','numpy._core','Traceback (','spotids'):
        assert secret not in encoded
