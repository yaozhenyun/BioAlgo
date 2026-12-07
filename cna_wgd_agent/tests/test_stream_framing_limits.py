import io
import json
import pytest
from bioalgo.response_stream import read_response_stream, StreamProtocolError
from bioalgo.provider import Provider


def event(data):
    return b'data: '+json.dumps(data).encode()+b'\n\n'


def test_many_small_deltas_have_separate_wire_and_event_limits():
    delta={'type':'response.reasoning_summary_text.delta','delta':'secret text'}
    end={'type':'response.completed','response':{'status':'completed','output':[]}}
    wire=event(delta)*50+event(end)
    stats={}
    assert read_response_stream(io.BytesIO(wire),stats,limit=len(wire),event_limit=256)['status']=='completed'
    assert stats['delta_characters']=={'response.reasoning_summary_text.delta':50*len('secret text')}
    assert 'secret' not in json.dumps(stats)
    with pytest.raises(StreamProtocolError):
        read_response_stream(io.BytesIO(wire),{},limit=300,event_limit=256)


@pytest.mark.parametrize('wire',[b'data: '+b'x'*600,
    b'data: '+b'x'*200+b'\ndata: '+b'y'*200+b'\n\n',
    event({'type':'response.completed','response':{'status':'completed','text':'x'*600}})])
def test_large_event_is_rejected_even_with_larger_wire_budget(wire):
    stats={}
    with pytest.raises(StreamProtocolError,match='event'):
        read_response_stream(io.BytesIO(wire),stats,limit=4096,event_limit=256)
    assert stats['stream_failure_kind']=='event_byte_limit'


def test_provider_wire_limit_is_explicit_and_bounded():
    provider=Provider(streaming=True,stream_wire_limit_bytes=16*1024*1024)
    metadata=provider.request_metadata({'input':[]})
    assert metadata['stream_wire_limit_bytes']==16*1024*1024
    assert metadata['stream_event_limit_bytes']==8*1024*1024
    for invalid in [True,0,64*1024*1024]:
        with pytest.raises(ValueError):
            Provider(stream_wire_limit_bytes=invalid)
