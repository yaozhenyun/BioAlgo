
import threading
from test_quota_pause import f,response
def test_stage_boundary_resume_refreshes_peer_key_before_next_request(f):
 p=f.provider;keys=[]
 p._transport=lambda _:(keys.append(p._key) or response())
 f.gate.refresh_credentials=lambda provider:setattr(provider,'_key','boundary-rotated-fixture')
 held=f.protocol.add_hold(f.folder,'manual',f.command('stop')['request_id'],{'source':'quota_exhausted'})
 f.worker=threading.Thread(target=lambda:f.gate.boundary('next-stage','before'))
 f.worker.start();f.sleeper.wait(1)
 assert p.request_count==0
 f.protocol.manual_resume(f.folder,dict(request_id=f.command('resume')['request_id'],
   expected_pause_episode_id=held['pause_episode_id'],expected_pause_revision=held['pause_revision'],ack_unknown_request_ids=[]),[])
 f.sleeper.tick();f.worker.join(5);assert not f.worker.is_alive()
 assert p.request('after-stage-resume').text=='ok'
 assert keys==['boundary-rotated-fixture']
