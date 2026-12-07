import sys
from pathlib import Path
P=Path(__file__).parent;sys.path.insert(0,str(P))
import unittest,json,base64,concurrent.futures,threading,http.client,time
import media_transport as m
import relay_media as relay
import media_bridge as bridge
AUTH='Bearer test-only-not-a-real-key'
class Tests(unittest.TestCase):
 def body(self):
  img='data:image/png;base64,'+base64.b64encode(bytes(range(256))*2200).decode()
  return json.dumps({'input':[{'image_url':img}]*6,'text':'Exact Unicode 空间 and escaped " slash / \\','stream':True},ensure_ascii=False,indent=2).encode()
 def fill(self,c,assets,auth=AUTH):
  for sha,value in assets.items():
   for offset in range(0,len(value),m.CHUNK):c.put(auth,sha,offset,len(value),value[offset:offset+m.CHUNK])
 def test_exact_large_duplicate_images(self):
  b=self.body();env,assets=m.pack(b);c=m.AssetCache();self.fill(c,assets)
  self.assertEqual(len(assets),1);self.assertEqual(m.unpack(env,lambda s:c.get(AUTH,s)),b)
  self.assertLess(len(env),len(b)//100)
 def test_no_image_exact(self):
  b=b' { "a": [1, true, null], "x": "literal\\n" } '
  env,a=m.pack(b);self.assertEqual(a,{})
  self.assertEqual(m.unpack(env,lambda s:None),b)
 def test_missing_incomplete_and_namespace(self):
  env,a=m.pack(self.body());c=m.AssetCache()
  with self.assertRaises(KeyError):m.unpack(env,lambda s:c.get(AUTH,s))
  sha,v=next(iter(a.items()));c.put(AUTH,sha,0,len(v),v[:m.CHUNK])
  with self.assertRaises(KeyError):c.get(AUTH,sha)
  self.fill(c,a)
  with self.assertRaises(KeyError):c.get('Bearer different-test-key',sha)
 def test_corrupt_hash_and_envelope(self):
  c=m.AssetCache();v=b'abc';sha=m.digest(v)
  with self.assertRaises(ValueError):c.put(AUTH,sha,0,3,b'abd')
  env,a=m.pack(self.body());self.fill(c,a);obj=json.loads(env);obj['sha256']='0'*64
  with self.assertRaises(ValueError):m.unpack(json.dumps(obj),lambda s:c.get(AUTH,s))
  with self.assertRaises(ValueError):m.unpack(env,lambda s:b'corrupt')
 def test_gap_conflict_bounds(self):
  c=m.AssetCache();sha=m.digest(b'abcdef')
  with self.assertRaises(KeyError):c.put(AUTH,sha,2,6,b'cd')
  c.put(AUTH,sha,0,6,b'ab')
  with self.assertRaises(ValueError):c.put(AUTH,sha,4,6,b'ef')
  with self.assertRaises(ValueError):c.put(AUTH,sha,0,6,b'zz')
  with self.assertRaises(ValueError):c.put(AUTH,sha,0,2,b'x'*(m.CHUNK+1))
 def test_concurrent_idempotent_upload(self):
  env,a=m.pack(self.body());c=m.AssetCache()
  def work(_):self.fill(c,a);return m.unpack(env,lambda s:c.get(AUTH,s))
  with concurrent.futures.ThreadPoolExecutor(4) as pool:
   for result in pool.map(work,range(8)):self.assertEqual(result,self.body())
 def test_cache_eviction_expiry(self):
  c=m.AssetCache(limit=6,ttl=.01)
  for v in (b'aaa',b'bbb',b'ccc'):c.put(AUTH,m.digest(v),0,3,v)
  self.assertFalse(c.status(AUTH,m.digest(b'aaa')))
  time.sleep(.02);self.assertFalse(c.status(AUTH,m.digest(b'ccc')))
 def test_duplicate_token_rejected(self):
  env,a=m.pack(self.body());o=json.loads(env);o['assets'].append(o['assets'][0])
  c=m.AssetCache();self.fill(c,a)
  with self.assertRaises(ValueError):m.unpack(json.dumps(o),lambda s:c.get(AUTH,s))
 def test_two_hop_stream_and_reuse(self):
  expected=self.body();seen=[];gate=threading.Event()
  class Upstream:
   status=200;headers={'Content-Type':'text/event-stream','x-request-id':'test-id'}
   def __enter__(self):self.n=0;return self
   def __exit__(self,*a):pass
   def read1(self,n):
    self.n+=1
    if self.n==1:return b'data: {"type":"response.created"}\n\n'
    if self.n==2:
     if not gate.wait(5):raise TimeoutError()
     return b'data: {"type":"response.completed"}\n\n'
    return b''
  original=relay.urllib.request.urlopen;oldport=bridge.UPSTREAM_PORT
  def mock(req,timeout):seen.append(req.data);return Upstream()
  relay.urllib.request.urlopen=mock
  local=relay.http.server.ThreadingHTTPServer(('127.0.0.1',0),relay.Relay)
  bridge.UPSTREAM_PORT=local.server_port
  server=bridge.http.server.ThreadingHTTPServer(('127.0.0.1',0),bridge.Bridge)
  for s in (local,server):threading.Thread(target=s.serve_forever,daemon=True).start()
  try:
   for i in range(2):
    gate.clear();client=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=10)
    client.request('POST','/v1/responses',expected,{'Authorization':AUTH,'Content-Type':'application/json'})
    r=client.getresponse();self.assertEqual(r.status,200)
    first=r.read1(1024);self.assertIn(b'response.created',first)
    gate.set();self.assertIn(b'response.completed',r.read());client.close()
   self.assertEqual(seen,[expected,expected])
  finally:
   gate.set()
   for s in (server,local):s.shutdown();s.server_close()
   relay.urllib.request.urlopen=original;bridge.UPSTREAM_PORT=oldport
if __name__=='__main__':unittest.main(verbosity=2)
