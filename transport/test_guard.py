from pathlib import Path
import importlib.util,os,signal,unittest
spec=importlib.util.spec_from_file_location('guard',Path(__file__).with_name('relay_session_guard.py'));g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
class GuardTests(unittest.TestCase):
 def setUp(self):
  self.uid=os.getuid();self.rows={30:{'pid':30,'uid':self.uid,'ppid':20,'start':'100','command':'python guard'},20:{'pid':20,'uid':self.uid,'ppid':10,'start':'90','command':'bash -c guard'},10:{'pid':10,'uid':self.uid,'ppid':1,'start':'80','command':'sshd: researcher@notty'}}
 def test_binds_only_ancestor(self):self.assertEqual(g.bind_session(self.rows.__getitem__,30,self.uid,'researcher')['pid'],10)
 def test_rejects_other_owner(self):
  self.rows[20]['uid']=self.uid+1
  with self.assertRaises(RuntimeError):g.bind_session(self.rows.__getitem__,30,self.uid,'researcher')
 def test_rejects_interactive(self):
  self.rows[10]['command']='sshd: researcher@pts/1'
  with self.assertRaises(RuntimeError):g.bind_session(self.rows.__getitem__,30,self.uid,'researcher')
 def test_rejects_no_ssh(self):
  self.rows[10]['command']='bash'
  with self.assertRaises(RuntimeError):g.bind_session(self.rows.__getitem__,30,self.uid,'researcher')
 def test_signals_bound_only(self):
  calls=[];g.terminate_own_session(dict(self.rows[10]),self.rows.__getitem__,lambda *a:calls.append(a));self.assertEqual(calls,[(10,signal.SIGTERM)])
 def test_rejects_recycled_pid(self):
  bound=dict(self.rows[10]);self.rows[10]['start']='81'
  with self.assertRaises(RuntimeError):g.terminate_own_session(bound,self.rows.__getitem__,lambda *a:self.fail('signal'))
 def test_rejects_changed_command(self):
  bound=dict(self.rows[10]);self.rows[10]['command']='another process'
  with self.assertRaises(RuntimeError):g.terminate_own_session(bound,self.rows.__getitem__,lambda *a:self.fail('signal'))
if __name__=='__main__':unittest.main()
