import importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prepare_media',ROOT/'scripts/prepare_media.py');media=importlib.util.module_from_spec(spec);spec.loader.exec_module(media)
class FreshMediaTests(unittest.TestCase):
 def test_outcomes_use_current_trace_and_refuse_failed_success(self):
  with tempfile.TemporaryDirectory() as d:
   video=Path(d)/'video';trace=Path(d)/'trace';video.write_bytes(b'new video');trace.write_text('new trace')
   row=dict(person_contact_N=0,bottle_person_contact_N=2.5,table_support_N=[0,57],hand_support_N=[0,0],bottle_right13=[0]*7+[3,4,0,0,0,0],standing_s=2,success=True,failure=False,fall_seen=False)
   result=media.outcome(video,trace,[row]);self.assertEqual(result['three_primary_outcomes']['person_contact_sampled_channel_peak_N'],2.5);self.assertEqual(result['surrounding_tradeoff']['right_bottle_speed_peak_m_s'],5);self.assertFalse(result['success_verified'])
   row['table_support_N']=[0,0];row['bottle_person_contact_N']=0
   self.assertTrue(media.outcome(video,trace,[row])['success_verified'])
   row['failure']=True;self.assertFalse(media.outcome(video,trace,[row])['success_verified'])
 def test_dry_run_never_invokes_native(self):
  with tempfile.TemporaryDirectory() as d:
   out=Path(d)/'never-created';r=subprocess.run([sys.executable,str(ROOT/'scripts/reproduce.py'),'--dry-run','--output',str(out)],text=True,capture_output=True,check=True)
   self.assertEqual(r.stdout.count('RUN '),4);self.assertIn('--assets-dir',r.stdout);self.assertFalse(out.exists())
 def test_no_bundled_movies(self):self.assertEqual(list((ROOT/'presentation/assets').rglob('*.mp4')),[])
if __name__=='__main__':unittest.main()
