import json
from pathlib import Path
import tempfile
import unittest
from putrack.ablations import presets, write_tables, select_validation, verify_comparable
from putrack.io import write_json
from putrack.factory import ROOT
import sys
sys.path.insert(0,str(ROOT))
from pano_track.benchmark import TrackingTask, FrameGroundTruth, BoxSegment
from putrack.evaluate import evaluate


class ExperimentTests(unittest.TestCase):
    def test_grid_and_independent_components(self):
        grid=presets()
        self.assertEqual(len(grid),22)
        switches=[(grid['components/'+n].laps.enabled,grid['components/'+n].sasc.enabled)
                  for n in ('baseline','laps','sasc','full_putrack')]
        self.assertEqual(switches,[(False,False),(True,False),(False,True),(True,True)])
        for key,cfg in grid.items():
            if key.startswith('seam/'):
                self.assertFalse(cfg.laps.enabled)
            if key.startswith('expansion/'):
                self.assertEqual(cfg.sasc.method,'periodic_bilinear')
                self.assertTrue(cfg.sasc.enabled)

    def test_empty_tables_have_no_invented_results_and_correct_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);write_tables(root,root/'tables')
            tex=(root/'tables/expansion.tex').read_text()
            self.assertIn(r'\begin{tabular}{ll|rrrr}',tex)
            for line in tex.splitlines():
                if line.startswith(('Fixed &','Latitude-Adaptive &')):
                    self.assertEqual(line.count('&'),5)
                    self.assertEqual(line.count('--'),4)
            with self.assertRaises(ValueError):select_validation(root,root/'selected.json')

    def test_validation_selection_rejects_partial_and_uses_val_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,cfg in presets().items():
                if not name.startswith('expansion/'):continue
                r={'partial':False,'split':'val','dataset_signature':'same',
                   'metrics':{'AUC(%)':80 if name.endswith('1.25') else 70},
                   'inference_config':{'putrack':cfg.to_dict(),'fps_debug_capture':False,
                    'protocol':'p','checkpoint_sha256':'c','variant':'v','source_sha256':{}}}
                write_json(root/'val'/name/'metrics/summary.json',r)
                write_json(root/'val'/name/'config.json',{'status':'completed'})
            result=select_validation(root,root/'selection.json')
            self.assertEqual(result['selected']['fixed']['preset'],'expansion/fixed_1.25')
            self.assertEqual(result['selected']['adaptive']['preset'],'expansion/adaptive_1.25')
            path=root/'val/expansion/fixed_1.00/metrics/summary.json'
            value=json.loads(path.read_text());value['partial']=True;write_json(path,value)
            with self.assertRaises(ValueError):select_validation(root,root/'invalid.json')

    def test_five_metrics_seam_and_regional_pooling(self):
        def frame(index,seam=False):
            segments=[(90,40,10,10),(0,40,10,10)] if seam else [(30,40,20,10)]
            return FrameGroundTruth(index,tuple(BoxSegment(s,True,False,seam,i) for i,s in enumerate(segments)))
        def task(name,count,seam):
            gt=tuple(frame(i+1,seam) for i in range(count))
            return TrackingTask('val','light',name,0,'x','',1,(30,40,20,10),
                tuple(Path(f'{i}.jpg') for i in range(count)),gt,100,100,'erp',Path('.'))
        tasks=[task('seam',3,True),task('normal',2,False)]
        pred={tasks[0].task_id:[{'bbox':[90,40,20,10]}]*3,
              tasks[1].task_id:[{'bbox':[30,40,20,10]},{'bbox':[0,0,10,10]}]}
        doc={'split':'val','partial':True,'dataset_signature':'x','inference_config':{},'predictions':pred}
        stats={t.task_id:{'tracking_frames':len(t.frames)-1,'model_forwards':len(t.frames)-1,
               'tracking_seconds':1.,'initialization_seconds':.1,'seam_risk_frames':0,
               'second_forward_frames':0,'second_view_selected':0,'extra_view_seconds':0.,'forward_seconds':.5} for t in tasks}
        with tempfile.TemporaryDirectory() as directory:
            report=evaluate(doc,tasks,stats,directory)
        self.assertEqual(report['metrics']['AUC(%)'],50.)
        self.assertEqual(report['metrics']['AUCC(%)'],100.)
        self.assertEqual(report['metrics']['AUCS(%)'],100.)
        self.assertAlmostEqual(report['metrics']['Equator'],100*2/3)
        self.assertIsNone(report['metrics']['Polar'])
        self.assertEqual(report['metrics']['FPS'],1.5)
        self.assertEqual(report['cost']['forwards_per_frame'],1.)


if __name__=='__main__':unittest.main()
