"""Check proposed sweeps retain the thesis objective and forbid other changes."""
import sys,unittest,io,tempfile,contextlib
from pathlib import Path
from unittest.mock import patch
from run import command,WEIGHTS,TEMPERATURES,TEACHER
import ct_radiomics_train as training


class ConfigTest(unittest.TestCase):
    def parse_effective(self,kind,value):
        captured=[]
        with tempfile.TemporaryDirectory() as temp:
            argv=command(kind,value)
            for option,name in [('--results_root','results'),('--checkpoint_root','checkpoints')]:
                argv[argv.index(option)+1]=str(Path(temp)/name)
            def capture(cohort,features,result,checkpoint,args,*extra,**kw):
                Path(result).mkdir(parents=True)
                captured.append(args)
            with patch.object(sys,'argv',argv),patch.object(training,'fit_folds',capture),contextlib.redirect_stdout(io.StringIO()):
                training.main(teacher=kind=='pamt')
        self.assertEqual(len(captured),1)
        return captured[0]

    def test_teacher_axis_only(self):
        for weight in WEIGHTS:
            a=self.parse_effective('pamt',weight)
            self.assertEqual((a.device,a.seed,a.batch_size),('cuda',123,32))
            self.assertEqual((a.alignment_topk,a.alignment_weight),(2,weight))
            self.assertEqual(a.fusion_type,'crossattention')
            self.assertEqual(a.pa_l2_normalize,0)
            self.assertEqual((a.lr,a.weight_decay,a.dropout),(1e-4,5e-4,.25))

    def test_student_target_fixed(self):
        for temp in TEMPERATURES:
            a=self.parse_effective('temperature',temp)
            self.assertEqual(a.device,'cuda')
            self.assertEqual(a.teacher_results,str(TEACHER))
            self.assertEqual((a.alpha_kd,a.distill_mode,a.kd_temperature),(10.,'listwise_kd',temp))
            self.assertFalse(a.kd_only)
            self.assertEqual((a.num_epochs,a.patience,a.seed),(30,10,123))


if __name__=='__main__':unittest.main()
