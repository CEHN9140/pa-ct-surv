"""Candidate budget, scoring behavior and teacher-target isolation checks."""
import tempfile,unittest,sys,contextlib,io
from unittest.mock import patch
from common import *
import stages
from worker import student_command,fit_teacher


class SearchTest(unittest.TestCase):
    def test_budget_and_reuse(self):
        jobs=registry()
        self.assertEqual(len({j['name'] for j in jobs}),24)
        self.assertEqual(sum(not j['reused'] for j in jobs),17)
        self.assertEqual(sum(j['reused'] for j in jobs),7)

    def test_score_does_not_reward_overfit(self):
        frame=pd.DataFrame([dict(name='overfit',train_cindex=.99,val_cindex=.75,auc_36m=.8,auc_60m=.78),
                            dict(name='stable',train_cindex=.80,val_cindex=.75,auc_36m=.8,auc_60m=.78)])
        result=score(frame)
        self.assertEqual(result.iloc[0]['name'],'stable')
        for field in ['val_cindex','auc_36m','auc_60m']:
            changed=frame.copy();changed.loc[0,field]=.1
            self.assertGreater(score(changed).set_index('name').loc['overfit','score'],
                               result.set_index('name').loc['overfit','score'])

    def test_two_teachers_have_separate_targets(self):
        jobs=registry();selected=[j for j in jobs if j['patches']==25 and j['pamt']==10 and j['topk'] in [2,6]]
        with tempfile.TemporaryDirectory() as temp,patch.object(stages,'HERE',Path(temp)):
            students=stages.student_registry(selected)
            self.assertEqual(len(students),30)
            self.assertEqual(len({j['teacher_targets'] for j in students}),2)
            self.assertEqual(sum(j['reused'] for j in students),3)
            for job in students:
                targets=Path(job['teacher_targets'])
                provenance=json.loads((targets/'provenance.json').read_text())
                self.assertEqual(provenance['teacher_configuration']['name'],job['teacher'])
                self.assertFalse(list(targets.rglob('*.pth')))
                argv=student_command(job)
                self.assertEqual(argv[argv.index('--device')+1],'cuda')
                self.assertEqual(argv[argv.index('--alpha_kd')+1],str(job['kd']))
                self.assertEqual(argv[argv.index('--kd_temperature')+1],str(job['temperature']))

    def test_teacher_variables_reach_original_trainer(self):
        import ct_radiomics_train as training
        job=next(j for j in registry() if j['patches']==50 and j['topk']==6 and j['pamt']==5)
        captured={}
        def fake(c,x,r,k,args,device,run_config):
            captured.update(args=vars(args),device=device.type,config=run_config,cohort=c)
        with patch.object(training,'fit_folds',fake):fit_teacher(job)
        self.assertEqual(captured['device'],'cuda')
        self.assertEqual(captured['args']['alignment_topk'],6)
        self.assertEqual(captured['args']['alignment_weight'],5.)
        self.assertEqual(captured['args']['cox_batch_size'],32)
        self.assertEqual(captured['config']['patch_count'],50)
        self.assertEqual(captured['config']['model'],'radiomics_teacher')
        self.assertTrue('selection_path' in captured['cohort'])

    def test_export_passes_real_student_startup(self):
        import ct_radiomics_train as training
        teacher=next(j for j in registry() if j['patches']==25 and j['topk']==6 and j['pamt']==10)
        seen=[]
        with tempfile.TemporaryDirectory() as temp,patch.object(stages,'HERE',Path(temp)):
            target=stages.export_targets(teacher)
            job=dict(teacher_targets=str(target),kd=1.,temperature=2.,
                results=str(Path(temp)/'results'),checkpoints=str(Path(temp)/'checkpoints'))
            def capture(c,x,r,k,args,device,run_config):
                Path(r).mkdir();seen.append(run_config)
            with patch.object(sys,'argv',student_command(job)),patch.object(training,'fit_folds',capture),contextlib.redirect_stdout(io.StringIO()):
                training.main(teacher=False)
            self.assertEqual(len(seen),1)
            self.assertEqual(seen[0]['model'],'radiomics_student')
            self.assertEqual(seen[0]['teacher_results'],str(target))

    def test_pathology_baseline_identifier_mapping(self):
        d=metrics(CORE/'01_单模态病理/结果',verify=True,pa_ids=True)
        self.assertEqual(len(d),5)


if __name__=='__main__':unittest.main()
