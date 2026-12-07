"""Publish only verified, small top-level artifacts; preserve unrelated changes."""
import csv,os,subprocess
from protocol import *


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    status=HERE/'logs/publish_status.json'
    try:
        assert json.loads((HERE/'verification.json').read_text())['complete']
        assert json.loads((HERE/'status.json').read_text())['state']=='completed'
        assert not git('diff','--cached','--name-only'),'User staged changes present; publishing stopped'
        assert git('branch','--show-current')=='main','Unexpected branch'
        git('fetch','origin','main');assert git('rev-parse','HEAD')==git('rev-parse','origin/main'),'Remote divergence; no rebase/reset'
        allowed=['README.md','protocol.py','readout.py','encoder.py','metrics.py','run.py','finish.py','publish.py','launch.py','test_probe.py',
                 'experiment_config.json','status.json','verification.json','findings.md','report.md','model_by_fold.csv',
                 'inner_cv_summary.csv','selected_parameters.csv','summary.csv','paired_differences.csv']
        allowed += [f'fold_{fold}_metrics.csv' for fold in range(5)]
        paths=sorted(HERE/name for name in allowed)
        assert all(p.is_file() for p in paths),'Missing publication artifact'
        subprocess.run([sys.executable,str(HERE/'test_probe.py')],cwd=ROOT,check=True)
        for p in paths:
            assert p.stat().st_size<1_000_000,('Oversize artifact',p.name)
            if p.suffix=='.csv':
                header=next(csv.reader(p.open()));assert not set(header)&{'case_id','pa_id','ct_id','patient_id','risk','risk_score'},p.name
        names=[str(p.relative_to(ROOT)) for p in paths]
        subprocess.run(['git','add','-f','--',*names],cwd=ROOT,check=True)
        assert set(git('diff','--cached','--name-only').splitlines())==set(names),'Unexpected staged scope'
        git('diff','--cached','--check')
        subprocess.run(['git','commit','-m','Compare raw and learned representations with nested block-regularized joint Cox'],cwd=ROOT,check=True)
        commit=git('rev-parse','HEAD');subprocess.run(['git','push','origin','main'],cwd=ROOT,check=True)
        dump(status,dict(state='pushed',commit=commit,files=len(paths),bytes=sum(p.stat().st_size for p in paths)))
    except Exception as exc:
        dump(status,dict(state='publish_failed',reason=str(exc)));raise


if __name__=='__main__':main()
