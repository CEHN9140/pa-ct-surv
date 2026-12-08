"""User-authorized, fail-closed publishing of this experiment only."""
from protocol import *
import subprocess


def main():
    status=HERE/'publish_status.json'
    try:
        assert json.loads((HERE/'status.json').read_text())['state']=='completed'
        assert json.loads((HERE/'audit.json').read_text())['complete']
        names=['README.md','models.py','protocol.py','train.py','diagnostics.py','test_models.py',
               'launch.py','finish.py','audit.py','publish.py','experiment_config.json','fold_metrics.csv',
               'summary.csv','report.md','status.json','verification.json','audit.json',
               'feature_scales.csv','epoch_feature_scales.csv','interventions.csv','scale_summary.csv',
               'intervention_summary.csv','independent_references.csv']
        paths=[str((HERE/n).relative_to(ROOT)) for n in names]
        if subprocess.check_output(['git','diff','--cached','--name-only','-z'],cwd=ROOT).strip(b'\0'):
            raise RuntimeError('Preexisting staged changes; refusing to include them')
        for p in paths:
            f=ROOT/p
            assert f.is_file() and not f.is_symlink() and f.stat().st_size<1_000_000,p
        assert sum((ROOT/p).stat().st_size for p in paths)<3_000_000
        subprocess.run(['git','add','-f','--',*paths],cwd=ROOT,check=True)
        staged=[p.decode() for p in subprocess.check_output(['git','diff','--cached','--name-only','-z'],cwd=ROOT).split(b'\0') if p]
        assert set(staged)==set(paths)
        subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
        subprocess.run(['git','commit','-m','Add matched modality normalization and scale diagnostics for fusion teachers'],cwd=ROOT,check=True)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        dump(status,dict(state='committed',commit=commit))
        subprocess.run(['git','push','origin','HEAD:main'],cwd=ROOT,check=True,timeout=180)
        dump(status,dict(state='pushed',commit=commit,files=len(paths)))
    except Exception as exc:
        previous=json.loads(status.read_text()) if status.exists() else {}
        dump(status,dict(previous,state='failed',error=str(exc)))
        raise


if __name__=='__main__':main()
