"""Validate existing full Virchow2 bags; never re-extract or copy embeddings."""
import argparse
import json
from pathlib import Path
import h5py
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=Path('/home/gly001/cqj/data/lung_cancer/pathology/virchow/virchow2')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    args=ap.parse_args()
    verified=json.loads((HERE/'existing_features_verification.json').read_text())
    assert verified['complete'] and verified['patients']==721
    assert verified['all_existing_feature_hashes_verified'] and verified['all_top25_features_exact']
    cohort=pd.read_csv(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv',dtype={'pa_id':str})
    counts=[]
    for pid in cohort.pa_id:
        with h5py.File(SOURCE/f'{pid}.h5') as h:
            assert h['features'].shape[1]==1280
            counts.append(len(h['features']))
    report=dict(complete=True,patients=len(counts),source=str(SOURCE),feature_extraction=False,
        patch_counts=[10,50,100,200,500],
        insufficient={str(k):sum(n<k for n in counts) for k in [10,50,100,200,500]},
        verification='existing_features_verification.json')
    (HERE/'preflight.json').write_text(json.dumps(report,indent=2))
    if not args.preflight:
        (HERE/'private').mkdir(exist_ok=True)
        (HERE/'private/features_complete.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
