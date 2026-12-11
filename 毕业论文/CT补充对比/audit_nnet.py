"""Audit existing Nnet-survival losses, risk orientation and checkpoint scoring."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored
import torch

HERE = Path(__file__).resolve().parent
OLD = (HERE.parent / '第三章对比实验/Comparison_V2/03_CT生存模型对比/扩展对比')
spec = importlib.util.spec_from_file_location('survival_baselines', OLD / 'models.py')
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def main():
    t = torch.tensor([0., 3., 7., 17., 36., 60., 72., 75., 122.], dtype=torch.float64)
    event = torch.tensor([1, 0, 1, 1, 0, 1, 0, 0, 1], dtype=torch.bool)
    grid = model.duration_grid('Nnet-survival', t).double()
    logits = torch.linspace(-2., 2., len(t) * 19, dtype=torch.float64).reshape(-1, 19)
    survival = torch.sigmoid(-logits).numpy()
    lower, upper = grid.numpy()[:-1], grid.numpy()[1:]
    alive = np.where(event.numpy()[:, None], t.numpy()[:, None] >= upper,
                     t.numpy()[:, None] >= (upper + lower) / 2)
    failed = event.numpy()[:, None] & (t.numpy()[:, None] >= lower) & (t.numpy()[:, None] < upper)
    expected = -np.log(np.where(alive, survival, 1.) * np.where(failed, 1. - survival, 1.)).sum(1).mean()
    np.testing.assert_allclose(model.nnet_loss(logits, t, event, grid).item(), expected, atol=1e-12)
    if not torch.all(model.risk_scores('Nnet-survival', logits + 1, grid) >
                     model.risk_scores('Nnet-survival', logits, grid)):
        raise ValueError('Cumulative event risk must increase with the hazard')
    rows = []
    for fold in range(5):
        folder = OLD / f'runs/Nnet-survival/fold_{fold}'
        frame = pd.read_csv(folder / 'val_predictions.csv')
        curve = pd.read_csv(folder / 'training_curves.csv')
        selected = int(curve.loc[curve.val_cindex.idxmax(), 'epoch'])
        row = dict(fold=fold, selected_epoch=selected, epochs_run=len(curve), initial_loss=curve.loss.iloc[0],
                   final_loss=curve.loss.iloc[-1])
        for col in ('risk_score', 'risk_36m', 'risk_60m'):
            risk = frame[col].to_numpy()
            row[f'{col}_cindex'] = concordance_index_censored(frame.event.to_numpy(bool), frame.time, risk)[0]
            row[f'{col}_std'] = risk.std()
            row[f'{col}_fraction_above_0_999'] = (risk > .999).mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(HERE / 'nnet_audit.csv', index=False)
    print('Compared interval likelihood to Gensheimer formula, checked monotonic risk, audited five validation folds.')


if __name__ == '__main__':
    main()
