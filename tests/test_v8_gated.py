"""Gated routing, trainable gate and normalized MIL pooling."""
import torch
from model.build import Pa_Model
from train_v8 import arguments


def test_gated_arguments_preserve_training_settings():
    for feature in ('eagle_top25', 'trident_uni'):
        _, _, plain = arguments('pathology', 'example', feature)
        _, _, gated = arguments('pathology', 'example', feature, pa_model='gabmil')
        expected = plain.copy()
        expected[expected.index('--pa_model')+1] = 'gabmil'
        assert gated == expected


def test_gate_and_cox_gradients():
    from loss import survival_loss
    torch.manual_seed(123)
    for dimension, normalize in ((1280, False), (1024, False), (1024, True)):
        model = Pa_Model(model_name='gabmil', feature_dim=dimension, abmil_dropout=.25,
                         l2_normalize=normalize)
        bags = torch.randn(4, 25, dimension)
        risk, pooled, attention = model(bags)
        assert risk.shape == (4,) and pooled.shape == (4, 256)
        assert attention.shape == (4, 25, 1)
        torch.testing.assert_close(attention.sum(dim=1), torch.ones(4, 1))
        loss = survival_loss(risk, torch.tensor([1., 2., 3., 4.]), torch.tensor([1, 1, 0, 1]))
        loss.backward()
        for module in (model.mil.attention_U[0], model.mil.attention_V[0],
                       model.mil.compression[0], model.mil.risk_head):
            assert module.weight.grad is not None
            assert torch.isfinite(module.weight.grad).all()
            assert module.weight.grad.abs().sum() > 0
