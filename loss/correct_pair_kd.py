"""Teacher-correct relation distillation on observed training event order."""
import math

import torch
import torch.nn.functional as F


def correct_pair_kd(student_risk, teacher_risk, time, event, temperature=1.0):
    """Mean binary KL(T||S), times T², only where t_i<t_j, event_i=1, T_i>T_j.

    Equal times and teacher risk ties are excluded. Teacher targets and the
    selection are detached. Returns differentiable zero for no eligible pair.
    """
    return pair_kd(student_risk, teacher_risk, time, event, temperature, correct_only=True)


def pair_kd(student_risk, teacher_risk, time, event, temperature=1.0, correct_only=False):
    """Mean binary KL on event_i=1, time_i<time_j; optionally filter teacher errors.

    Unfiltered mode includes wrong and tied teacher predictions. Observed time
    ties remain excluded, exactly as in the teacher-correct control.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    s, t = student_risk.reshape(-1), teacher_risk.detach().reshape(-1)
    time, event = time.reshape(-1), event.reshape(-1).bool()
    if not (s.numel() == t.numel() == time.numel() == event.numel()):
        raise ValueError('risk, time and event must have the same length')
    teacher_difference = t[:, None] - t[None, :]
    selected = event[:, None] & (time[:, None] < time[None, :])
    if correct_only:
        selected = selected & (teacher_difference > 0)
    if not selected.any():
        return s.sum() * 0.0
    ds = (s[:, None] - s[None, :])[selected] / temperature
    dt = teacher_difference[selected] / temperature
    teacher_prob = torch.stack((dt, torch.zeros_like(dt)), dim=-1).softmax(-1)
    student_log_prob = torch.stack((ds, torch.zeros_like(ds)), dim=-1).log_softmax(-1)
    return F.kl_div(student_log_prob, teacher_prob, reduction='none').sum(-1).mean() * temperature**2
