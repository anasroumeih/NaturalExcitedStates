"""Learning-rate schedules for bosonic NES; optimizers receive LR dynamically."""
from math import cos, pi


def learning_rate_at(step: int, training) -> float:
    """Return the learning rate for the absolute (checkpoint-resumable) step.

    constant:
        Always ``lr``.
    cosine:
        ``lr`` through ``lr_decay_start``; cosine anneal to ``lr_final``
        at ``lr_decay_end``; hold the floor thereafter.
    step:
        ``lr`` through ``lr_decay_start``; multiply by ``lr_gamma`` every
        ``lr_step_size`` steps *after* the start. Optionally stop decaying at
        ``lr_decay_end`` and/or clamp to ``lr_final`` (if specified).

    With lr_decay_start=5000 and lr_step_size=1000, the first drop occurs
    at step 6000. All scheduling is based on the absolute step, including
    after a checkpoint resume.
    """
    step = int(step)
    if training.lr_schedule == "constant":
        return float(training.lr)

    start = int(training.lr_decay_start)
    if training.lr_schedule == "cosine":
        end = int(training.lr_decay_end)
        fraction = max(0.0, min(1.0, (step - start) / (end - start)))
        return float(training.lr_final + 0.5 * (training.lr - training.lr_final) *
                     (1.0 + cos(pi * fraction)))

    if training.lr_schedule == "step":
        # An optional end freezes the step count rather than forcing lr_final.
        effective_step = (min(step, int(training.lr_decay_end))
                          if training.lr_decay_end is not None else step)
        drops = max(0, (effective_step - start) // int(training.lr_step_size))
        lr = float(training.lr) * float(training.lr_gamma) ** drops
        if training.lr_final is not None:
            lr = max(float(training.lr_final), lr)
        return float(lr)

    raise ValueError(f"Unknown learning rate schedule: {training.lr_schedule}")
