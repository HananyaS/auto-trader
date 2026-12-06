

def test_precost_placebos_not_fooled_by_cost_sorting():
    """R2-14: a score that only ranks by cost beats net-R placebos but not pre-cost ones."""
    import numpy as np
    import pandas as pd

    from intraday.placebos import placebo_ps

    rng = np.random.default_rng(5)
    n_days, per_day = 120, 40
    n = n_days * per_day
    cost = rng.uniform(0.05, 0.6, n)
    r_pre = rng.normal(0, 1.2, n)  # null: no pre-cost signal at all
    df = pd.DataFrame({
        "day": np.repeat(np.arange(n_days), per_day),
        "tod_bucket": np.tile(np.arange(per_day) % 12, n_days),
        "pred_edge_r": -cost,  # the model learned only to avoid cost
        "r_precost": r_pre,
        "r": r_pre - cost,
    })
    net_shuffle, net_random = placebo_ps(df, "r", n=200, seed=0)
    pre_shuffle, pre_random = placebo_ps(df, "r_precost", n=200, seed=0)
    assert net_shuffle < 0.05 and net_random < 0.05
    assert pre_shuffle > 0.05 and pre_random > 0.05
