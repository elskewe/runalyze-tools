"""Compare fixed and centered stops in memory with python -B -m tests.experiments.centered_stops."""

from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from perfect_clothing import assumptions as a, prepare_data, train
from tests.experiments.clothing_benchmark import cached_radiation, recordings


def compare(past, later, columns):
    features = [*a.INPUT_COLUMNS, *columns]
    catalog = prepare_data.candidate_outfits(past, columns)
    candidates = catalog.to_dict("records")
    worn = catalog.set_index(columns)["n_worn"].reindex(pd.MultiIndex.from_frame(later[columns]), fill_value=0)
    rare = worn.to_numpy() < a.OUTFIT_FREQUENCY_THRESHOLD
    print(f"Later runs {len(later)}, rare {rare.sum()}", flush=True)

    def augmented(stop_rng):
        rows = train.augment_data(past, columns, candidates, stop_rng=stop_rng)
        rows = prepare_data.filter_close_activities(rows)
        keep = ~rows[features].duplicated()
        return rows[keep], train.activity_groups(rows)[keep]

    baseline, groups = augmented(None)
    results = []
    for seed in (42, 21, 17):
        # Sampled reductions can change row counts. Keep each activity group in the same fold.
        splits = StratifiedGroupKFold(shuffle=True, random_state=seed).split(baseline, baseline.comfort_int, groups)
        folds = [groups[test].unique() for _, test in splits]
        centered, centered_groups = augmented(np.random.default_rng(seed))
        if not centered_groups.isin(groups).all():
            raise ValueError("Centered sampling introduced activity groups without a baseline fold")
        for name, rows, row_groups in (("fixed", baseline, groups), ("centered", centered, centered_groups)):
            cv = []
            for fold in folds:
                test = row_groups.isin(fold)
                cv.append((np.flatnonzero(~test), np.flatnonzero(test)))
            weights = train.weight_dates(rows.date_time).to_numpy() * np.where(rows.is_augmented, .5, 1)
            base = lgb.LGBMClassifier(n_estimators=100, num_leaves=17, reg_alpha=.01, reg_lambda=.01,
                                      verbose=-1, class_weight="balanced", importance_type="gain", n_jobs=4)
            model = CalibratedClassifierCV(base, cv=cv, method="sigmoid")
            model.fit(rows[features], rows.comfort_int, sample_weight=weights)
            probs = model.predict_proba(later[features])
            loss = -np.log(np.clip(probs[np.arange(len(later)), later.comfort_int.to_numpy() + 1], 1e-15, 1))
            results.append(dict(seed=seed, variant=name, loss=loss.mean(), rare_loss=loss[rare].mean()))
            print(results[-1], flush=True)
    print(pd.DataFrame(results).groupby("variant").mean().drop(columns="seed"))


def main():
    cutoff = "2025-01-01"
    with cached_radiation(), patch.object(pd.Timestamp, "now", lambda tz: pd.Timestamp(cutoff, tz=tz)):
        compare(*recordings(cutoff))


if __name__ == "__main__":
    main()
