"""LGBM branches (base 17-feat + compression 6-feat) -- zero-shot fit and,
for the lodo_adapt protocol's activity_ext config, warm-start continued
boosting on a small labeled adapt-set (lgb.LGBMRanker(init_model=...): the
source-trained trees are kept, new trees correct what they get wrong in the
target domain -- see the DA package's src/baseline.py, same mechanism,
ported here so it shares this release's fusion/splits/metrics instead of a
second copy of them)."""
import sys

sys.path.insert(0, "src")
import paths  # noqa: F401,E402

import lightgbm as lgb  # noqa: E402
import train_eval_bisfd_pooled_split as bisfd  # noqa: E402


def _sorted_by_group(rows):
    return sorted(rows, key=lambda r: r["_group"])


def fit_zero_shot(train_rows, feats, seed):
    train_sorted = _sorted_by_group(train_rows)
    y_train = bisfd.cw.labels(train_sorted).astype(int)
    X_train, ctx_keys = bisfd.build_design(train_sorted, feats)
    sizes = bisfd.group_sizes(train_sorted)
    ranker = lgb.LGBMRanker(objective="lambdarank", verbose=-1, random_state=seed, **bisfd.PARAMS)
    ranker.fit(X_train, y_train, group=sizes)
    return ranker, ctx_keys


def predict(ranker, rows, feats, ctx_keys):
    X, _ = bisfd.build_design(rows, feats, ctx_keys)
    return ranker.predict(X)


def fit_finetuned(base_ranker, ctx_keys, adapt_rows, feats, seed, n_estimators=800, lr=0.05):
    adapt_sorted = _sorted_by_group(adapt_rows)
    y_adapt = bisfd.cw.labels(adapt_sorted).astype(int)
    X_adapt, _ = bisfd.build_design(adapt_sorted, feats, ctx_keys)
    adapt_sizes = bisfd.group_sizes(adapt_sorted)

    params = dict(bisfd.PARAMS)
    params["n_estimators"] = n_estimators
    params["learning_rate"] = lr
    finetuned = lgb.LGBMRanker(objective="lambdarank", verbose=-1, random_state=seed, **params)
    finetuned.fit(X_adapt, y_adapt, group=adapt_sizes, init_model=base_ranker.booster_)
    return finetuned
