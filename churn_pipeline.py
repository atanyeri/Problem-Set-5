"""Churn model pipeline (ECON 5200 PS5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NUM = ['tenure_months', 'monthly_fee', 'logins_30d', 'support_tickets', 'days_since_login']
CAT = ['segment', 'plan'] # the discount column and every truth column stay out
SAVED_VALUE = 300.0 # $ a retained customer is worth: 12 months x $25 average fee


def build_pipeline(model=None, num: list[str] = NUM, cat: list[str] = CAT) -> Pipeline:
    """Return the pipeline, with every preprocessing step fitted inside the CV folds."""
    assert set(num).isdisjoint(cat), 'a column cannot be both numeric and categorical'
    assert 'discount' not in num + cat and 'effect' not in num + cat, 'keep the discount and truth columns out'
    if model is None:
        model = LogisticRegression(C=10, max_iter=5000)
    prep = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), list(num)),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), list(cat))])
    return Pipeline([('prep', prep), ('model', model)])


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray) -> dict[str, float]:
    """Return the metric set, calibration included."""
    check_is_fitted(model)
    y = np.asarray(y)
    assert len(X) == len(y), 'X and y must have the same number of rows'
    assert set(np.unique(y)) <= {0, 1} and 0 < y.mean() < 1, 'y must be 0/1 with both classes present'
    p = model.predict_proba(X)[:, 1]
    assert np.all((p > 0) & (p < 1)), 'predicted probabilities must lie strictly between 0 and 1'
    top = np.argsort(-p, kind='stable')[:round(0.1 * len(p))]
    bins = pd.qcut(p, 10, labels=False, duplicates='drop')
    cal = pd.DataFrame({'p': p, 'y': y, 'bin': bins}).groupby('bin').agg(
        pred=('p', 'mean'), obs=('y', 'mean'), n=('y', 'size'))
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    recal = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    return {'average_precision': average_precision_score(y, p),
            'roc_auc': roc_auc_score(y, p),
            'precision_top10': y[top].mean(),
            'recall_top10': y[top].sum() / y.sum(),
            'lift_top10': y[top].mean() / y.mean(),
            'brier': brier_score_loss(y, p),
            'log_loss': log_loss(y, p),
            'calibration_error': float(np.average(np.abs(cal['obs'] - cal['pred']), weights=cal['n'])),
            'calibration_slope': float(recal.coef_[0, 0]),
            'calibration_intercept': float(recal.intercept_[0]),
            'mean_predicted': float(p.mean()),
            'base_rate': float(y.mean())}


def targeting_value(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray, cost: float, depth: float, save_rate: float) -> float:
    """Return the expected retained revenue from targeting the top `depth` share,
    when the discount keeps a `save_rate` share of the targeted customers who would churn."""
    check_is_fitted(model)
    y = np.asarray(y)
    assert len(X) == len(y), 'X and y must have the same number of rows'
    assert 0 < depth <= 1, 'depth is a share of customers, in (0, 1]'
    assert 0 <= save_rate <= 1, 'save_rate is a share, in [0, 1]'
    assert cost >= 0, 'cost must be non-negative'
    p = model.predict_proba(X)[:, 1]
    k = round(depth * len(p))
    targeted = np.argsort(-p, kind='stable')[:k]
    return float(SAVED_VALUE * save_rate * y[targeted].sum() - cost * k)


if __name__ == "__main__":
    # end to end, with an assertion that fails if preprocessing leaks across the split
    data = pd.read_csv('data/customers.csv')  # saved in Step 1.1
    train, test = train_test_split(data, test_size=0.3, stratify=data['churn'], random_state=0)
    X_tr, y_tr, X_te, y_te = train[NUM + CAT], train['churn'], test[NUM + CAT], test['churn']

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv = cross_val_score(build_pipeline(), X_tr, y_tr, cv=folds, scoring='average_precision')
    print(f'5-fold CV average precision {cv.mean():.4f} +/- {2 * cv.std(ddof=1) / np.sqrt(5):.4f}')

    model = build_pipeline().fit(X_tr, y_tr)  # clean: preprocessing sees training rows only
    leaky = build_pipeline()  # leaky: preprocessing fitted on train + test
    leaky.named_steps['prep'].fit(pd.concat([X_tr, X_te]))
    leaky.named_steps['model'].fit(leaky.named_steps['prep'].transform(X_tr), y_tr)

    # leak check: refit a fresh copy of the preprocessing on the training rows alone
    # If the fitted preprocessing learned any median, mean, scale or category from other rows, the outputs differ
    for name, m, should_pass in [('clean', model, True), ('leaky', leaky, False)]:
        refit = clone(m[:-1]).fit(X_tr)
        same = np.allclose(m[:-1].transform(X_tr), refit.transform(X_tr))
        assert same == should_pass, f'leak check failed to tell the {name} model apart'
        print(f'leak check on the {name} model: {'passes' if same else 'FAILS, preprocessing leaked'}')
    refit = clone(model[:-1]).fit(X_tr)
    assert np.allclose(model[:-1].transform(X_tr), refit.transform(X_tr)), 'preprocessing learned from rows outside the training split'

    metrics = evaluate(model, X_te, y_te)
    assert metrics['average_precision'] > metrics['base_rate'], 'the model should beat a model that knows nothing'
    assert metrics['calibration_error'] < 0.05, 'probabilities are not calibrated well enough to use as probabilities'
    print(pd.Series(metrics).round(4).to_string())
    for d in [0.05, 0.10, 0.20, 0.30, 0.50]:
        v = targeting_value(model, X_te, y_te, cost=20, depth=d, save_rate=0.30)
        print(f'depth {d:.0%}: expected retained revenue, net of discounts ${v:,.0f} '
              f'(assumed save rate 30%, discount $20, saved customer ${SAVED_VALUE:.0f})')
