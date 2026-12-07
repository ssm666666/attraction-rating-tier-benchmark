"""Robustness and interpretation analyses: Tables 9, 12 and 13.

Usage:  python run_robustness.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score
import common as c

SEEDS = [42, 43, 44, 45, 46]
C_GRID = [0.05, 0.1, 0.2, 0.5, 1.0]


def f1_by_fold(y, p, fold):
    return np.array([c.macro_f1(y[fold == f], p[fold == f]) for f in np.unique(fold)]) * 100


def row(name, y, p, fold, ref=None, n=None):
    f = f1_by_fold(y, p, fold)
    d = {'setting': name, 'n': n or len(y), 'macro_f1': f'{f.mean():.1f} ± {f.std(ddof=1):.1f}',
         'QWK': round(c.qwk(y, p), 2), 'spearman': round(stats.spearmanr(y, p)[0], 2)}
    if ref is not None:
        d['delta'] = round(f.mean() - ref, 1)
    return d, f.mean()


def nested(text, S, y, fold, groups, model, grid, **kw):
    """Outer folds as given; hyperparameters chosen by an inner four-fold grouped search."""
    pred = np.empty(len(y), int)
    for f in np.unique(fold):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        inner = c.folds(y[tr], groups[tr], seed=c.SEED, k=4)
        best, best_cfg = -1, None
        for cfg in grid:
            p = c.cv_predict(text[tr], S[tr], y[tr], inner, model=model, **cfg, **kw)
            s = c.macro_f1(y[tr], p)
            if s > best:
                best, best_cfg = s, cfg
        mk = {k: v for k, v in best_cfg.items() if k == 'C'}
        dk = {k: v for k, v in best_cfg.items() if k != 'C'}
        Xtr, Xte = c.design(text, S, tr, te, **dk, **kw)
        pred[te] = c.classifier(model, **mk).fit(Xtr, y[tr]).predict(Xte)
    return pred


def cumulative_ordinal(text, S, y, fold):
    """Frank and Hall (2001): binary problems y>0 and y>1 combined into tier probabilities."""
    pred = np.empty(len(y), int)
    for f in np.unique(fold):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        Xtr, Xte = c.design(text, S, tr, te)
        pk = [c.classifier('LR').fit(Xtr, (y[tr] > k).astype(int)).predict_proba(Xte)[:, 1] for k in (0, 1)]
        prob = np.column_stack([1 - pk[0], pk[0] - pk[1], pk[1]])
        pred[te] = prob.argmax(1)
    return pred


def main():
    r = c.load_records(verbose=False)
    a = r[r.analytic].reset_index(drop=True)
    text, y, rating = a['desc'].values, c.make_tiers(a['rating'].values), a['rating'].values
    S = c.structural(a)
    groups = a['desc'].map(c.norm_desc).values
    rec = a[['record_id']].copy()

    # ================= Table 9: five seeds x five folds, corrected paired t
    models = {'LR, combined (reference)': dict(model='LR'), 'NB, combined': dict(model='NB'),
              'SVM, combined': dict(model='SVM'), 'RF, combined': dict(model='RF'),
              'LR, text only (char 2-4)': dict(model='LR', use_struct=False),
              'LR, text only (char 1-3)': dict(model='LR', use_struct=False, kind='char13')}
    f1 = {k: [] for k in list(models) + ['Stratified dummy']}
    kap = {k: [] for k in f1}
    for s in SEEDS:
        fold = c.folds(y, groups, seed=s); rec[f'fold_seed{s}'] = fold
        for k, kw in models.items():
            p = c.cv_predict(text, S, y, fold, **kw)
            f1[k] += list(f1_by_fold(y, p, fold)); kap[k].append(c.qwk(y, p))
            if k.startswith('LR, combined'):
                rec[f'pred_LR_seed{s}'] = p
        p = c.dummy_predict(y, fold, 'stratified', seed=s)
        f1['Stratified dummy'] += list(f1_by_fold(y, p, fold)); kap['Stratified dummy'].append(c.qwk(y, p))
    ref = np.array(f1['LR, combined (reference)']); t9 = []
    for k in f1:
        v = np.array(f1[k]); lo, hi = np.percentile(v, [2.5, 97.5])
        d = {'model': k, 'macro_f1': f'{v.mean():.1f} ({lo:.1f}–{hi:.1f})', 'QWK': round(np.mean(kap[k]), 2)}
        if not k.startswith('LR, combined'):
            m, l, h, pv = c.corrected_t(v - ref, test_frac=0.2)
            d.update(delta=f'{m:+.1f} ({l:.1f} to {h:.1f})', p=round(pv, 3))
        t9.append(d)
    print(pd.DataFrame(t9).to_string(index=False)); c.save(pd.DataFrame(t9), 'table09_repeated_cv.csv')

    # ================= Table 12: outcome and sample definitions (seed-42 partition)
    fold = rec['fold_seed42'].values
    p_ref = rec['pred_LR_seed42'].values
    t12 = []

    def setting(name, df, yy):
        tx, SS = df['desc'].values, c.structural(df)
        fo = c.folds(yy, df['desc'].map(c.norm_desc).values)
        d, _ = row(name, yy, c.cv_predict(tx, SS, yy, fo, model='LR'), fo)
        d['dummy_f1'] = round(f1_by_fold(yy, c.dummy_predict(yy, fo, 'stratified'), fo).mean(), 1)
        t12.append(d)

    d, ref_f1 = row('Primary tiers (<4.0 / 4.0-4.4 / >=4.5)', y, p_ref, fold)
    d['dummy_f1'] = round(f1_by_fold(y, c.dummy_predict(y, fold, 'stratified'), fold).mean(), 1); t12.append(d)
    setting('Cut-offs 4.2 and 4.6', a, c.make_tiers(rating, 4.2, 4.6))
    q1, q2 = np.quantile(rating, [1 / 3, 2 / 3])
    setting(f'Empirical tertiles (cut-offs {q1:.1f}, {q2:.1f})', a, c.make_tiers(rating, q1, q2))
    t12.append(row('Cumulative ordinal LR, primary tiers', y, cumulative_ordinal(text, S, y, fold), fold)[0])
    pr = np.empty(len(y)); base = np.empty(len(y))
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        Xtr, Xte = c.design(text, S, tr, te)
        pr[te] = RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(Xtr, rating[tr]).predict(Xte)
        base[te] = rating[tr].mean()
    t12.append({'setting': 'Ridge regression on raw rating', 'n': len(y), 'R2': round(r2_score(rating, pr), 3),
                'MAE': round(np.abs(rating - pr).mean(), 3), 'MAE_train_mean': round(np.abs(rating - base).mean(), 3),
                'spearman': round(stats.spearmanr(rating, pr)[0], 2)})
    rd = r[r.rated & r.described].reset_index(drop=True)
    variants = [('Excluding single-character-only selections', a[a.marker_group != 'single']),
                ('Rated and described records not selected', rd[~rd.selected]),
                ('All rated and described records', rd),
                ('Excluding integer-valued ratings', a[a.rating % 1 != 0])]
    for name, df in variants:
        df = df.reset_index(drop=True)
        setting(name, df, c.make_tiers(df['rating'].values))
    print(pd.DataFrame(t12).to_string(index=False)); c.save(pd.DataFrame(t12), 'table12_outcome_sample.csv')

    # ================= Table 13: interpretation and robustness checks (seed-42 partition)
    t13 = [row('Combined LR, C = 0.2 (reference)', y, p_ref, fold)[0]]

    def add(name, p, fo=fold):
        t13.append(row(name, y, p, fo, ref=ref_f1)[0])

    add('Description length only (LR)', c.cv_predict(text, c.structural(a, only='length'), y, fold, use_text=False))
    add('Status markers only (LR)', c.cv_predict(text, c.structural(a, only='status'), y, fold, use_text=False))
    masked = np.array([c.STATUS_RE.sub('', t) for t in text])
    add('Combined LR, status markers masked', c.cv_predict(masked, S, y, fold))
    add('Combined LR, missing-price indicator added', c.cv_predict(text, c.structural(a, missing_indicator=True), y, fold))
    add('Combined LR, ticket features removed', c.cv_predict(text, c.structural(a, ticket=False), y, fold))
    add('Combined LR, corrected aspect flags', c.cv_predict(text, c.structural(a, flags='corrected'), y, fold))
    for thr in (0.8, 0.5):
        g = c.near_duplicate_groups(text, thr)
        sizes = pd.Series(g).value_counts()
        print(f'  Jaccard >= {thr}: {int(sizes[sizes > 1].sum())} records in groups larger than one')
        fo = c.folds(y, g); rec[f'fold_neardup_{thr}'] = fo
        add(f'Combined LR, near-duplicate groups (Jaccard >= {thr})', c.cv_predict(text, S, y, fo), fo)
    cg = [dict(C=v) for v in C_GRID]
    add('Combined LR, nested selection of C', nested(text, S, y, fold, groups, 'LR', cg))
    add('Combined SVM, nested selection of C', nested(text, S, y, fold, groups, 'SVM', cg))
    tg = [dict(C=v, kind=k) for k in ('char24', 'char13') for v in (0.05, 0.2, 1.0)]
    add('Text-only LR, nested selection of n-gram range and C', nested(text, S, y, fold, groups, 'LR', tg, use_struct=False))
    rng = np.random.default_rng(c.SEED); lc = []
    for frac in (0.25, 0.5, 0.75):
        vals = []
        for _ in range(3):
            fs = []
            for f in range(5):
                tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
                tr = rng.choice(tr, int(len(tr) * frac), replace=False)
                Xtr, Xte = c.design(text, S, tr, te)
                fs.append(c.macro_f1(y[te], c.classifier('LR').fit(Xtr, y[tr]).predict(Xte)) * 100)
            vals.append(np.mean(fs))
        lc.append(np.mean(vals))
    t13.append({'setting': 'Combined LR, 25% / 50% / 75% of training folds',
                'macro_f1': ' / '.join(f'{v:.1f}' for v in lc), 'delta': ' / '.join(f'{v - ref_f1:+.1f}' for v in lc)})
    print(pd.DataFrame(t13).to_string(index=False)); c.save(pd.DataFrame(t13), 'table13_interpretation.csv')

    # ---- supporting figures quoted in Section 4.6
    has = np.array([bool(c.STATUS_RE.search(t)) for t in text]); ln = a['desc'].str.len().values
    print(f'  status markers in {has.mean()*100:.1f}% of descriptions; low-tier share '
          f'{(y[has] == 0).mean()*100:.1f}% with, {(y[~has] == 0).mean()*100:.1f}% without')
    print('  median description length by tier:', [int(np.median(ln[y == k])) for k in range(3)])
    conf = np.zeros(len(y))
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        Xtr, Xte = c.design(text, S, tr, te)
        conf[te] = c.classifier('LR').fit(Xtr, y[tr]).predict_proba(Xte).max(1)
    wrong = np.where(p_ref != y)[0]; top = wrong[np.argsort(-conf[wrong])[:100]]
    integer = rating % 1 == 0
    print(f'  100 most confident errors: {(p_ref[top] == 0).sum()} false low; median length '
          f'{int(np.median(ln[top]))}; integer-valued {integer[top].mean()*100:.1f}% vs {integer.mean()*100:.1f}% in sample')
    c.save(rec, 'records_robustness_folds_predictions.csv')


if __name__ == '__main__':
    main()
