"""Primary analyses: Tables 5-8, 10 and 11 and Supplementary Tables S1 and S3.

Usage:  python run_primary.py            (expects the city CSV files in data/raw/)
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import common as c


def main():
    r = c.load_records()
    a = r[r.analytic].reset_index(drop=True)
    text, y = a['desc'].values, c.make_tiers(a['rating'].values)
    S = c.structural(a)                       # original aspect flags, as in the primary models
    groups = a['desc'].map(c.norm_desc).values
    fold = c.folds(y, groups)
    assert all(len(set(fold[groups == g])) == 1 for g in pd.unique(groups)[:200])
    rec = a[['record_id', 'city', 'rating', 'marker_group']].copy()
    rec['tier'] = y; rec['fold'] = fold

    # ---- Table 5 / Table 8 / S1: four combined-feature models
    t5, t8, s1 = [], [], []
    maj = c.dummy_predict(y, fold, 'most_frequent')
    t5.append({'model': 'Majority', **c.fold_table(y, maj, fold)[0]})
    for m in ['NB', 'LR', 'SVM', 'RF']:
        p = c.cv_predict(text, S, y, fold, model=m)
        rec[f'pred_{m}'] = p
        t5.append({'model': m, **c.fold_table(y, p, fold)[0]})
        o, cm = c.ordinal_summary(y, p)
        t8.append({'model': m, **o})
        for i, t in enumerate(c.TIERS):
            s1.append({'model': m, 'observed': t, **{f'pred_{u}': cm[i, j] for j, u in enumerate(c.TIERS)}})
    p_text = c.cv_predict(text, S, y, fold, model='LR', use_struct=False)
    rec['pred_LR_text'] = p_text
    t5.append({'model': 'LR (text only)', **c.fold_table(y, p_text, fold)[0]})
    t8.append({'model': 'Always high', 'MAE': round(np.abs(y - 2).mean(), 3), 'QWK': 0.0})
    pri = np.bincount(y, minlength=3) / len(y)
    exp_mae = sum(pri[i] * pri[j] * abs(i - j) for i in range(3) for j in range(3))
    t8.append({'model': 'Stratified random (expected)', 'MAE': round(exp_mae, 3), 'QWK': 0.0})
    print(pd.DataFrame(t5).to_string(index=False)); print(pd.DataFrame(t8).to_string(index=False))
    c.save(pd.DataFrame(t5), 'table05_primary.csv'); c.save(pd.DataFrame(t8), 'table08_ordinal.csv')
    c.save(pd.DataFrame(s1), 'tableS1_confusion.csv')

    # ---- Table 6: binary high-versus-other
    yb = (y == 2).astype(int); t6 = []
    for m in ['NB', 'LR', 'SVM', 'RF']:
        p = c.cv_predict(text, S, yb, fold, model=m)
        acc = np.array([accuracy_score(yb[fold == f], p[fold == f]) for f in range(5)]) * 100
        t6.append({'model': m, 'binary_acc': f'{acc.mean():.1f} ± {acc.std(ddof=1):.1f}'})
    c.save(pd.DataFrame(t6), 'table06_binary.csv')

    # ---- Table 7: dummy controls
    t7 = []
    for s in ['most_frequent', 'stratified', 'uniform']:
        d = c.fold_table(y, c.dummy_predict(y, fold, s), fold)[0]
        t7.append({'control': s, 'acc': d['acc'], 'F1': d['F1']})
    c.save(pd.DataFrame(t7), 'table07_dummies.csv')

    # ---- Table 10: matched LR ablations and held-out cities
    t10 = [{'config': 'LR text only', **c.fold_table(y, p_text, fold)[0]},
           {'config': 'LR structural only', **c.fold_table(y, c.cv_predict(text, S, y, fold, model='LR', use_text=False), fold)[0]},
           {'config': 'LR combined', **c.fold_table(y, rec['pred_LR'].values, fold)[0]}]
    cfold = c.folds(y, c.city_groups(a))
    rec['fold_city'] = cfold
    for m in ['LR', 'SVM']:
        p = c.cv_predict(text, S, y, cfold, model=m)
        rec[f'pred_{m}_heldout_city'] = p
        t10.append({'config': f'{m} combined held-out cities', **c.fold_table(y, p, cfold)[0]})
    c.save(pd.DataFrame(t10), 'table10_ablation_city.csv')

    # ---- Table 11: text-only sensitivity configurations
    cfgs = [('Text LR C=0.05', dict(model='LR', C=0.05)), ('Text SVM C=0.05', dict(model='SVM', C=0.05)),
            ('Text LR C=0.2', dict(model='LR')), ('Text SVM C=0.2', dict(model='SVM')),
            ('Text LR C=1.0', dict(model='LR', C=1.0)), ('Text SVM C=1.0', dict(model='SVM', C=1.0)),
            ('Text LR char1-3', dict(model='LR', kind='char13')), ('Text LR word1-2', dict(model='LR', kind='word12')),
            ('Text Complement NB', dict(model='CNB', alpha=0.5)), ('Text Multinomial NB', dict(model='NB', alpha=0.5)),
            ('Text LR unweighted', dict(model='LR', weighted=False))]
    t11 = []
    for name, kw in cfgs:
        try:
            d = c.fold_table(y, c.cv_predict(text, S, y, fold, use_struct=False, **kw), fold)[0]
            t11.append({'config': name, 'acc': d['acc'], 'F1': d['F1']})
        except ImportError:
            print(f'  {name}: skipped (jieba is not installed)')
    c.save(pd.DataFrame(t11), 'table11_text_sensitivity.csv')

    # ---- Supplementary Table S3: largest text-only LR coefficients per tier
    v = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), max_features=4000, sublinear_tf=True)
    lr = LogisticRegression(C=0.2, class_weight='balanced', max_iter=3000).fit(v.fit_transform(text), y)
    names = np.array(v.get_feature_names_out())
    s3 = pd.DataFrame({t: [f'{names[i]} {lr.coef_[k, i]:.2f}' for i in np.argsort(-lr.coef_[k])[:15]]
                       for k, t in enumerate(c.TIERS)})
    c.save(s3, 'tableS3_coefficients.csv')

    # record-level release: identifiers, labels, folds and predictions (no description text)
    c.save(rec, 'records_primary_folds_predictions.csv')


if __name__ == '__main__':
    main()
