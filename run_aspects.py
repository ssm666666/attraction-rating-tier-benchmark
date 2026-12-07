"""Sample comparison, name-filter validation and aspect audit: Section 4.1, Tables 4 and 14.

Usage:
  python run_aspects.py                      descriptive tables
  python run_aspects.py --frames             draw the coding frames (300 + 200 + 50 records)
  python run_aspects.py --coded DIR          summarise completed coding sheets in DIR

Coding sheets (CSV) expected by --coded:
  filter_selected.csv      record_id, marker_group, code   (code: rural | nature | urban | unclear)
  filter_nonselected.csv   record_id, code
  aspects.csv              record_id, heritage, nature, service, food, facilities, price, access (0/1)
"""
import os, sys
import numpy as np
import pandas as pd
import common as c

LABEL = {'heritage': 'Cultural heritage', 'nature': 'Natural environment', 'service': 'Hospitality / service',
         'food': 'Food & produce', 'facilities': 'Facilities', 'price': 'Price / value', 'access': 'Accessibility'}


def cluster_boot_diff(values, mask, city, seed=c.SEED):
    """95% percentile interval for mean(values[mask]) - mean(values[~mask]), resampling cities."""
    rng = np.random.default_rng(seed)
    idx = {k: np.where(city == k)[0] for k in np.unique(city)}
    keys = list(idx); out = []
    for _ in range(c.N_BOOT):
        take = np.concatenate([idx[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        v, m = values[take], mask[take]
        if m.any() and (~m).any():
            out.append(v[m].mean() - v[~m].mean())
    return np.percentile(out, [2.5, 97.5])


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (mid - half) * 100, (mid + half) * 100


def descriptive(r):
    a = r[r.analytic]
    rated = r[r.rated]
    lo, hi = cluster_boot_diff(rated.rating.values, rated.selected.values, rated.city.values)
    print(f'Mean rating: all rated {rated.rating.mean():.2f}; name-filtered {rated[rated.selected].rating.mean():.2f}; '
          f'others {rated[~rated.selected].rating.mean():.2f}; difference CI {lo:.2f} to {hi:.2f}')
    ex = r[r.selected & ~r.analytic]
    comp = pd.DataFrame({'included_%': a.marker_group.value_counts(normalize=True) * 100,
                         'excluded_%': ex.marker_group.value_counts(normalize=True) * 100}).round(1)
    print(f'Included {len(a):,} vs excluded {len(ex):,} name-filtered records by marker group'); print(comp)
    print(f'  from capped city files (>=100 rows): included {(a.city_file_n >= 100).mean()*100:.1f}%, '
          f'excluded {(ex.city_file_n >= 100).mean()*100:.1f}%')
    print(f'  excluded: {(~ex.rated & ~ex.described).sum():,} neither, {(ex.described & ~ex.rated).sum():,} '
          f'described but unrated, {(ex.rated & ~ex.described).sum():,} rated but undescribed')
    c.save(comp.reset_index(names='marker_group'), 'section41_included_vs_excluded.csv')

    # ---- Table 14
    F = c.aspect_flags(a.desc, corrected=True).astype(bool)
    other = r[r.rated & r.described & ~r.selected]
    Fo = c.aspect_flags(other.desc, corrected=True).astype(bool)
    rows = []
    for j, k in enumerate(c.ASPECTS):
        m = F[:, j]; lo, hi = cluster_boot_diff(a.rating.values, m, a.city.values)
        rows.append({'aspect': LABEL[k], 'mentions': f'{m.sum():,} ({m.mean()*100:.1f})',
                     'not_selected_%': round(Fo[:, j].mean() * 100, 1),
                     'mean_with': round(a.rating.values[m].mean(), 2), 'mean_without': round(a.rating.values[~m].mean(), 2),
                     'difference': f'{a.rating.values[m].mean() - a.rating.values[~m].mean():+.2f} ({lo:+.2f} to {hi:+.2f})'})
    t = pd.DataFrame(rows).sort_values('mentions', key=lambda s: s.str.split(' ').str[0].str.replace(',', '').astype(int),
                                       ascending=False)
    print(t.to_string(index=False)); c.save(t, 'table14_aspects.csv')
    Forig = c.aspect_flags(a.desc, corrected=False).astype(bool)
    print('  flags changed by the lexicon correction:', dict(zip(c.ASPECTS, (F != Forig).sum(0))))


def frames(r):
    """Sampling frames for manual coding. NOTE: re-drawing gives the same records only with
    the same data, library versions and seed; keep the released sheets as the record of what was coded."""
    rng = np.random.default_rng(c.SEED); os.makedirs(c.OUT_DIR, exist_ok=True)
    sel = pd.concat([r[r.marker_group == g].sample(100, random_state=int(rng.integers(1e9)))
                     for g in ('single', 'nature', 'village')])
    non = r[~r.selected].sample(200, random_state=int(rng.integers(1e9)))
    asp = r[r.analytic].sample(50, random_state=int(rng.integers(1e9)))
    cols = ['record_id', 'marker_group', 'name', 'city', 'desc']
    sel[cols].assign(code='').to_csv(f'{c.OUT_DIR}/frame_filter_selected.csv', index=False, encoding='utf-8-sig')
    non[cols].assign(code='').to_csv(f'{c.OUT_DIR}/frame_filter_nonselected.csv', index=False, encoding='utf-8-sig')
    asp[cols].assign(**{k: '' for k in c.ASPECTS}).to_csv(f'{c.OUT_DIR}/frame_aspects.csv', index=False, encoding='utf-8-sig')
    print('frames written (they contain description text: for coding only, do not redistribute)')


def coded(r, d):
    sel = pd.read_csv(os.path.join(d, 'filter_selected.csv'))
    non = pd.read_csv(os.path.join(d, 'filter_nonselected.csv'))
    ok = lambda s: s.str.strip().str.lower().isin(['rural', 'nature', 'nature-based'])
    w = r[r.selected].marker_group.value_counts(normalize=True)
    rows, est, var = [], 0.0, 0.0
    for g, lab in [('single', 'Single-character markers only'), ('nature', 'Multi-character natural-landscape markers'),
                   ('village', 'Village or countryside markers')]:
        s = sel[sel.marker_group == g]; k, n = int(ok(s.code).sum()), len(s); p = k / n
        lo, hi = wilson(k, n); rows.append({'check': lab, 'n': n, 'estimate': round(p * 100, 1), 'ci': f'{lo:.1f}–{hi:.1f}'})
        est += w[g] * p; var += w[g] ** 2 * p * (1 - p) / n
    rows.insert(0, {'check': 'Selected records (weighted precision)', 'n': len(sel), 'estimate': round(est * 100, 1),
                    'ci': f'{(est - 1.96*np.sqrt(var))*100:.1f}–{(est + 1.96*np.sqrt(var))*100:.1f}'})
    k, n = int(ok(non.code).sum()), len(non); lo, hi = wilson(k, n)
    rows.append({'check': 'Non-selected records (false-exclusion rate)', 'n': n, 'estimate': round(k / n * 100, 1),
                 'ci': f'{lo:.1f}–{hi:.1f}'})
    t = pd.DataFrame(rows); print(t.to_string(index=False)); c.save(t, 'table04_filter_validation.csv')
    asp = pd.read_csv(os.path.join(d, 'aspects.csv')).merge(r[['record_id', 'desc']], on='record_id')
    F = c.aspect_flags(asp.desc, corrected=True)
    pr = []
    for j, k in enumerate(c.ASPECTS):
        truth, flag = asp[k].astype(int).values == 1, F[:, j] == 1
        tp = (truth & flag).sum()
        pr.append({'aspect': LABEL[k], 'precision_%': round(tp / max(flag.sum(), 1) * 100, 1),
                   'recall_%': round(tp / max(truth.sum(), 1) * 100, 1), 'coded_mentions': int(truth.sum())})
    print(pd.DataFrame(pr).to_string(index=False)); c.save(pd.DataFrame(pr), 'table14_flag_precision_recall.csv')


if __name__ == '__main__':
    recs = c.load_records(verbose=False)
    if '--frames' in sys.argv:
        frames(recs)
    elif '--coded' in sys.argv:
        coded(recs, sys.argv[sys.argv.index('--coded') + 1])
    else:
        descriptive(recs)
