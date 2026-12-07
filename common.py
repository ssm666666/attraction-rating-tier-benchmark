"""Shared definitions for the attraction rating-tier benchmark.

Lexicons, sample construction, feature building, grouped cross-validation and
metrics. Every rule here follows Section 3 of the manuscript.
"""
import glob, hashlib, os, re
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

SEED = 42
N_BOOT = int(os.environ.get('N_BOOT', 2000))
RAW_DIR = os.environ.get('RAW_DIR', 'data/raw')
OUT_DIR = os.environ.get('OUT_DIR', 'outputs')
TIERS = ['low', 'middle', 'high']

# Column names in the Kaggle city files. The first name found in a file is used;
# edit these lists if the files use other headers.
COLS = {
    'name': ['名字', 'name', 'Name', '景点名称'],
    'url': ['链接', 'url', 'URL', 'link'],
    'desc': ['介绍', 'description', 'intro', '简介'],
    'rating': ['评分', 'rating', 'score'],
    'ticket': ['门票', 'ticket', 'tickets'],
}

# ---------------------------------------------------------------- Table 2
VILLAGE = ['村', '乡村', '古镇', '古村', '古寨', '苗寨', '侗寨', '田园', '农家', '农业', '采摘', '农场',
           '牧场', '梯田', '民俗村', '渔村', '水乡', '屯', 'Village', 'Farm', 'Ranch', 'Countryside',
           'Rural', 'Ancient Town']
NATURE = ['山', '湖', '森林', '湿地', '草原', '峡谷', '瀑布', '溪', '海滩', '海湾', '岛', '温泉', '溶洞',
          '自然保护区', '国家公园', '地质公园', '沙漠', '雪山', '冰川', '竹海', '花海', '水库', '天池', '海岸',
          '丹霞', '喀斯特', '林', '原始', 'Mountain', 'Lake', 'Forest', 'Island', 'Valley', 'Wetland',
          'Grassland', 'Hot Spring', 'Waterfall', 'Beach', 'Canyon', 'Gorge', 'Nature Reserve',
          'Geopark']
EXCLUDE = ['中山公园', '中山路', '中山四路', '中山大道', '中山陵']

# ---------------------------------------------------------------- Table 3 (corrected)
ASPECTS = ['heritage', 'nature', 'service', 'food', 'facilities', 'price', 'access']
ZH = {
 'heritage': '历史, 文化, 遗址, 遗产, 文物, 古迹, 古建, 古镇, 古村, 古城, 民俗, 传统, 寺庙, 寺院, 道观, 祠堂, 故居, 非遗, 传说, 明清, 唐代, 宋代, 清代, 明代, 碑刻, 壁画, 石刻, 民族, 风情, 宗教, 佛教, 道教',
 'nature': '自然, 森林, 生态, 风景, 景色, 景观, 湿地, 草原, 峡谷, 瀑布, 溪流, 溪水, 植被, 空气, 清澈, 秀丽, 壮观, 风光, 植物, 动物, 鸟类, 山水, 山峰, 湖泊, 海滩, 沙滩, 海岛, 温泉, 溶洞, 原始, 天然, 氧吧, 云海, 日出, 雪山, 花海',
 'service': '服务, 导游, 讲解, 接待, 热情, 员工, 工作人员, 住宿, 民宿, 酒店, 客栈, 农家乐, 度假村, 宾馆, 入住, 房间',
 'food': '美食, 特产, 小吃, 农产品, 土特产, 餐饮, 餐厅, 饭店, 品尝, 茶叶, 茶园, 水果, 采摘, 农家菜, 美味, 烧烤, 海鲜, 野菜, 土鸡, 农家饭',
 'facilities': '设施, 停车, 停车场, 厕所, 卫生间, 索道, 缆车, 观光车, 游客中心, 游客服务中心, 步道, 栈道, 码头, 电梯',
 'price': '门票, 免费, 票价, 收费, 价格, 性价比, 优惠, 元/人, 费用, 免票, 不收费',
 'access': '交通, 公交, 地铁, 自驾, 高速, 公里, 距离, 车程, 路线, 乘车, 班车, 公路, 国道, 省道, 机场, 火车, 高铁, 便利, 便捷, 直达, 通车, 分钟',
}
EN = {
 'heritage': 'heritage, history, historic, ancient, temple, culture, cultural, folk',
 'nature': 'scenery, natural, nature, landscape, forest, wetland, ecology, ecological',
 'service': 'service, guide, hotel, homestay, resort, staff, accommodation',
 'food': 'food, snack, cuisine, tea, restaurant, dish, seafood, fruit',
 'facilities': 'facilities, parking, cable car, boardwalk, pier, visitor center, visitor centre',
 'price': 'ticket, free, price, fee, admission',
 'access': 'transport, bus, drive, distance, km, highway, route, airport, minute, minutes',
}
# Supplementary Table S2: original lexicon (all terms matched as substrings).
EN_ORIG = dict(EN, nature='scenery, natural, nature, landscape, forest, wetland, ecolog',
               facilities='facilities, parking, cable car, boardwalk, visitor cent, pier, camp',
               access='transport, bus, drive, distance, km, highway, route, airport, minute')
ZH_ORIG = dict(ZH, facilities=ZH['facilities'] + ', 游乐, 游乐场, 游船, 露营, 营地, 滑道, 玻璃桥')
_split = lambda s: [t.strip() for t in s.split(',') if t.strip()]

STATUS_RE = re.compile(r'[1-5]A|A{3,5}|国家级|世界遗产|国家公园|地质公园')


def aspect_flags(texts, corrected):
    """Seven 0/1 aspect flags per description (case-insensitive)."""
    out = np.zeros((len(texts), len(ASPECTS)), dtype=float)
    low = [str(t).lower() for t in texts]
    for j, a in enumerate(ASPECTS):
        zh = _split(ZH[a] if corrected else ZH_ORIG[a])
        en = _split(EN[a] if corrected else EN_ORIG[a])
        if corrected:   # English terms as whole words
            en_re = re.compile(r'(?<![a-z])(?:' + '|'.join(re.escape(e) for e in en) + r')(?![a-z])')
            hit = lambda t: any(z in t for z in zh) or bool(en_re.search(t))
        else:           # everything as substrings
            hit = lambda t: any(z in t for z in zh) or any(e in t for e in en)
        out[:, j] = [hit(t) for t in low]
    return out


# ---------------------------------------------------------------- ticket coding (Section 3.4)
FREE = {'免费', '免费开放', '免费参观', '免费游览', '免门票', '无需门票', '无门票', 'free', '免票'}
PRICE_RE = re.compile(r'^(?:门票|票价|成人票)?[:：]?[¥￥]?(\d+(?:\.\d+)?)元?(?:/人|每人|/位|一人)?$')


def code_ticket(s):
    """Return (explicit_free, price). Conservative whole-field rules; else unspecified."""
    if not isinstance(s, str):
        return 0, np.nan
    t = re.sub(r'\s+', '', s).rstrip('。.；;，,!！').lower()
    if t in FREE:
        return 1, np.nan
    m = PRICE_RE.match(t)
    if m and float(m.group(1)) > 0:
        return 0, float(m.group(1))
    return 0, np.nan


# ---------------------------------------------------------------- sample construction
def _read_csv(path):
    for enc in ('utf-8-sig', 'gb18030'):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'cannot decode {path}')


def _pick(df, key):
    for c in COLS[key]:
        if c in df.columns:
            return df[c]
    raise KeyError(f'no column for "{key}" among {list(df.columns)}; edit COLS in common.py')


def norm_desc(s):
    return re.sub(r'\s+', '', str(s).lower())


def marker_group(name):
    """none | single (single-character markers only) | nature (multi-character
    natural-landscape marker) | village (multi-character village/countryside marker)."""
    if any(x in name for x in EXCLUDE):
        return 'none'
    v = [m for m in VILLAGE if m in name]
    n = [m for m in NATURE if m in name]
    if not v and not n:
        return 'none'
    if any(len(m) > 1 for m in v):
        return 'village'
    if any(len(m) > 1 for m in n):
        return 'nature'
    return 'single'


def load_records(raw_dir=RAW_DIR, verbose=True):
    """Concatenate city files in sorted filename order and deduplicate by URL."""
    frames = []
    files = sorted(glob.glob(os.path.join(raw_dir, '*.csv')))
    for f in files:
        d = _read_csv(f)
        if len(d) == 0:
            continue
        frames.append(pd.DataFrame({
            'city': os.path.splitext(os.path.basename(f))[0],
            'name': _pick(d, 'name').fillna(''), 'url': _pick(d, 'url'),
            'desc': _pick(d, 'desc'), 'rating_raw': _pick(d, 'rating'),
            'ticket': _pick(d, 'ticket'), 'city_file_n': len(d)}))
    r = pd.concat(frames, ignore_index=True)
    n_all = len(r)
    r = r.drop_duplicates('url', keep='first').reset_index(drop=True)
    r['record_id'] = [hashlib.sha1(str(u).encode()).hexdigest()[:16] for u in r['url']]
    rating = pd.to_numeric(r['rating_raw'], errors='coerce')
    r['rating'] = rating.where(rating > 0)
    r['rated'] = r['rating'].notna()
    r['desc'] = r['desc'].fillna('').astype(str)
    r['described'] = r['desc'].str.strip().ne('')
    r['marker_group'] = [marker_group(n) for n in r['name']]
    r['selected'] = r['marker_group'].ne('none')
    r['analytic'] = r['selected'] & r['rated'] & r['described']
    if verbose:
        a = r[r.analytic]
        tier = make_tiers(a.rating.values)
        checks = [('non-empty city files', len(frames), 349), ('records', n_all, 33174),
                  ('unique URLs', len(r), 30938), ('rated', int(r.rated.sum()), 13984),
                  ('described', int(r.described.sum()), 15599), ('name-selected', int(r.selected.sum()), 11872),
                  ('selected and rated', int((r.selected & r.rated).sum()), 5204),
                  ('analytic sample', len(a), 4511), ('low tier', int((tier == 0).sum()), 527),
                  ('middle tier', int((tier == 1).sum()), 1647), ('high tier', int((tier == 2).sum()), 2337),
                  ('description groups', a.desc.map(norm_desc).nunique(), 4507)]
        print('Sample construction (obtained | reported in the paper)')
        for k, got, exp in checks:
            print(f'  {k:24s} {got:>7,d} | {exp:>7,d} {"" if got == exp else "  <-- differs"}')
    return r


def make_tiers(rating, c1=4.0, c2=4.5):
    r = np.asarray(rating, dtype=float)
    return (r >= c1).astype(int) + (r >= c2).astype(int)


# ---------------------------------------------------------------- features
def structural(df, flags='orig', missing_indicator=False, ticket=True, only=None):
    """Ten structural inputs: explicit-free, log(1+price), log(1+length), seven aspect flags."""
    coded = [code_ticket(t) for t in df['ticket']]
    free = np.array([c[0] for c in coded], float)
    price = np.array([c[1] for c in coded], float)
    length = np.log1p(df['desc'].str.len().values.astype(float))
    if only == 'length':
        return length[:, None]
    if only == 'status':
        return np.array([[float(bool(STATUS_RE.search(t)))] for t in df['desc']])
    cols = []
    if ticket:
        cols += [free, np.log1p(np.nan_to_num(price, nan=0.0))]
        if missing_indicator:
            cols.append(np.isnan(price).astype(float))
    cols.append(length)
    X = np.column_stack(cols)
    return np.hstack([X, aspect_flags(df['desc'], corrected=(flags == 'corrected'))])


def jieba_tokens(text):
    import jieba
    return [w for w in jieba.lcut(text) if len(w.strip()) > 1]


def vectorizer(kind='char24'):
    if kind == 'char24':
        return TfidfVectorizer(analyzer='char', ngram_range=(2, 4), max_features=4000, sublinear_tf=True)
    if kind == 'char13':
        return TfidfVectorizer(analyzer='char', ngram_range=(1, 3), max_features=8000, sublinear_tf=True)
    if kind == 'word12':
        return TfidfVectorizer(tokenizer=jieba_tokens, token_pattern=None, ngram_range=(1, 2),
                               max_features=8000, sublinear_tf=True)
    raise ValueError(kind)


def classifier(name, C=0.2, weighted=True, alpha=None):
    cw = 'balanced' if weighted else None
    if name == 'NB':
        return MultinomialNB(alpha=0.1 if alpha is None else alpha)
    if name == 'CNB':
        return ComplementNB(alpha=0.5 if alpha is None else alpha)
    if name == 'LR':
        return LogisticRegression(C=C, class_weight=cw, solver='lbfgs', max_iter=3000)
    if name == 'SVM':
        return LinearSVC(C=C, class_weight=cw)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                      class_weight='balanced_subsample', random_state=SEED, n_jobs=-1)
    raise ValueError(name)


def design(text, S, tr, te, use_text=True, use_struct=True, kind='char24'):
    """Fit TF-IDF and the min-max scaler on the training fold only."""
    parts_tr, parts_te = [], []
    if use_struct:
        sc = MinMaxScaler().fit(S[tr])
        parts_tr.append(sparse.csr_matrix(sc.transform(S[tr])))
        parts_te.append(sparse.csr_matrix(np.clip(sc.transform(S[te]), 0, 1)))
    if use_text:
        v = vectorizer(kind).fit(text[tr])
        parts_tr.append(v.transform(text[tr])); parts_te.append(v.transform(text[te]))
    return sparse.hstack(parts_tr).tocsr(), sparse.hstack(parts_te).tocsr()


def folds(y, groups, seed=SEED, k=5):
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.empty(len(y), int)
    for i, (_, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        fold[te] = i
    return fold


def cv_predict(text, S, y, fold, model='LR', **kw):
    """Out-of-fold predictions. kw: C, weighted, alpha, use_text, use_struct, kind."""
    mk = {k: kw.pop(k) for k in ('C', 'weighted', 'alpha') if k in kw}
    pred = np.empty(len(y), int)
    for f in np.unique(fold):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        Xtr, Xte = design(text, S, tr, te, **kw)
        pred[te] = classifier(model, **mk).fit(Xtr, y[tr]).predict(Xte)
    return pred


def dummy_predict(y, fold, strategy, seed=SEED):
    pred = np.empty(len(y), int)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        d = DummyClassifier(strategy=strategy, random_state=seed).fit(np.zeros((tr.sum(), 1)), y[tr])
        pred[te] = d.predict(np.zeros((te.sum(), 1)))
    return pred


# ---------------------------------------------------------------- metrics
def macro_f1(y, p, labels=(0, 1, 2)):
    return precision_recall_fscore_support(y, p, labels=list(labels), average='macro', zero_division=0)[2]


def fold_table(y, pred, fold, labels=(0, 1, 2)):
    """Mean and sample SD (K-1 df) across folds, in percent."""
    rows = []
    for f in np.unique(fold):
        m = fold == f
        pr, rc, f1, _ = precision_recall_fscore_support(y[m], pred[m], labels=list(labels),
                                                        average='macro', zero_division=0)
        rows.append([accuracy_score(y[m], pred[m]), pr, rc, f1])
    a = np.array(rows) * 100
    return dict(zip(['acc', 'P', 'R', 'F1'], [f'{mu:.1f} ± {sd:.1f}' for mu, sd in zip(a.mean(0), a.std(0, ddof=1))])), a


def cramers_v_corrected(cm):
    """Bergsma (2013) bias-corrected Cramér's V; also returns chi-square and p."""
    cm = cm[cm.sum(1) > 0][:, cm.sum(0) > 0]
    chi2, p, _, _ = stats.chi2_contingency(cm, correction=False)
    n = cm.sum(); r, k = cm.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(min(kc - 1, rc - 1), 1e-12)), chi2, p


def qwk(y, p):
    return cohen_kappa_score(y, p, weights='quadratic', labels=[0, 1, 2])


def ordinal_summary(y, pred, boot=True, seed=SEED):
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    v, chi2, p = cramers_v_corrected(cm)
    out = {t: f'{f1[i]*100:.1f} ({pr[i]*100:.1f}/{rc[i]*100:.1f})' for i, t in enumerate(TIERS)}
    out.update(pred_low_pct=round((pred == 0).mean() * 100, 1), MAE=round(np.abs(y - pred).mean(), 3),
               QWK=round(qwk(y, pred), 3), spearman=round(stats.spearmanr(y, pred)[0], 3),
               chi2=round(chi2, 1), p=p, cramers_v=round(v, 2))
    if boot:
        rng = np.random.default_rng(seed); n = len(y); mae, kap = [], []
        for _ in range(N_BOOT):
            i = rng.integers(0, n, n)
            mae.append(np.abs(y[i] - pred[i]).mean()); kap.append(qwk(y[i], pred[i]))
        out['MAE_ci'] = '[%.3f–%.3f]' % tuple(np.percentile(mae, [2.5, 97.5]))
        out['QWK_ci'] = '[%.3f–%.3f]' % tuple(np.percentile(kap, [2.5, 97.5]))
    return out, cm


def corrected_t(diffs, test_frac):
    """Corrected resampled t statistic (Nadeau and Bengio 2003) for paired split differences."""
    d = np.asarray(diffs, float); n = len(d)
    se = np.sqrt((1.0 / n + test_frac / (1 - test_frac)) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else 0.0
    half = stats.t.ppf(0.975, n - 1) * se
    return d.mean(), d.mean() - half, d.mean() + half, 2 * stats.t.sf(abs(t), n - 1)


def near_duplicate_groups(desc, threshold):
    """Connected components of descriptions linked by Jaccard similarity of
    character 5-gram shingle sets >= threshold (exact duplicates are always linked)."""
    normed = [norm_desc(d) for d in desc]
    X = CountVectorizer(analyzer='char', ngram_range=(5, 5), binary=True, lowercase=False).fit_transform(normed)
    X = X.astype(np.int32); size = np.asarray(X.sum(1)).ravel()
    inter = (X @ X.T).tocoo()
    m = inter.row < inter.col
    r, c, v = inter.row[m], inter.col[m], inter.data[m]
    jac = v / (size[r] + size[c] - v)
    keep = jac >= threshold
    g = sparse.coo_matrix((np.ones(keep.sum()), (r[keep], c[keep])), shape=(len(normed),) * 2)
    _, comp = connected_components(g, directed=False)
    # merge exact duplicates (covers descriptions shorter than five characters)
    first = {}
    comp = comp.copy()
    for i, t in enumerate(normed):
        if t in first:
            comp[comp == comp[i]] = comp[first[t]]
        else:
            first[t] = i
    return comp


def city_groups(df):
    """Cities linked by an identical normalized description form one transfer group."""
    cities = {c: i for i, c in enumerate(sorted(df['city'].unique()))}
    key = df['desc'].map(norm_desc)
    rows, cols = [], []
    for _, g in df.groupby(key):
        cs = sorted({cities[c] for c in g['city']})
        rows += cs[:-1]; cols += cs[1:]
    g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cities),) * 2)
    _, comp = connected_components(g, directed=False)
    return df['city'].map(lambda c: comp[cities[c]]).values


def save(df, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  saved {path}')
