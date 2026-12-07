"""Smoke test on SYNTHETIC data. It only checks that the pipeline runs end to end.

The generated records are random and have nothing to do with the real dataset; the numbers
this test prints are meaningless and must never be reported.

Usage:  python smoke_test.py
"""
import os, subprocess, sys, tempfile
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
PLACES = ['青龙山', '白云湖', '桃花村', '古镇', '森林公园', '人民广场', '博物馆', '温泉度假村', '草原', '中山公园',
          '石林', '水库', '步行街', '梯田', '海滩', '大剧院', '苗寨', '湿地公园']
WORDS = ['风景', '秀丽', '历史', '文化', '门票', '免费', '交通', '便利', '美食', '特产', '设施', '停车场', '森林', '空气',
         '清澈', '位于', '市区', '公里', '游客', '可以', '体验', '景区', '国家级', '5A', '酒店', '服务', '传统', '民俗']

with tempfile.TemporaryDirectory() as tmp:
    raw = os.path.join(tmp, 'raw'); os.makedirs(raw)
    k = 0
    for city in range(40):
        rows = []
        for _ in range(60):
            k += 1
            name = f'{PLACES[rng.integers(len(PLACES))]}{k}'
            desc = ''.join(rng.choice(WORDS, rng.integers(5, 60))) if rng.random() < 0.7 else ''
            rating = rng.choice(['0', '', '5.0', '4.0', '3.0'] + [f'{v:.1f}' for v in np.arange(3.0, 5.01, 0.1)])
            ticket = rng.choice(['免费', '50元', '成人票80元，学生半价', '', '30元/人'])
            rows.append({'名字': name, '链接': f'http://example.invalid/{k if rng.random() > 0.03 else k - 1}',
                         '介绍': desc, '评分': rating, '门票': ticket})
        pd.DataFrame(rows).to_csv(os.path.join(raw, f'city{city:02d}.csv'), index=False, encoding='utf-8-sig')
    env = dict(os.environ, RAW_DIR=raw, OUT_DIR=os.path.join(tmp, 'out'), N_BOOT='50')
    for script in ['run_primary.py', 'run_robustness.py', 'run_aspects.py']:
        print(f'===== {script}')
        res = subprocess.run([sys.executable, os.path.join(ROOT, script)], env=env, cwd=ROOT,
                             capture_output=True, text=True)
        print(res.stdout[-1500:])
        if res.returncode != 0:
            print(res.stderr[-3000:]); sys.exit(1)
    print('SMOKE TEST PASSED; files written:', sorted(os.listdir(env['OUT_DIR'])))
