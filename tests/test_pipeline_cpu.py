"""CPU self-check of the non-GPU half of kaggle/imc25-pipeline.ipynb on a synthetic 2-scene + outliers dataset.
Run:  python tests/test_pipeline_cpu.py   (needs numpy scipy pandas opencv pycolmap)
Expect: both scenes reconstructed, outliers rejected, score close to 1 for every config."""
import os, re, sys, json, tempfile, shutil, sqlite3, time, gc
from collections import defaultdict
import numpy as np, pandas as pd, cv2, pycolmap
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

NB = os.path.join(os.path.dirname(__file__), '..', 'kaggle', 'imc25-pipeline.ipynb')
CELLS = [''.join(c['source']) for c in json.load(open(NB, encoding='utf8'))['cells'] if c['cell_type'] == 'code']
ns = dict(np=np, pd=pd, cv2=cv2, pycolmap=pycolmap, os=os, shutil=shutil, sqlite3=sqlite3, time=time, gc=gc,
          IS_RERUN=True, defaultdict=defaultdict, coo_matrix=coo_matrix, connected_components=connected_components)
SKIP = ('IS_RERUN =', 'DINO =', 'if RUN_ABLATION', 'matplotlib', "ss = pd.read_csv")  # GPU, ablation, figures, submission
for cell in CELLS:
    if any(k in cell for k in SKIP):
        continue
    if '@torch.inference_mode' in cell:  # only take merge() from the feature cell
        cell = cell[cell.index('def merge'):]
    exec(cell, ns)
TMP = tempfile.mkdtemp()
ns['sfm'].__globals__['TEMP_ROOT'] = TMP

rng = np.random.default_rng(1)
W, H, FOC = 1024, 768, 900.0

def look_at(c):
    z = -c / np.linalg.norm(c); x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); return R, -R @ c

names, kpts, sizes, gt_rows, scene_of = [], [], [], [], []
for s in range(2):
    X = rng.uniform(-1, 1, (600, 3))
    for k in range(12):
        a = 2 * np.pi * k / 12 * 0.5   # half circle
        R, t = look_at(np.array([4 * np.cos(a), 4 * np.sin(a), 0.5 + 0.1 * k]))
        x = (FOC * (X @ R.T + t)[:, :2] / (X @ R.T + t)[:, 2:]) + [W / 2, H / 2]
        kpts.append((x + rng.normal(0, 0.3, x.shape)).astype(np.float32))
        nm = f's{s}_{k:02d}.png'; names.append(nm); sizes.append((W, H)); scene_of.append(s)
        gt_rows.append((nm, f'scene{s}', ';'.join(map(str, R.ravel())), ';'.join(map(str, t))))
for k in range(3):  # outliers: random keypoints
    kpts.append(rng.uniform([0, 0], [W, H], (600, 2)).astype(np.float32))
    nm = f'out_{k}.png'; names.append(nm); sizes.append((W, H)); scene_of.append(-1)
    gt_rows.append((nm, 'outliers', '', ''))
n = len(names)
gt = pd.DataFrame(gt_rows, columns=['image', 'scene', 'rotation_matrix', 'translation_vector'])

matches = {}
for i in range(n):
    for j in range(i + 1, n):
        if scene_of[i] == scene_of[j] >= 0:
            m = np.stack([np.arange(600)] * 2, 1); matches[(i, j)] = m
        else:  # random wrong matches
            matches[(i, j)] = np.stack([rng.choice(600, 40, False), rng.choice(600, 40, False)], 1)
ali = (kpts, matches)
# second "detector": the same points shifted in index space, to exercise merge()
D = dict(names=names, sizes=sizes, img_dir=TMP, feats={'aliked': ali, 'superpoint': ali}, pairs=list(matches))

km, mm = ns['merge']([ali, ali], n)
assert km[0].shape == (1200, 2) and mm[(0, 1)].shape == (1200, 2) and mm[(0, 1)][-1, 0] == 1199, 'merge offsets'
ver = ns['verify'](kpts, matches, sizes, 'magsac')
assert all(scene_of[i] == scene_of[j] for i, j in ver), 'wrong pair survived MAGSAC'
cl = ns['graph_clusters'](n, ver, 60)
assert sorted(map(sorted, cl)) == [list(range(12)), list(range(12, 24))], cl

for name, cfg in ns['CONFIGS'].items():
    assign = ns['reconstruct'](D, cfg, 'test')
    maa, c, h = ns['score_dataset'](gt, assign, {})
    print(f'{name:42s} registered={len(assign):2d}/{n} mAA={maa:.3f} clu={c:.3f} score={h:.3f}')
    assert h > 0.9, 'synthetic scene should reconstruct almost perfectly'
shutil.rmtree(TMP, ignore_errors=True)
print('ALL OK')
