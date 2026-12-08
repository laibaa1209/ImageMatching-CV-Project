# %% [markdown]
# # Bonus - NVS-NAR-IQA: does geometric alignment with our matcher make PSNR/SSIM usable with non-aligned references?
# Data: NVS-NAR-IQA (LIVE, UT Austin). `nvs_iqa/<index>_{1,2,3,4}.png` + `scores.json`
# (index, scene, p0, p1, ref, score in {0,1}). Per index: _1 and _3 are the two renders, _2 the non-aligned
# reference frame, _4 the real frame at the render viewpoint (used only as an aligned oracle / upper bound).
# Protocol (2AFC): a metric "agrees" if it prefers the same render as the expert annotators. Chance = 50 %.
# Runs on CPU (about 7 s per triplet with 8 cores) or GPU. Resumes from the per-triplet CSV if interrupted.
# Usage: python kaggle/03_bonus_nvs_iqa.py --root NAR_NVS_QA [--limit 200]

# %%
import os, sys, json, time, argparse
import numpy as np, pandas as pd, cv2, torch
from skimage.metrics import structural_similarity
from lightglue import ALIKED, LightGlue
from lightglue.utils import numpy_image_to_torch, rbd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='NAR_NVS_QA')
ap.add_argument('--out', default='results')
ap.add_argument('--limit', type=int, default=0)       # 0 = all 1035 triplets
ap.add_argument('--width', type=int, default=540)     # working width (originals are 1080 x 2400)
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
CSV = f'{args.out}/nvs_iqa_per_triplet.csv'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False); torch.set_num_threads(os.cpu_count())
ext = ALIKED(max_num_keypoints=1024, detection_threshold=0.01).eval().to(DEV)
mat = LightGlue(features='aliked').eval().to(DEV)

def load(idx, k, size=None):
    im = cv2.imread(f'{args.root}/nvs_iqa/{idx}_{k}.png')
    size = size or (args.width, round(im.shape[0] * args.width / im.shape[1]))
    return cv2.resize(im, size, interpolation=cv2.INTER_AREA)

def feats(im): return ext.extract(numpy_image_to_torch(im[..., ::-1].copy()).to(DEV), resize=640)  # ponytail: 640 px is enough for a homography; raise on GPU

def homography(f_ref, f_r):
    """Render -> reference homography from ALIKED+LightGlue matches, MAGSAC++ (our SfM front-end)."""
    m = rbd(mat({'image0': f_ref, 'image1': f_r}))['matches'].cpu().numpy()
    if len(m) < 12: return None, len(m)
    p_ref, p_r = rbd(f_ref)['keypoints'].cpu().numpy()[m[:, 0]], rbd(f_r)['keypoints'].cpu().numpy()[m[:, 1]]
    H, inl = cv2.findHomography(p_r, p_ref, cv2.USAC_MAGSAC, 3.0)
    return (H if H is not None and inl.sum() >= 12 else None), int(inl.sum()) if inl is not None else 0

def psnr(a, b, m): return 10 * np.log10(255 ** 2 / max(((a[m].astype(np.float64) - b[m]) ** 2).mean(), 1e-8))
def ssim(a, b, m):
    _, S = structural_similarity(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY),
                                 full=True, data_range=255)
    return float(S[m].mean())

# %%
meta = json.load(open(f'{args.root}/scores.json'))
if args.limit: meta = meta[::max(1, len(meta) // args.limit)][:args.limit]   # even subsample across scenes
rows = pd.read_csv(CSV).to_dict('records') if os.path.exists(CSV) else []
done = {r['index'] for r in rows}; t0 = time.time()
for n, e in enumerate(meta):
    if e['index'] in done: continue
    ref = load(e['index'], 2); r1, r3, gt = (load(e['index'], k, ref.shape[1::-1]) for k in (1, 3, 4))  # sizes can differ by 1 px
    full = np.ones(ref.shape[:2], bool); h, w = ref.shape[:2]
    fref = feats(ref); warped, masks, info = {}, [], {}
    for name, r in (('r1', r1), ('r3', r3)):
        H, ninl = homography(fref, feats(r)); info[f'{name}_inliers'] = ninl
        if H is None: warped[name] = r; masks.append(full)            # alignment failed -> naive comparison
        else:
            warped[name] = cv2.warpPerspective(r, H, (w, h))
            masks.append(cv2.warpPerspective(np.ones(r.shape[:2], np.uint8), H, (w, h)) > 0)
        info[f'{name}_aligned'] = H is not None
    common = masks[0] & masks[1]                                      # judge both renders on the same pixels
    if common.mean() < 0.2: common = full
    row = dict(index=e['index'], scene=e['scene'], score=e['score'], overlap=float(common.mean()), **info)
    for name, r in (('r1', r1), ('r3', r3)):
        row[f'psnr_naive_{name}'], row[f'ssim_naive_{name}'] = psnr(r, ref, full), ssim(r, ref, full)
        row[f'psnr_aligned_{name}'] = psnr(warped[name], ref, common)
        row[f'ssim_aligned_{name}'] = ssim(warped[name], ref, common)
        row[f'psnr_oracle_{name}'], row[f'ssim_oracle_{name}'] = psnr(r, gt, full), ssim(r, gt, full)
    row['ref_vs_gt_psnr'] = psnr(ref, gt, full)                      # sanity: _2 is a different viewpoint than _4
    rows.append(row)
    if len(rows) % 20 == 0:
        pd.DataFrame(rows).to_csv(CSV, index=False)
        print(f'{len(rows)}/{len(meta)}  {(time.time() - t0) / max(1, n + 1 - len(done)):.1f}s/triplet', flush=True)
df = pd.DataFrame(rows); df.to_csv(CSV, index=False)

# %%
# Which render the label refers to is not stated in the files: decide the orientation (one bit, for all triplets)
# from the aligned oracle, then apply the same orientation to every metric.
pref = lambda m: df[f'{m}_r3'] > df[f'{m}_r1']                        # True = metric prefers render _3
lab = df.score == 1
flip = (pref('psnr_oracle') == lab).mean() < 0.5
lab = ~lab if flip else lab
METRICS = [('PSNR', 'psnr'), ('SSIM', 'ssim')]
summary = []
for disp, m in METRICS:
    for mode, desc in (('naive', 'non-aligned ref, naive'), ('aligned', 'non-aligned ref, ALIKED+LG+MAGSAC aligned (ours)'),
                       ('oracle', 'aligned ref (oracle)')):
        summary.append(dict(metric=disp, mode=mode, desc=desc, agreement=100 * (pref(f'{m}_{mode}') == lab).mean()))
S = pd.DataFrame(summary); S.to_csv(f'{args.out}/nvs_iqa_summary.csv', index=False)
per_scene = pd.DataFrame({f'{d}_{mo}': (pref(f'{m}_{mo}') == lab).groupby(df.scene).mean() * 100
                          for d, m in METRICS for mo in ('naive', 'aligned', 'oracle')}).round(1)
per_scene.to_csv(f'{args.out}/nvs_iqa_per_scene.csv')
print(f'\n{len(df)} triplets | label orientation flipped: {flip} | alignment success: '
      f'{100 * df[["r1_aligned", "r3_aligned"]].all(axis=1).mean():.1f}% | mean overlap {100 * df.overlap.mean():.1f}%')
print(f'sanity: PSNR(ref,_4) {df.ref_vs_gt_psnr.mean():.2f} dB vs PSNR(render,_4) {df[["psnr_oracle_r1","psnr_oracle_r3"]].mean().mean():.2f} dB')
print(S.round(1).to_string(index=False)); print(per_scene.to_string())
print('\n% ---- LaTeX rows (Table: NVS-NAR-IQA) ----')
for disp, _ in METRICS:
    s = S[S.metric == disp].set_index('mode').agreement
    print(f'{disp} & {s.naive:.1f} & {s.aligned:.1f} & {s.oracle:.1f} \\\\')

# %%
# Figures (same dark pastel theme as notebook 02): agreement bars + one alignment example.
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BG, PANEL, GRIDC, TEXT, MUTED = '#171923', '#1f2230', '#343850', '#e8eaf2', '#9aa0b8'
C = {'naive': '#f6a6c1', 'aligned': '#9de3c4', 'oracle': '#b8bccc'}
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': PANEL, 'savefig.facecolor': BG, 'axes.edgecolor': GRIDC,
                     'text.color': TEXT, 'axes.labelcolor': TEXT, 'xtick.color': MUTED, 'ytick.color': TEXT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10, 'axes.titleweight': 'bold'})
fig, ax = plt.subplots(figsize=(7, 3.6)); x = np.arange(len(METRICS)); wdt = 0.26
for k, mode in enumerate(['naive', 'aligned', 'oracle']):
    v = [S[(S.metric == d) & (S['mode'] == mode)].agreement.iloc[0] for d, _ in METRICS]
    ax.bar(x + (k - 1) * wdt, v, wdt * 0.92, color=C[mode], zorder=3,
           label={'naive': 'non-aligned ref, naive', 'aligned': 'non-aligned ref, aligned (ours)', 'oracle': 'aligned ref (oracle)'}[mode])
    for xi, vi in zip(x + (k - 1) * wdt, v): ax.text(xi, vi + 1, f'{vi:.1f}', ha='center', fontsize=8, color=MUTED)
ax.axhline(50, color=MUTED, ls=':', lw=1); ax.text(x[-1] + 0.45, 51, 'chance', color=MUTED, fontsize=8, ha='right')
ax.set_xticks(x, [d for d, _ in METRICS]); ax.set_ylim(0, 100); ax.set_ylabel('Agreement with experts (%)', color=MUTED)
ax.grid(axis='y', color=GRIDC, ls='--', lw=0.6); ax.set_axisbelow(True)
lg = ax.legend(fontsize=8, loc='upper left', frameon=True); lg.get_frame().set_facecolor(BG); lg.get_frame().set_edgecolor(GRIDC)
ax.set_title(f'NVS-NAR-IQA, {len(df)} triplets', loc='left')
fig.tight_layout(); fig.savefig(f'{args.out}/nvs_iqa_agreement.png', dpi=200); plt.close(fig)

# example: a triplet where alignment fixes the naive decision (PSNR), else the first triplet
ok = (pref('psnr_aligned') == lab) & (pref('psnr_naive') != lab)
e = df[ok].iloc[0] if ok.any() else df.iloc[0]
ref = load(e['index'], 2); r1, r3, gt = (load(e['index'], k, ref.shape[1::-1]) for k in (1, 3, 4))
H, _ = homography(feats(ref), feats(r1)); h, w = ref.shape[:2]
wr = cv2.warpPerspective(r1, H, (w, h)) if H is not None else r1
mask = cv2.warpPerspective(np.ones(r1.shape[:2], np.uint8), H, (w, h)) > 0 if H is not None else np.ones((h, w), bool)
blend_raw = cv2.addWeighted(ref, 0.5, r1, 0.5, 0); blend_al = cv2.addWeighted(ref, 0.5, wr, 0.5, 0); blend_al[~mask] //= 3
panels = [(r1, 'render'), (ref, 'non-aligned reference'), (blend_raw, 'overlay, naive'), (blend_al, 'overlay, aligned (ours)')]
fig, axs = plt.subplots(1, 4, figsize=(12, 6.6))
for ax, (im, t) in zip(axs, panels):
    ax.imshow(im[..., ::-1]); ax.set_title(t, fontsize=10, loc='left'); ax.axis('off')
fig.suptitle(f'Triplet {int(e["index"])} ({e.scene}): PSNR vs reference {e.psnr_naive_r1:.1f} dB naive, '
             f'{e.psnr_aligned_r1:.1f} dB aligned', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{args.out}/nvs_iqa_example.png', dpi=170); plt.close(fig)
print('figures saved to', args.out)

# %%
# Why naive PSNR is below chance: does it prefer the blurrier render (lower Laplacian variance)?
def sharpness(idx, k):
    im = cv2.imread(f'{args.root}/nvs_iqa/{idx}_{k}.png', 0)
    return cv2.Laplacian(cv2.resize(im, (args.width, round(im.shape[0] * args.width / im.shape[1]))), cv2.CV_64F).var()
blur3 = pd.Series([sharpness(i, 3) < sharpness(i, 1) for i in df['index']], index=df.index)   # True = _3 is blurrier
lines = [f'{name}: prefers the blurrier render in {100 * (p == blur3).mean():.1f}% of triplets'
         for name, p in [('naive PSNR', pref('psnr_naive')), ('aligned PSNR (ours)', pref('psnr_aligned')),
                         ('oracle PSNR', pref('psnr_oracle')), ('expert annotators', lab)]]
open(f'{args.out}/nvs_iqa_blur_bias.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
