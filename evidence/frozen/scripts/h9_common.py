# -*- coding: utf-8 -*-
"""H9 公共层：网格构建、序列/片段、评价、训练与探针、授权门禁。

设计约束（见 SPEC.md §2）：
- 与 `_crps_probs.py` / `_crps_full_grid.py` **逐字等价**的帧构造与特征抽取；
  二者只读、冻结，本文件是它们的"参数化端口"，不修改原脚本。
- 类别表、动作表一律取自冻结网格 `_crps_full_grid.npz`，禁止在封存数据上重新排序/推断类别。
- 训练/推理/打分三段严格分离：预测先落盘并记哈希，再读标签打分。
"""
import os, json, hashlib, h5py
import numpy as np

ROOT = "D:/workbuddy-work/19"
DATA = os.path.join(ROOT, "REASSEMBLE/data/data")
H9 = os.path.join(ROOT, "dev_h9_v1")
RES = os.path.join(H9, "results")

# ---- 与 _crps_probs.py / _crps_full_grid.py 完全一致的常量 ----
W, STRIDE, SEED = 0.4, 0.2, 0
HIST = 15                       # GRU 因果历史窗口（帧）
P_CH = ["joint_positions", "joint_velocities", "gripper_positions",
        "gripper_velocities", "gripper_efforts"]
F_CH = ["measured_force", "measured_torque"]
PDIMS = [7, 7, 2, 2, 2]
FDIMS = [3, 3]
GRU_KW = dict(hidden=48, epochs=10, batch=256, lr=1e-3)
LR_KW = dict(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=0)
SEED_BASE = 20261110
SEEDS = (0, 1, 2)

SPEC_SHA = None                 # 由 SPEC.sha256 读入


def dec(v):
    return v.decode("utf-8", "replace") if isinstance(v, (bytes, np.bytes_)) else str(v)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 门禁
def gate(need_sealed):
    """未授权时脚本必须拒绝执行。need_sealed=True 的脚本还要校验 SPEC 哈希。"""
    if os.environ.get("H9_AUTHORIZED") != "1":
        raise SystemExit("BLOCKED: 需要显式授权。设置 H9_AUTHORIZED=1 后重跑（见 SPEC.md §9）。")
    sp = os.path.join(H9, "SPEC.sha256")
    if not os.path.exists(sp):
        raise SystemExit("BLOCKED: 缺少 SPEC.sha256，协议未锁定。")
    want = open(sp).read().split()[0]
    got = sha256_file(os.path.join(H9, "SPEC.md"))
    if got != want:
        raise SystemExit("BLOCKED: SPEC.md 哈希不符（%s != %s），协议在执行期间被改动。" % (got[:16], want[:16]))
    if need_sealed:
        sealed = load_split("test")
        assert len(sealed) == 37, len(sealed)
    return want


def load_split(which):
    p = os.path.join(ROOT, "REASSEMBLE/splits/%s_split1.txt" % which)
    return [l.strip() for l in open(p) if l.strip()]


def frozen_classes():
    G = np.load(os.path.join(ROOT, "_crps_full_grid.npz"), allow_pickle=True)
    return [str(x) for x in G["classes"]], [str(x) for x in G["act_names"]]


# ---------------------------------------------------------------- 帧/网格
def _cpad(X):
    C = np.zeros((X.shape[0] + 1, X.shape[1]), dtype=np.float64)
    C[1:] = np.cumsum(X, axis=0)
    return C


def annotated_frames(episodes, classes):
    """等价于 _crps_probs.py 的帧循环：段起点 + W 起，步长 STRIDE，短于 W 的段整段跳过。"""
    ci = {c: i for i, c in enumerate(classes)}
    out = []
    for ep in episodes:
        date = "-".join(ep.split("-")[:3])
        with h5py.File(os.path.join(DATA, ep + ".h5"), "r") as h:
            si = h["segments_info"]
            for k in si.keys():
                g = si[k]
                if "low_level" not in g:
                    continue
                pact = dec(g["text"][()]).strip().split()[0].lower()
                for j in g["low_level"].keys():
                    s = float(g["low_level"][j]["start"][()])
                    e = float(g["low_level"][j]["end"][()])
                    sk = dec(g["low_level"][j]["text"][()]).strip()
                    if e - s < W + 1e-6:
                        continue
                    if sk not in ci:
                        raise SystemExit("未知技能标签 %r（不在冻结类别表内）— 停止，不改类别表。" % sk)
                    for t in np.arange(s + W, e + 1e-9, STRIDE):
                        out.append((ep, int(k), float(t), ci[sk], pact, date))
    return out


def build_grid(episodes, classes, epk=None, verbose=True):
    """等价于 _crps_full_grid.py：标注帧 + 段间背景帧（同一 Episode 内先标注后背景）。"""
    fr = annotated_frames(episodes, classes)
    by_ep = {}
    for r in fr:
        by_ep.setdefault(r[0], []).append(r)
    gep, gt, glab, gpa, gdt, gob = [], [], [], [], [], []
    for e in sorted(by_ep):
        rows = sorted(by_ep[e], key=lambda r: r[2])
        for r in rows:
            gep.append(e); gt.append(r[2]); glab.append(r[3]); gpa.append(r[4]); gdt.append(r[5])
            gob.append(epk.get((r[0], r[1]), "UNKNOWN") if epk else "UNKNOWN")
        for k in range(1, len(rows)):
            gap = rows[k][2] - rows[k - 1][2]
            if gap > STRIDE + 1e-6:
                for tb in np.arange(rows[k - 1][2] + STRIDE, rows[k][2], STRIDE):
                    gep.append(e); gt.append(float(tb)); glab.append(-1)
                    gpa.append(rows[k - 1][4] if rows[k - 1][4] == rows[k][4] else "none")
                    gdt.append(rows[k][5]); gob.append("UNKNOWN")
    gep = np.array(gep); gt = np.array(gt, dtype=np.float64)
    glab = np.array(glab, dtype=np.int64); gpa = np.array(gpa); gdt = np.array(gdt)
    gob = np.array(gob, dtype=object)
    if verbose:
        n_bg = int((glab < 0).sum())
        print("grid frames=%d annotated=%d bg=%d (%.2f%%) eps=%d"
              % (len(gt), len(gt) - n_bg, n_bg, 100.0 * n_bg / max(len(gt), 1), len(np.unique(gep))), flush=True)
    return gep, gt, glab, gpa, gdt, gob


def features(gep, gt, verbose=True):
    """等价于 _crps_probs.py 的 SHORT(60) + FORCE(12) 抽取（因果 [t-W, t] 窗口）。"""
    n = len(gt)
    SHORT = np.zeros((n, 60)); FORCE = np.zeros((n, 12))
    sh_off, a = [], 0
    for d in PDIMS:
        sh_off.append(a); a += 3 * d
    fo_off, a = [], 0
    for d in FDIMS:
        fo_off.append(a); a += 2 * d
    idx_by_ep = {}
    for i, e in enumerate(gep):
        idx_by_ep.setdefault(e, []).append(i)
    for e, idxs in idx_by_ep.items():
        idxs = np.array(idxs); ttn = gt[idxs]
        with h5py.File(os.path.join(DATA, e + ".h5"), "r") as h:
            for ci, c in enumerate(P_CH):
                ts = h["timestamps"][c][:].astype(np.float64)
                X = h["robot_state"][c][:].astype(np.float64)
                Cc, C2 = _cpad(X), _cpad(X * X)
                lo = np.searchsorted(ts, ttn - W, "left")
                hi = np.searchsorted(ts, ttn, "right")
                nn = (hi - lo).astype(np.float64); nn[nn < 1] = 1
                mean = (Cc[hi] - Cc[lo]) / nn[:, None]
                meansq = (C2[hi] - C2[lo]) / nn[:, None]
                std = np.sqrt(np.clip(meansq - mean * mean, 0, None))
                last = X[np.clip(hi - 1, 0, len(X) - 1)]
                first = X[np.clip(lo, 0, len(X) - 1)]
                d = X.shape[1]
                SHORT[idxs, sh_off[ci]:sh_off[ci] + d] = mean
                SHORT[idxs, sh_off[ci] + d:sh_off[ci] + 2 * d] = std
                SHORT[idxs, sh_off[ci] + 2 * d:sh_off[ci] + 3 * d] = last - first
            for ci, c in enumerate(F_CH):
                ts = h["timestamps"][c][:].astype(np.float64)
                X = h["robot_state"][c][:].astype(np.float64)
                Cc, C2 = _cpad(X), _cpad(X * X)
                lo = np.searchsorted(ts, ttn - W, "left")
                hi = np.searchsorted(ts, ttn, "right")
                nn = (hi - lo).astype(np.float64); nn[nn < 1] = 1
                mean = (Cc[hi] - Cc[lo]) / nn[:, None]
                meansq = (C2[hi] - C2[lo]) / nn[:, None]
                std = np.sqrt(np.clip(meansq - mean * mean, 0, None))
                d = X.shape[1]
                FORCE[idxs, fo_off[ci]:fo_off[ci] + d] = mean
                FORCE[idxs, fo_off[ci] + d:fo_off[ci] + 2 * d] = std
    SHORT = np.nan_to_num(SHORT, nan=0.0); FORCE = np.nan_to_num(FORCE, nan=0.0)
    ALL = np.nan_to_num(np.hstack([SHORT, FORCE]), nan=0.0).astype(np.float32)
    if verbose:
        print("features ready", ALL.shape, ALL.dtype, flush=True)
    return SHORT.astype(np.float32), FORCE.astype(np.float32), ALL


def parse_object(txt):
    import re
    txt = txt.strip()
    m = re.match(r"^[A-Za-z]+\s+(.+?)\.?$", txt)
    return (m.group(1).strip() if m else txt)


def object_map(episodes):
    """(ep, 父段 k) → 对象名。等价于 _crps_objects.py 的解析；只读父段 text。"""
    out = {}
    for ep in episodes:
        with h5py.File(os.path.join(DATA, ep + ".h5"), "r") as h:
            si = h["segments_info"]
            for k in si.keys():
                g = si[k]
                if "low_level" not in g:
                    continue
                out[(ep, int(k))] = parse_object(dec(g["text"][()]))
    return out


def frame_objects(frames, epk):
    """标注帧 → 对象名；背景帧由 build_grid 统一记 UNKNOWN。"""
    return np.array([epk.get((r[0], r[1]), "UNKNOWN") for r in frames], dtype=object)


def native_segments(episodes):
    """原生 low-level 段表：(ep, text, start, end)。只读 segments_info，与 a3/x1 同源。"""
    rows = []
    for ep in episodes:
        with h5py.File(os.path.join(DATA, ep + ".h5"), "r") as h:
            si = h["segments_info"]
            for k in si.keys():
                g = si[k]
                if "low_level" not in g:
                    continue
                for j in g["low_level"].keys():
                    rows.append((ep, dec(g["low_level"][j]["text"][()]).strip(),
                                 float(g["low_level"][j]["start"][()]),
                                 float(g["low_level"][j]["end"][()])))
    return rows


def windows(ALL, per_ep_idx, hist=HIST):
    """等价于 dev_common.load_base 的 X_all：每 Episode 内因果左补零窗口。

    注意：`per_ep_idx` 必须是**已按时间排序**的帧索引（由 `ep_sequences` 给出）。
    这里绝不能再按索引值重排——网格存储顺序是"先标注、后背景"，与时间序不同。
    """
    X = np.zeros((ALL.shape[0], hist, ALL.shape[1]), dtype=np.float32)
    for e, idxs in per_ep_idx.items():
        idxs = np.asarray(idxs)
        L = len(idxs)
        for kk in range(L):
            lo = max(0, kk - hist + 1)
            sel = idxs[lo:kk + 1]
            X[idxs[kk], hist - len(sel):] = ALL[sel]
    return X


def ep_sequences(gep, gt):
    """每个 Episode 的全部网格帧按时间排序（含背景帧，与 dev_common.epi_sorted 一致）。"""
    out = {}
    for e in sorted(set(gep.tolist())):
        idx = np.where(gep == e)[0]
        out[e] = idx[np.argsort(gt[idx])]
    return out


def runs_for(gep, gt, is_bg, obj, target):
    """对象纯 run：同一 Episode 内连续的非背景、同目标对象帧。与 dev_common.obj_runs_for 同义。"""
    runs = []
    for ep in sorted(set(gep[~is_bg].tolist())):
        idx = np.where(gep == ep)[0]
        idx = idx[np.argsort(gt[idx])]
        keep = (obj[idx] == target) & (~is_bg[idx])
        i = 0
        while i < len(idx):
            if keep[i]:
                j = i
                while j < len(idx) and keep[j]:
                    j += 1
                runs.append(("%s_%d" % (ep, i), idx[i:j]))
                i = j
            else:
                i += 1
    return runs


def all_runs(gep, gt, is_bg, obj):
    """全部合法对象帧的 run（按对象拆分），用于 pooled 指标。"""
    runs = []
    for o in sorted(set(obj[~is_bg].tolist())):
        runs.extend(runs_for(gep, gt, is_bg, o))
    return runs


# ---------------------------------------------------------------- 指标
def seg_counts(gt, pr, thr=0.5):
    import sys
    sys.path.insert(0, ROOT)
    import _crps_common as C
    return C.seg_counts(np.asarray(gt).astype(np.int64), np.asarray(pr).astype(np.int64), thr)


def seg_f1_runs(pred, runs, glab):
    tp = fp = fn = 0
    for _, idxs in runs:
        a, b, c = seg_counts(glab[idxs], pred[idxs])
        tp += a; fp += b; fn += c
    return dict(tp=tp, fp=fp, fn=fn, f1=float(2 * tp / max(2 * tp + fp + fn, 1)))


def episode_f1(pred, runs_by_ep, glab):
    out = {}
    for ep, runs in runs_by_ep.items():
        out[ep] = seg_f1_runs(pred, runs, glab)["f1"]
    return out


# ------------------------------------------------- S2：原生段在 5 Hz 网格中的覆盖
def seg_grid_counts(segs, gep, gt, glab):
    """每条原生段的网格帧数 nf 与最大可达原生 IoU = 0.2·nf/时长（判定同 R11-A3）。

    segs: [(ep, text, start, end)]；帧取该 Episode 中 `glab>=0` 且
    `start-1e-6 <= t <= end+1e-6` 的网格帧。
    """
    fb = {}
    for i in np.where(glab >= 0)[0]:
        fb.setdefault(gep[i], []).append(i)
    for k in fb:
        fb[k] = np.array(sorted(fb[k], key=lambda i: float(gt[i])))
    out = []
    for ep, txt, s, e in segs:
        idx = fb.get(ep)
        if idx is None:
            out.append((txt, txt, 0, e - s, 0.0)); continue
        m = (gt[idx] >= s - 1e-6) & (gt[idx] <= e + 1e-6)
        nf = int(m.sum()); d = float(e - s)
        out.append((ep, txt, nf, d, (nf * 0.2 / d) if d > 0 else 0.0))
    return out


def s2_stats(segs, gep, gt, glab, classes):
    """S2（次要验证 2）：原生短技能段在 5 Hz 网格中的覆盖率。

    只读标签侧（段表 + 网格帧时刻），不使用任何预测，故不可能触发调参。
    """
    rows = seg_grid_counts(segs, gep, gt, glab)
    nf = np.array([r[2] for r in rows]); dur = np.array([r[3] for r in rows])
    im = np.array([r[4] for r in rows]); tx = np.array([r[1] for r in rows])

    def blk(m):
        n = int(m.sum())
        if n == 0:
            return dict(n=0)
        return dict(n=n,
                    share_zero=float((nf[m] == 0).mean()),
                    share_one=float((nf[m] == 1).mean()),
                    share_le2=float((nf[m] <= 2).mean()),
                    share_undetectable_native=float((im[m] < 0.5).mean()),
                    med_frames=float(np.median(nf[m])),
                    med_dur=float(np.median(dur[m])),
                    total_dur=float(dur[m].sum()))

    return dict(pooled=blk(np.ones(len(rows), bool)),
                per_class={c: blk(tx == c) for c in classes})


# ------------------------------------------------- S3：Release 长段与 Release→Grasp
def _rle(y):
    out, s = [], 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[s]:
            out.append((int(y[s]), s, i - 1)); s = i
    return out


def _iou_idx(gs, ge_, ps, pe):
    inter = max(0, min(ge_, pe) - max(gs, ps) + 1)
    union = (ge_ - gs + 1) + (pe - ps + 1) - inter
    return inter / union if union > 0 else 0.0


def s3_stats(pred, gep, gt, is_bg, glab, obj, classes,
             target="Release", conf="Grasp", buckets=((1, 1), (2, 2), (3, 5), (6, 10 ** 9))):
    """S3（次要验证 3）：Release 长段的段级匹配率与 Release→{conf} 混淆。

    单元与 R11-A7 完全一致：**对象纯 run 内**的 GT 同类连续段（帧索引 RLE），
    与同类预测段的 IoU@0.5 匹配（一对一，先到先得）。
    `long_share_pred_conf`：长度 ≥6（及 ≥9）的 target 段内，被预测为 conf 的帧占比。
    """
    ti, ci = classes.index(target), classes.index(conf)
    stat = {b: [0, 0] for b in buckets}          # [n, tp]
    long = {}
    for lo, hi in ((6, 10 ** 9), (9, 10 ** 9)):
        long[lo] = dict(n_runs=0, n_frames=0, n_pred_conf=0, n_pred_target=0)
    # 只枚举真实对象："action" 是伪对象（帧级伪标记），不进评价分母，也不进 S3。
    objs = [o for o in sorted(set(obj[~is_bg].tolist())) if o not in ("action", "UNKNOWN")]
    for o in objs:
        for _, idxs in runs_for(gep, gt, is_bg, obj, o):
            g = glab[idxs].astype(int); p = pred[idxs].astype(int)
            gr = _rle(g); pr = _rle(p)
            grc = [x for x in gr if x[0] == ti]; prc = [x for x in pr if x[0] == ti]
            used = [False] * len(prc)
            for (_, gs, ge_) in grc:
                L = ge_ - gs + 1
                best, biou = -1, 0.0
                for pi, (_, ps, pe) in enumerate(prc):
                    if used[pi]:
                        continue
                    u = _iou_idx(gs, ge_, ps, pe)
                    if u > biou:
                        biou, best = u, pi
                hit = bool(best >= 0 and biou >= 0.5)
                if hit:
                    used[best] = True
                for lo, hi in buckets:
                    if lo <= L <= hi:
                        stat[(lo, hi)][0] += 1; stat[(lo, hi)][1] += int(hit)
                for lo in (6, 9):
                    if L >= lo:
                        seg = p[gs:ge_ + 1]
                        long[lo]["n_runs"] += 1
                        long[lo]["n_frames"] += int(L)
                        long[lo]["n_pred_conf"] += int((seg == ci).sum())
                        long[lo]["n_pred_target"] += int((seg == ti).sum())
    out = dict(target=target, confusion=conf,
               buckets={"%d-%d" % b: dict(n=v[0], match=float(v[1] / v[0]) if v[0] else None)
                        for b, v in stat.items()})
    for lo in (6, 9):
        d = long[lo]
        out["long_ge%d" % lo] = dict(
            n_runs=d["n_runs"], n_frames=d["n_frames"],
            share_pred_conf=float(d["n_pred_conf"] / d["n_frames"]) if d["n_frames"] else None,
            share_pred_target=float(d["n_pred_target"] / d["n_frames"]) if d["n_frames"] else None)
    return out


# ---------------------------------------------------------------- 模型
def _cw(y, nclass):
    cnt = np.bincount(y, minlength=nclass).astype(np.float64)
    return len(y) / (nclass * np.maximum(cnt, 1))


def _prior_correct(p, w):
    q = p / w[None, :]
    s = q.sum(1, keepdims=True); s[s <= 0] = 1.0
    return q / s


def trans_from(glab, seqs, K, alpha=1.0):
    Amat = np.full((K, K), alpha)
    for _, idxs in seqs:
        yy = glab[idxs]
        for a_, b_ in zip(yy[:-1], yy[1:]):
            Amat[int(a_), int(b_)] += 1
    s = Amat.sum(1, keepdims=True); s[s <= 0] = 1.0
    return Amat / s


def set_seed(s):
    import random, torch
    random.seed(s); np.random.seed(s % (2 ** 32 - 1)); torch.manual_seed(s)


def train_skill(X_all, tr, y, K, seed):
    """与 run_r3.train_skill(model='skill') 逐项一致：GRU(72→48)+Linear(48→9)，10ep/b256/Adam1e-3/逆类频 CE。"""
    import torch, torch.nn as nn
    set_seed(seed)

    class GRUSkill(nn.Module):
        def __init__(self, inp, hidden, nskill):
            super().__init__()
            self.gru = nn.GRU(inp, hidden, num_layers=1, batch_first=True)
            self.head = nn.Linear(hidden, nskill)
        def forward(self, x):
            o, _ = self.gru(x)
            return self.head(o[:, -1])
        def encode(self, x):
            o, _ = self.gru(x)
            return o[:, -1]
    mdl = GRUSkill(X_all.shape[2], GRU_KW["hidden"], K)
    X = torch.tensor(np.asarray(X_all[tr])).float()
    ys = torch.tensor(y[tr]).long()
    w = torch.tensor(_cw(y[tr], K), dtype=torch.float32)
    lf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(mdl.parameters(), lr=GRU_KW["lr"])
    mdl.train(); steps = 0
    for _ in range(GRU_KW["epochs"]):
        order = torch.randperm(len(X))
        for s in range(0, len(X), GRU_KW["batch"]):
            bi = order[s:s + GRU_KW["batch"]]
            opt.zero_grad()
            loss = lf(mdl(X[bi]), ys[bi])
            loss.backward(); opt.step(); steps += 1
    mdl.eval()
    return mdl, steps


def predict_softmax(mdl, X_all, idx, chunk=4000):
    import torch
    out = []
    for s in range(0, len(idx), chunk):
        xb = torch.tensor(np.asarray(X_all[idx[s:s + chunk]])).float()
        out.append(torch.softmax(mdl(xb), 1).detach().numpy())
    return np.vstack(out).astype(np.float32)


def encode(mdl, X_all, idx, chunk=12000):
    import torch
    out = []
    for s in range(0, len(idx), chunk):
        xb = torch.tensor(np.asarray(X_all[idx[s:s + chunk]])).float()
        out.append(mdl.encode(xb).detach().numpy())
    return np.vstack(out).astype(np.float32)


def lr_fit(Xtr, ytr, **kw):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    p = dict(LR_KW); p.update(kw)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(**p).fit(sc.transform(Xtr), ytr)
    return sc, clf


def lr_apply(model, Xte, K):
    sc, clf = model
    pr = clf.predict_proba(sc.transform(Xte))
    full = np.zeros((len(Xte), K))
    for ci, c_ in enumerate(clf.classes_):
        full[:, int(c_)] = pr[:, ci]
    return full


def lr_fit_predict(Xtr, ytr, Xte, K, **kw):
    return lr_apply(lr_fit(Xtr, ytr, **kw), Xte, K)


def decode(E, epseq, A_o, lag=3):
    import sys
    sys.path.insert(0, ROOT)
    import _crps_common as C
    pred = np.zeros(E.shape[0], dtype=int)
    for _, idxs in epseq:
        C.viterbi_lag(E, A_o, [idxs], pred, lag)
    return pred


def freeze(path, arrays):
    np.savez_compressed(path, **arrays)
    return dict(file=os.path.relpath(path, ROOT), sha256=sha256_file(path),
                bytes=os.path.getsize(path))


def params_hash(obj):
    """结构哈希：把 module 参数（或 (scaler, clf) 元组）序列化后取 sha256 前 16 位。

    用于**配对核验**（步骤 3）：三个种子的编码器必须互不相同，且每个种子的
    A 头 / P 头必须与同种子的编码器同源。只是指纹，不参与任何计算。
    """
    h = hashlib.sha256()
    items = []
    if isinstance(obj, (tuple, list)):
        for o in obj:
            items.extend(_flatten_params(o))
    else:
        items.extend(_flatten_params(obj))
    for name, arr in items:
        h.update(name.encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()[:16]


def _flatten_params(o):
    out = []
    if hasattr(o, "state_dict"):
        for k, v in o.state_dict().items():
            out.append((k, v.detach().cpu().numpy()))
        return out
    for k in ("coef_", "intercept_", "classes_", "mean_", "scale_", "var_"):
        if hasattr(o, k):
            out.append((k, np.asarray(getattr(o, k))))
    return out
