# -*- coding: utf-8 -*-
"""H9 步骤 0（预飞）：端口自检 —— 用 h9_common 在 **DEV** 的 3 个 Episode 上重建网格，
与冻结 `_crps_full_grid.npz` 逐帧比对。不训练、不读 SEALED。

通过条件（全部必须）：
  A. 标注帧数、时间、标签完全一致（时间 |Δ| ≤ 1e-9）
  B. 背景帧数、时间完全一致
  C. ALL(72) 特征 allclose(atol=2e-5, rtol=0)  —— float32 存储的舍入上限
  D. 对象名与冻结 `_crps_objects.npz` 在该 Episode 上一致
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H

OUT = os.path.join(H.RES, "h9_step0_selftest.json")


def pick_episodes(k=3):
    tr = H.load_split("train")
    sizes = [(os.path.getsize(os.path.join(H.DATA, e + ".h5")), e) for e in tr]
    sizes.sort()
    return [sizes[0][1], sizes[len(sizes) // 2][1], sizes[-1][1]]


def main():
    classes, acts = H.frozen_classes()
    G = np.load(os.path.join(H.ROOT, "_crps_full_grid.npz"), allow_pickle=True)
    OBJ = np.load(os.path.join(H.ROOT, "_crps_objects.npz"), allow_pickle=True)["obj_label"].astype(str)
    gep0, gt0, glab0, isbg0, ALL0 = G["grid_ep"], G["grid_t"], G["grid_label"].astype(int), G["is_bg"].astype(bool), G["ALL"]

    full = "--full" in sys.argv
    eps = H.load_split("train") if full else pick_episodes(3)
    print("self-test episodes: %d (%s)" % (len(eps), "ALL DEV" if full else "3"), flush=True)
    epk = H.object_map(eps)
    gep, gt, glab, gpa, gdt, gob = H.build_grid(eps, classes, epk=epk)
    SH, FO, ALL = H.features(gep, gt)

    rep = dict(episodes=eps, per_episode={}, ok=True)
    for e in eps:
        m0 = gep0 == e
        m1 = gep == e
        a0 = m0 & (~isbg0); a1 = m1 & (glab >= 0)
        # 标注帧：按时间排序后比对
        t0 = np.sort(gt0[a0]); t1 = np.sort(gt[a1])
        # 标签需与时间配对比较
        i0 = np.where(a0)[0]; i0 = i0[np.argsort(gt0[i0])]
        i1 = np.where(a1)[0]; i1 = i1[np.argsort(gt[i1])]
        lab_ok = bool(len(i0) == len(i1) and np.array_equal(glab0[i0], glab[i1]))
        t_ok = bool(len(t0) == len(t1) and np.max(np.abs(t0 - t1)) <= 1e-9) if len(t0) else True
        b0 = m0 & isbg0; b1 = m1 & (glab < 0)
        tb0 = np.sort(gt0[b0]); tb1 = np.sort(gt[b1])
        b_ok = bool(len(tb0) == len(tb1) and (len(tb0) == 0 or np.max(np.abs(tb0 - tb1)) <= 1e-9))
        # 特征：按时间对齐
        f_ok = None; fmax = None
        if len(i0) == len(i1) and t_ok:
            d = np.abs(ALL0[i0].astype(np.float64) - ALL[i1].astype(np.float64))
            fmax = float(d.max()); f_ok = bool(fmax <= 2e-5)
        # 对象
        o0 = set(OBJ[m0 & (~isbg0)].tolist()); o1 = set(gob[a1].tolist())
        o_ok = bool(o0 == o1)
        ep_ok = all([lab_ok, t_ok, b_ok, bool(f_ok), o_ok])
        rep["per_episode"][e] = dict(n_annot_frozen=int(a0.sum()), n_annot_port=int(a1.sum()),
                                     n_bg_frozen=int(b0.sum()), n_bg_port=int(b1.sum()),
                                     labels_equal=lab_ok, times_equal=t_ok, bg_equal=b_ok,
                                     feat_max_abs=round(fmax, 9) if fmax is not None else None,
                                     feat_ok=f_ok, obj_frozen=sorted(o0), obj_port=sorted(o1),
                                     obj_equal=o_ok, ok=ep_ok)
        rep["ok"] = rep["ok"] and ep_ok
        print("%s  annot %d/%d  bg %d/%d  lab=%s t=%s bg=%s feat=%s(max %.2e) obj=%s"
              % (e, a1.sum(), a0.sum(), b1.sum(), b0.sum(), lab_ok, t_ok, b_ok, f_ok,
                 (fmax or 0.0), o_ok), flush=True)

    os.makedirs(H.RES, exist_ok=True)
    json.dump(rep, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SELFTEST", "PASS" if rep["ok"] else "FAIL", "->", OUT)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
