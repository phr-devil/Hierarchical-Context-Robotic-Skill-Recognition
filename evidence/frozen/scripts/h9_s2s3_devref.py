# -*- coding: utf-8 -*-
"""H9 次要验证 S2/S3 的 **DEV 参照值**（只读、零训练、不碰 SEALED）。

目的：把 S2/S3 的定义与阈值所需的参照值，用**与封存侧完全相同的函数**
（`h9_common.s2_stats` / `h9_common.s3_stats`）在 DEV 上算出来并落盘，
从而保证封存侧不是"另写一套口径"，也保证阈值在看封存数据之前就已锁定。

S2：原生 low-level 段在 5 Hz 网格中的覆盖率（只用标签侧）。
S3：Release 长段的段级 IoU@0.5 匹配率与 Release→Grasp 混淆（用 SF 参考臂，
    与 R11-A7 的 0.2804 同源；SF 臂确定性，不涉及种子）。

输出：results/h9_s2s3_devref.json
"""
import os, sys, json, pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H
sys.path.insert(0, os.path.join(H.ROOT, "dev_revalidation_v1"))
import dev_common as DC


def sf_replay():
    """SF-LR τ=0.5 + lag3 的 17 折重放 → 全局帧预测（与 R11-A3/A7 同一管线）。"""
    G = np.load(os.path.join(H.ROOT, "_crps_full_grid.npz"), allow_pickle=True)
    gep = np.array([str(x) for x in G["grid_ep"]]); gt = G["grid_t"].astype(float)
    glab = G["grid_label"].astype(int); is_bg = G["is_bg"].astype(bool)
    classes = [str(x) for x in G["classes"]]; K = len(classes); n = len(glab)
    OBJ = np.load(os.path.join(H.ROOT, "_crps_objects.npz"), allow_pickle=True)["obj_label"].astype(str)
    meta = json.load(open(os.path.join(H.ROOT, "_crps_objects.json")))
    folds = pickle.load(open(os.path.join(H.ROOT, "dev_revalidation_v1/cache/folds.pkl"), "rb"))
    an = [str(x) for x in G["act_names"]]; ai = {c: i for i, c in enumerate(an)}
    D = dict(gep=gep, gt=gt, glab=glab, is_bg=is_bg, obj_label=OBJ,
             act_lab=np.array([ai.get(str(a), -1) for a in G["grid_pact"]], np.int64),
             obj_episodes={o: set(meta["object_episodes"][o]) for o in folds},
             epi_sorted={k: idx for k, idx in DC.C.seqs_by_ep(gep, gt)}, K=K)
    pred = np.full(n, -1, np.int64)
    f1 = []
    for fi, (o, v) in enumerate(folds.items()):
        Z = np.load(os.path.join(H.ROOT, "dev_revalidation_v1/cache/sf_fold%02d.npz" % fi))
        te = Z["test_frames"]; em = Z["sf"].astype(np.float64)
        ctx = DC.fold_context(D, o)
        prior = np.bincount(glab[ctx["tr"]], minlength=K).astype(np.float64); prior /= prior.sum()
        q = em * (prior[None, :] ** 0.5); q /= np.maximum(q.sum(1, keepdims=True), 1e-300)
        E = np.zeros((n, K)); E[te] = q
        p = DC.decode_eps(E, ctx["epseq"], ctx["A_o"], "lag3")
        # 只取**本折目标对象**的帧：一折的 te 覆盖该对象全部 Episode 的所有帧，
        # 若整块写回，会把同 Episode 内其它对象的帧覆盖成"错折"的预测。
        sel = te[OBJ[te] == o]
        pred[sel] = p[sel]
        r, _ = DC.eval_runs(p, ctx["runs"], glab, gt, K)
        f1.append(r["seg_f1"])
    print("SF replay segF1 fold mean = %.4f (target 0.7027)" % float(np.mean(f1)), flush=True)
    return gep, gt, glab, is_bg, OBJ, classes, pred, float(np.mean(f1))


def main():
    gep, gt, glab, is_bg, OBJ, classes, pred, sf_f1 = sf_replay()

    S = np.load(os.path.join(H.ROOT, "dev_timealign_v1/results/segs.npz"), allow_pickle=True)
    segs = list(zip([str(x) for x in S["ep"]], [str(x) for x in S["text"]],
                    S["start"].astype(float), S["end"].astype(float)))
    print("native segments=%d" % len(segs), flush=True)

    s2 = H.s2_stats(segs, gep, gt, glab, classes)
    s3 = H.s3_stats(pred, gep, gt, is_bg, glab, OBJ, classes)
    # 全类 pooled 的 S3（只为对照，不判定）
    out = dict(note="DEV 参照值；与封存侧使用同一函数（h9_common.s2_stats / s3_stats）",
               sf_arm_seg_f1=sf_f1, n_native_segments=len(segs),
               s2=s2, s3=s3)
    os.makedirs(H.RES, exist_ok=True)
    p = os.path.join(H.RES, "h9_s2s3_devref.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n[S2] DEV pooled: n=%d  zero=%.4f  one=%.4f  le2=%.4f  undet=%.4f"
          % (s2["pooled"]["n"], s2["pooled"]["share_zero"], s2["pooled"]["share_one"],
             s2["pooled"]["share_le2"], s2["pooled"]["share_undetectable_native"]))
    print("%-9s %6s %7s %7s %8s %8s" % ("class", "n", "zero", "one", "le2", "undet"))
    for c in classes:
        b = s2["per_class"][c]
        if b["n"] == 0:
            continue
        print("%-9s %6d %7.3f %7.3f %8.3f %8.3f"
              % (c, b["n"], b["share_zero"], b["share_one"], b["share_le2"],
                 b["share_undetectable_native"]))
    print("\n[S3] Release buckets:", json.dumps(s3["buckets"], ensure_ascii=False))
    print("[S3] long>=6:", json.dumps(s3["long_ge6"], ensure_ascii=False))
    print("[S3] long>=9:", json.dumps(s3["long_ge9"], ensure_ascii=False))
    print("->", p)


if __name__ == "__main__":
    main()
