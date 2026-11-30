# -*- coding: utf-8 -*-
"""H9 步骤 2：全 DEV 单模型训练（A 臂）+ 冻结编码器上的线性探针（P 臂），
对封存网格做一次推理并**冻结预测**。本步骤不读封存标签、不算任何分数。

用法：python h9_step2_train_predict.py --seed 0
输出：results/pred_seed{K}.npz  +  results/h9_step2_seed{K}.json（含哈希）
"""
import os, sys, json, argparse, time, hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H

sys.path.insert(0, os.path.join(H.ROOT, "dev_revalidation_v1"))
import dev_common as DC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=list(H.SEEDS))
    a = ap.parse_args()
    spec = H.gate(need_sealed=True)
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

    D = DC.load_base(build_x=True)          # 复用缓存 X_all.npy（DEV），不重建
    K = D["K"]
    trA = np.where((~D["is_bg"]) & (D["act_lab"] >= 0))[0]
    print("DEV train rows=%d  K=%d  seed=%d" % (len(trA), K, a.seed), flush=True)

    fs = H.SEED_BASE + 1000 * a.seed + 17   # 预注册：全 dev 模型使用第 17 号折种子位
    t0 = time.time()
    mdl, steps = H.train_skill(D["X_all"], trA, D["glab"], K, fs + 1)
    print("A trained steps=%d %.0fs" % (steps, time.time() - t0), flush=True)

    # ---- 探针：冻结编码器 + 48 维 h 的 LR（与 S4 probe_noctx 逐项一致）----
    t1 = time.time()
    h_tr = H.encode(mdl, D["X_all"], trA)
    probe = H.lr_fit(h_tr, D["glab"][trA])
    del h_tr
    print("probe fitted %.0fs" % (time.time() - t1), flush=True)

    # ---- 配对指纹（只作核验，不参与计算）----
    # 严格一一配对：E_s（编码器）→ A_s（softmax 头，与 E_s 联合训练）
    #                     └→ P_s（在 **同一个 E_s** 的 h 上拟合的探针）
    # 三个种子 = 三组独立三元组；步骤 3 会断言三组互不相同、且不得跨组混用。
    pair = dict(seed=a.seed,
                encoder=H.params_hash(mdl.gru),
                readout_softmax=H.params_hash(mdl.head),
                readout_probe=H.params_hash(probe),
                train_rows_sha=hashlib.sha256(np.asarray(trA, np.int64).tobytes()).hexdigest()[:16],
                n_rows_head=int(len(trA)), n_rows_probe=int(len(trA)),
                probe_fit_on="h of the same mdl object (in-sample, same rows as the head)")
    assert pair["n_rows_head"] == pair["n_rows_probe"]

    # ---- 封存网格：只用特征文件 ----
    F = np.load(os.path.join(H.RES, "sealed_features.npz"), allow_pickle=True)
    sep, st, SALL = np.array([str(x) for x in F["ep"]]), F["t"].astype(float), F["ALL"]
    print("sealed frames=%d eps=%d" % (len(st), len(np.unique(sep))), flush=True)
    Xs = H.windows(SALL, H.ep_sequences(sep, st))
    del SALL

    prA = H.predict_softmax(mdl, Xs, np.arange(len(st)))
    h_te = H.encode(mdl, Xs, np.arange(len(st)))
    prP = H.lr_apply(probe, h_te, K)

    # ---- 参考臂 SF（72 维单帧 LR，确定性，不参与判定）：用于封存绝对值锚定 ----
    prS = H.lr_fit_predict(D["ALL"][trA], D["glab"][trA], Xs[:, -1, :], K)

    # ---- 后处理：同一 cw（DEV 非背景）、同一 A_o（DEV 全部序列）、同一 lag-3 解码 ----
    cw = DC.cw_from(D["glab"][~D["is_bg"]], K)
    seqs_dev = [(k, v) for k, v in D["epi_sorted"].items()]
    A_o = DC.trans_from_seqs(D, seqs_dev)
    epseq = list(H.ep_sequences(sep, st).items())

    E_A = DC.prior_correct(prA.astype(np.float64), cw)
    E_P = DC.prior_correct(prP.astype(np.float64), cw)
    E_S = DC.prior_correct(prS.astype(np.float64), cw)
    pred_A = H.decode(E_A, epseq, A_o)
    pred_P = H.decode(E_P, epseq, A_o)
    pred_S = H.decode(E_S, epseq, A_o)

    out = os.path.join(H.RES, "pred_seed%d.npz" % a.seed)
    info = H.freeze(out, dict(ep=sep, t=st,
                              pred_A=pred_A, pred_P=pred_P, pred_S=pred_S,
                              prA=prA.astype(np.float32), prP=prP.astype(np.float32),
                              prS=prS.astype(np.float32)))
    info.update(seed=a.seed, fold_seed=fs, steps=int(steps), n_train=int(len(trA)),
                n_frames=int(len(st)), spec_sha256=spec, pair=pair,
                cw=[float(x) for x in cw], A_o=A_o.tolist(),
                wall_s=round(time.time() - t0, 1))
    json.dump(info, open(os.path.join(H.RES, "h9_step2_seed%d.json" % a.seed), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    print("frozen ->", info["file"], info["sha256"][:16], "wall %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
