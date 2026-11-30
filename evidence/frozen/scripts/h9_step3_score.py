# -*- coding: utf-8 -*-
"""H9 步骤 3：读取**已冻结**的预测与封存标签，计算端点指标。不训练、不改预测。

端点聚合（与 DEV 的 S4 `ep_f1` 完全同构）：
  单元 = (Episode, 对象) 的 segF1（run = 该 Episode 内连续、非背景、同对象帧）
  Episode 值 = 该 Episode 内**各对象单元的算术平均**（与 DEV 每折只含目标对象的做法一致）
  配对差 Δ_e = mean_seed(P_e) − mean_seed(A_e)

先校验 pred_seed*.npz 的 sha256 与步骤 2 记录一致；不一致即中止（预测被改动）。
输出：results/h9_scores.json
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H


def main():
    spec = H.gate(need_sealed=True)
    classes, _ = H.frozen_classes()
    K = len(classes)

    L = np.load(os.path.join(H.RES, "sealed_labels.npz"), allow_pickle=True)
    gep = np.array([str(x) for x in L["ep"]]); gt = L["t"].astype(float)
    glab = L["label"].astype(np.int64); is_bg = L["is_bg"].astype(bool); obj = L["obj"].astype(str)

    keep = (~is_bg) & (obj != "action")
    print("eval frames=%d  bg=%d  artifact=%d" % (keep.sum(), is_bg.sum(),
                                                  int(((~is_bg) & (obj == "action")).sum())), flush=True)

    # (episode, object) 单元 → 该单元的 run 列表
    cells = {}
    all_runs = []
    for o in sorted(set(obj[keep].tolist())):
        for key, idxs in H.runs_for(gep, gt, is_bg, obj, o):
            ep = key.split("_")[0]
            cells.setdefault((ep, o), []).append((key, idxs))
            all_runs.append((key, idxs))
    eps = sorted(set(e for e, _ in cells))
    print("cells=%d  episodes=%d  runs=%d  objs/episode mean=%.1f"
          % (len(cells), len(eps), len(all_runs), len(cells) / max(len(eps), 1)), flush=True)

    per_seed, preds = {}, {}
    for s in H.SEEDS:
        p = os.path.join(H.RES, "pred_seed%d.npz" % s)
        meta = json.load(open(os.path.join(H.RES, "h9_step2_seed%d.json" % s), encoding="utf-8"))
        got = H.sha256_file(p)
        if got != meta["sha256"]:
            raise SystemExit("BLOCKED: pred_seed%d 哈希不符（%s != %s）。预测被改动，停止。"
                             % (s, got[:16], meta["sha256"][:16]))
        Z = np.load(p, allow_pickle=True)
        preds[s] = dict(A=Z["pred_A"], P=Z["pred_P"], S=Z["pred_S"])

    s0 = preds[H.SEEDS[0]]["S"]
    for s in H.SEEDS[1:]:
        if not np.array_equal(preds[s]["S"], s0):
            raise SystemExit("BLOCKED: SF 参考臂在不同种子间不一致（应为确定性）。")

    # ---- 配对核验（SPEC §3.4）：三个种子 = 三组 (E_s, A_s, P_s)，不得跨组混用 ----
    pairs = {}
    for s in H.SEEDS:
        mt = json.load(open(os.path.join(H.RES, "h9_step2_seed%d.json" % s), encoding="utf-8"))
        pr = mt.get("pair") or {}
        for k in ("encoder", "readout_softmax", "readout_probe", "train_rows_sha"):
            if not pr.get(k):
                raise SystemExit("BLOCKED: seed%d 缺少配对指纹 %s（步骤 2 版本不符）。" % (s, k))
        if pr.get("seed") != s:
            raise SystemExit("BLOCKED: seed%d 的预测文件标注的种子是 %r，跨组混用。" % (s, pr.get("seed")))
        if pr["n_rows_head"] != pr["n_rows_probe"]:
            raise SystemExit("BLOCKED: seed%d 的头/探针训练行数不等（%d vs %d）。"
                             % (s, pr["n_rows_head"], pr["n_rows_probe"]))
        pairs[s] = pr
    for k in ("encoder", "readout_softmax", "readout_probe"):
        vals = [pairs[s][k] for s in H.SEEDS]
        if len(set(vals)) != len(vals):
            raise SystemExit("BLOCKED: 三个种子的 %s 指纹重复（%s）——种子未真正生效，"
                             "配对不成立，停止。" % (k, vals))
    if len({pairs[s]["train_rows_sha"] for s in H.SEEDS}) != 1:
        raise SystemExit("BLOCKED: 三个种子的训练行集合不同——两臂不再可比。")
    print("pairing ok: 3 distinct encoders / heads / probes, same train rows (%s)"
          % pairs[H.SEEDS[0]]["train_rows_sha"], flush=True)

    for s in H.SEEDS:
        r = {}
        for arm in ("A", "P", "S"):
            pr = preds[s][arm]
            f1 = {k: H.seg_f1_runs(pr, v, glab)["f1"] for k, v in cells.items()}
            epf1 = {}
            for e in eps:
                vals = [f1[(e, o)] for (ee, o) in cells if ee == e]
                epf1[e] = float(np.mean(vals))
            r[arm] = dict(episode_f1=epf1, cell_f1={("%s|%s" % k): v for k, v in f1.items()},
                          ep_mean=float(np.mean(list(epf1.values()))),
                          cell_mean=float(np.mean(list(f1.values()))),
                          pooled=H.seg_f1_runs(pr, all_runs, glab))
            m = keep
            r[arm]["run_acc"] = float((pr[m] == glab[m]).mean())
            conf = np.zeros((K, K), np.int64)
            np.add.at(conf, (glab[m], pr[m]), 1)
            tp = np.diag(conf).astype(float); fp = conf.sum(0) - tp; fn = conf.sum(1) - tp
            r[arm]["per_class_f1"] = {classes[i]: float(2 * tp[i] / max(2 * tp[i] + fp[i] + fn[i], 1))
                                      for i in range(K)}
        per_seed[str(s)] = r

    d_ep, a_ep, p_ep = [], [], []
    for e in eps:
        a_ = float(np.mean([per_seed[str(s)]["A"]["episode_f1"][e] for s in H.SEEDS]))
        p_ = float(np.mean([per_seed[str(s)]["P"]["episode_f1"][e] for s in H.SEEDS]))
        a_ep.append(a_); p_ep.append(p_); d_ep.append(p_ - a_)

    # 单元级诊断（不作判定）：Δ 的 cell 分布与设计效应
    cell_d = []
    for k in cells:
        a_ = float(np.mean([per_seed[str(s)]["A"]["cell_f1"]["%s|%s" % k] for s in H.SEEDS]))
        p_ = float(np.mean([per_seed[str(s)]["P"]["cell_f1"]["%s|%s" % k] for s in H.SEEDS]))
        cell_d.append(p_ - a_)

    out = dict(spec_sha256=spec, n_episodes=len(eps), n_cells=len(cells), n_runs=len(all_runs),
               objs_per_episode=float(len(cells) / max(len(eps), 1)),
               n_eval_frames=int(keep.sum()), classes=classes,
               cluster_unit="episode", n_clusters=len(eps),
               object_role="只有 (episode, object) 单元形成 Episode 得分；统计推断单位是 Episode",
               pairing={str(s): pairs[s] for s in H.SEEDS},
               per_seed=per_seed,
               paired=dict(episodes=eps, A=a_ep, P=p_ep, delta=d_ep,
                           mean=float(np.mean(d_ep)), A_mean=float(np.mean(a_ep)),
                           P_mean=float(np.mean(p_ep)), sd=float(np.std(d_ep, ddof=1)),
                           n_pos=int(sum(1 for x in d_ep if x > 0)),
                           n_tie=int(sum(1 for x in d_ep if abs(x) < 1e-12))),
               cell_diag=dict(n=len(cell_d), mean=float(np.mean(cell_d)),
                              sd=float(np.std(cell_d, ddof=1)),
                              n_pos=int(sum(1 for x in cell_d if x > 0))),
               arm_means={a: float(np.mean([per_seed[str(s)][a]["ep_mean"] for s in H.SEEDS]))
                          for a in ("A", "P", "S")},
               pred_sha256={str(s): H.sha256_file(os.path.join(H.RES, "pred_seed%d.npz" % s))
                            for s in H.SEEDS})
    json.dump(out, open(os.path.join(H.RES, "h9_scores.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("episode-mean  A=%.4f  P=%.4f  SF=%.4f" % (out["arm_means"]["A"], out["arm_means"]["P"],
                                                     out["arm_means"]["S"]))
    print("paired Δ=%+.4f  sd=%.4f  pos=%d/%d  (cells n=%d, Δ_cell=%+.4f, pos=%d)"
          % (out["paired"]["mean"], out["paired"]["sd"], out["paired"]["n_pos"], len(eps),
             out["cell_diag"]["n"], out["cell_diag"]["mean"], out["cell_diag"]["n_pos"]))


if __name__ == "__main__":
    main()
