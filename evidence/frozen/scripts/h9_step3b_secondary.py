# -*- coding: utf-8 -*-
"""H9 步骤 3b：两项**预注册次要验证**（S2 / S3）。

只读已冻结的预测（`pred_seed*.npz`，先校验哈希）与封存标签，不训练、不改预测、
不参与主判定。阈值全部硬编码在下方常量里，与 SPEC.md §4b/§4c 逐字一致；
本脚本**没有**任何可以据结果调整主端点或超参的分支。

S2（网格分辨率删失）：原生 low-level 段在 5 Hz 网格中的覆盖率，按类与 DEV 参照值比对。
S3（Release 长段与 Release→Grasp）：GT Release run 按帧长分桶的 IoU@0.5 匹配率与
    长段内被预测为 Grasp 的帧占比，在 **SF 参考臂**上判定（与 DEV 参照同臂），
    A/P 两臂只作描述。

输出：results/h9_secondary.json
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H

# ---- 预注册常量（改动即 CONTAMINATED）----
S2_BAND = 0.10          # 与 DEV 参照的绝对容差（比例点）
S2_CLASSES = ("Release", "Lift")
S2_MIN_N = 20           # 封存该类段数 < 20 时不判定，只报告
S3_MIN_N = 20           # Release 长段（≥6 帧）条数 < 20 时不判定
S3_M6_MAX = 0.60        # 长段匹配率上限（"仍显著低于短段"）
S3_GAP = 0.20           # 长段必须比短段低至少 20 pp
S3_G6_MIN = 0.30        # 长段内 Grasp 帧占比下限
S3_TARGET, S3_CONF = "Release", "Grasp"


def judge_s2(s2, dev, classes):
    rows, ok = {}, True
    for c in classes:
        b = s2["per_class"].get(c, {}); d = dev["per_class"].get(c, {})
        if not b.get("n") or not d.get("n"):
            continue
        if c in S2_CLASSES:
            gap = b["share_le2"] - d["share_le2"]
            pass_ = bool(abs(gap) <= S2_BAND) if b["n"] >= S2_MIN_N else None
            if pass_ is False:
                ok = False
            rows[c] = dict(n=b["n"], share_le2=b["share_le2"], dev_share_le2=d["share_le2"],
                           gap=gap, judged=pass_ is not None, pass_=pass_)
        else:
            rows[c] = dict(n=b["n"], share_le2=b["share_le2"], dev_share_le2=d["share_le2"],
                           gap=b["share_le2"] - d["share_le2"], judged=False)
    gp = s2["pooled"]["share_le2"] - dev["pooled"]["share_le2"]
    if gp > S2_BAND:
        ok = False
    return dict(judged_classes=list(S2_CLASSES), band=S2_BAND, min_n=S2_MIN_N,
                per_class=rows,
                pooled=dict(share_le2=s2["pooled"]["share_le2"],
                            dev_share_le2=dev["pooled"]["share_le2"], gap=gp,
                            pass_=bool(gp <= S2_BAND)),
                status=("S2-PASS" if ok else "S2-SHIFT"))


def judge_s3(s3, dev):
    m6 = s3["buckets"].get("6-1000000000", {})
    n6 = m6.get("n") or 0
    short = [v["match"] for k, v in s3["buckets"].items() if k != "6-1000000000" and v.get("match") is not None]
    m_short = float(np.mean(short)) if short else None
    g6 = (s3.get("long_ge6") or {}).get("share_pred_conf")
    d6 = dev["buckets"].get("6-1000000000", {})
    dg6 = (dev.get("long_ge6") or {}).get("share_pred_conf")
    if n6 < S3_MIN_N:
        return dict(status="S3-UNDERPOWERED", n_long=n6, min_n=S3_MIN_N,
                    match_long=m6.get("match"), match_short=m_short,
                    share_conf=g6, dev=dict(match_long=d6.get("match"), share_conf=dg6))
    c1 = (m6.get("match") or 0.0) <= S3_M6_MAX
    c2 = (m_short is not None) and (m6.get("match") or 0.0) <= m_short - S3_GAP
    c3 = (g6 is not None) and g6 >= S3_G6_MIN
    return dict(status=("S3-PASS" if (c1 and c2 and c3) else "S3-NOT_REPLICATED"),
                n_long=n6, match_long=m6.get("match"), match_short=m_short,
                share_conf=g6, dev=dict(match_long=d6.get("match"), share_conf=dg6),
                crit=dict(match_le_max=bool(c1), drop_vs_short=bool(c2), conf_ge_min=bool(c3)),
                thresholds=dict(m6_max=S3_M6_MAX, gap=S3_GAP, g6_min=S3_G6_MIN))


def main():
    spec = H.gate(need_sealed=True)
    classes, _ = H.frozen_classes()
    dev = json.load(open(os.path.join(H.RES, "h9_s2s3_devref.json"), encoding="utf-8"))

    L = np.load(os.path.join(H.RES, "sealed_labels.npz"), allow_pickle=True)
    gep = np.array([str(x) for x in L["ep"]]); gt = L["t"].astype(float)
    glab = L["label"].astype(np.int64); is_bg = L["is_bg"].astype(bool); obj = L["obj"].astype(str)
    S = np.load(os.path.join(H.RES, "sealed_segments.npz"), allow_pickle=True)
    segs = list(zip([str(x) for x in S["ep"]], [str(x) for x in S["text"]],
                    S["start"].astype(float), S["end"].astype(float)))

    # ---- S2：只用标签侧 ----
    s2 = H.s2_stats(segs, gep, gt, glab, classes)
    v2 = judge_s2(s2, dev["s2"], classes)

    # ---- 冻结预测：先校验哈希 ----
    preds = {}
    for s in H.SEEDS:
        p = os.path.join(H.RES, "pred_seed%d.npz" % s)
        mt = json.load(open(os.path.join(H.RES, "h9_step2_seed%d.json" % s), encoding="utf-8"))
        got = H.sha256_file(p)
        if got != mt["sha256"]:
            raise SystemExit("BLOCKED: pred_seed%d 哈希不符，预测被改动。" % s)
        Z = np.load(p, allow_pickle=True)
        preds[s] = {k: Z["pred_%s" % k] for k in ("A", "P", "S")}

    # ---- S3：SF 臂判定（与 DEV 参照同臂）；A/P 只描述 ----
    s3_S = H.s3_stats(preds[H.SEEDS[0]]["S"], gep, gt, is_bg, glab, obj, classes,
                      S3_TARGET, S3_CONF)
    v3 = judge_s3(s3_S, dev["s3"])
    s3_AP = {}
    for arm in ("A", "P"):
        r = [H.s3_stats(preds[s][arm], gep, gt, is_bg, glab, obj, classes, S3_TARGET, S3_CONF)
             for s in H.SEEDS]
        s3_AP[arm] = dict(
            match_long=float(np.mean([x["buckets"]["6-1000000000"]["match"] for x in r])),
            share_conf=float(np.mean([x["long_ge6"]["share_pred_conf"] for x in r])),
            n_long=int(r[0]["buckets"]["6-1000000000"]["n"]))
    if not np.array_equal(preds[H.SEEDS[0]]["S"], preds[H.SEEDS[1]]["S"]):
        raise SystemExit("BLOCKED: SF 臂跨种子不一致。")

    out = dict(spec_sha256=spec, n_episodes=int(len(set(gep.tolist()))),
               n_native_segments=len(segs),
               S2=dict(definition="原生 low-level 段在 5 Hz 网格中的帧数覆盖；无预测参与",
                       dev=dev["s2"], sealed=s2, verdict=v2),
               S3=dict(definition="GT Release run（对象纯 run 内、帧索引 RLE）按帧长分桶；"
                                  "IoU@0.5 一对一匹配；长段内 Grasp 帧占比",
                       arm="SF (reference, deterministic)", dev=dev["s3"], sealed=s3_S,
                       verdict=v3, descriptive_A_P=s3_AP),
               role="次要验证：只检验限制节的两条陈述能否外推；不进入主判定、不触发调参")
    json.dump(out, open(os.path.join(H.RES, "h9_secondary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("S2:", v2["status"], "| pooled Δ=%+.3f" % v2["pooled"]["gap"],
          "| Release Δ=%+.3f Lift Δ=%+.3f"
          % (v2["per_class"].get("Release", {}).get("gap", float("nan")),
             v2["per_class"].get("Lift", {}).get("gap", float("nan"))))
    print("S3:", v3["status"], "| n_long=%s match=%s (short %s) g6=%s"
          % (v3["n_long"], None if v3["match_long"] is None else round(v3["match_long"], 3),
             None if v3["match_short"] is None else round(v3["match_short"], 3),
             None if v3["share_conf"] is None else round(v3["share_conf"], 3)))


if __name__ == "__main__":
    main()
