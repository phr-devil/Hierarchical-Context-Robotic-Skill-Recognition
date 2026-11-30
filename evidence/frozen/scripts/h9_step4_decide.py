# -*- coding: utf-8 -*-
"""H9 步骤 4：按预注册规则判定（SPEC.md §7）。只读 h9_scores.json，不改任何预测。

判定顺序（互斥）：
  1) CONFIRMED      : Δ̂ ≥ +0.010  且  CI95 下限 > 0        且  改善 Episode ≥ 24/37
  2) NOT_CONFIRMED  : CI95 上限 < +0.005   （等价性结论：效应小到无实际意义）
  3) INCONCLUSIVE   : 其余（含 CI 跨 0 但上限 ≥ +0.005，或 CI 宽度 > 0.020 导致功效不足）
"""
import os, sys, json
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H

CONFIRM_DELTA = 0.010
EQUIV_UPPER = 0.005
MIN_POS = 24
MAX_WIDTH = 0.020
BOOT = 4000
RNG_SEED = 20261111


def main():
    S = json.load(open(os.path.join(H.RES, "h9_scores.json"), encoding="utf-8"))
    d = np.array(S["paired"]["delta"], float)
    n = len(d)
    rng = np.random.RandomState(RNG_SEED)
    bs = d[rng.randint(0, n, size=(BOOT, n))].mean(1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    t = stats.ttest_1samp(d, 0.0)
    try:
        w = stats.wilcoxon(d, zero_method="wilcox")
        wp = float(w.pvalue)
    except Exception:                                        # noqa: BLE001
        wp = None
    pos = int((d > 0).sum()); tie = int((np.abs(d) < 1e-12).sum())
    sg = stats.binomtest(pos, n - tie, 0.5, alternative="greater").pvalue if n - tie > 0 else 1.0

    delta = float(d.mean())
    width = hi - lo
    if delta >= CONFIRM_DELTA and lo > 0 and pos >= MIN_POS:
        verdict = "CONFIRMED"
    elif hi < EQUIV_UPPER:
        verdict = "NOT_CONFIRMED"
    else:
        verdict = "INCONCLUSIVE"

    out = dict(spec_sha256=S["spec_sha256"], n_episodes=n,
               cluster_unit=S.get("cluster_unit", "episode"), n_clusters=S.get("n_clusters"),
               delta=delta, ci95=[lo, hi], width=width,
               t_stat=float(t.statistic), t_p=float(t.pvalue),
               wilcoxon_p=wp, sign_pos=pos, sign_tie=tie,
               sign_p_one_sided=float(sg),
               A_mean=S["paired"]["A_mean"], P_mean=S["paired"]["P_mean"],
               SF_mean=S["arm_means"]["S"],
               rules=dict(confirm_delta=CONFIRM_DELTA, equiv_upper=EQUIV_UPPER,
                          min_pos=MIN_POS, max_width=MAX_WIDTH, boot=BOOT),
               underpowered=bool(width > MAX_WIDTH),
               verdict=verdict,
               reading=({"CONFIRMED": "读出层效应在 37 个未见 Episode 上复现，可写为已确认（窄口径）。",
                         "NOT_CONFIRMED": "CI 上限 < +0.5 pt：效应小到无实际意义，算法主张归档。",
                         "INCONCLUSIVE": "CI 跨 0 且上限 ≥ +0.5 pt：n=37 不足以判定；不得追加计算，按未确认报告。"}
                        )[verdict])

    # 次要验证：只登记结论字符串，不改主判定（缺失即记为 NOT_RUN，不报错）
    sec = os.path.join(H.RES, "h9_secondary.json")
    if os.path.exists(sec):
        Y = json.load(open(sec, encoding="utf-8"))
        out["secondary"] = dict(S2=Y["S2"]["verdict"]["status"],
                                S3=Y["S3"]["verdict"]["status"],
                                role="只影响限制节口径，不参与主判定")
        out["secondary_detail"] = dict(S2=Y["S2"]["verdict"], S3=Y["S3"]["verdict"],
                                       S3_descriptive_A_P=Y["S3"]["descriptive_A_P"])
    else:
        out["secondary"] = dict(S2="NOT_RUN", S3="NOT_RUN", role="未运行步骤 3b")
    json.dump(out, open(os.path.join(H.RES, "h9_verdict.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("delta", "ci95", "width", "sign_pos", "verdict",
                                          "secondary")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
