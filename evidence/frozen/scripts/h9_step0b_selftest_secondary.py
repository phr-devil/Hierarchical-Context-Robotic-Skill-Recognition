# -*- coding: utf-8 -*-
"""H9 步骤 0b：S2/S3 判定逻辑的**离线自检**（只用 DEV 参照，不碰 SEALED、不训练）。

三个用例：
  1) 把 DEV 的 S2/S3 值当作"封存值"喂进去 → 必须 S2-PASS / S3-PASS（阈值自洽）；
  2) 把 Release 的 ≤2 帧占比抬高 0.25 → 必须 S2-SHIFT；
  3) 把长段匹配率压到 0.05 → 必须 S3-NOT_REPLICATED；
  4) 长段条数压到 5 → 必须 S3-UNDERPOWERED。

输出：results/h9_step0b_selftest.json
"""
import os, sys, json, copy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H
import h9_step3b_secondary as SEC


def fingerprint_test():
    """配对指纹机制自检（**不训练**：只随机初始化模型并取哈希）。"""
    import torch
    import torch.nn as nn
    H.set_seed(1)
    a = nn.GRU(72, 48, batch_first=True)
    h1 = H.params_hash(a)
    h2 = H.params_hash(a)
    H.set_seed(2)
    b = nn.GRU(72, 48, batch_first=True)
    h3 = H.params_hash(b)

    class Dummy:
        coef_ = np.arange(6.0).reshape(2, 3)
        intercept_ = np.array([0.1, 0.2])
        classes_ = np.array([0, 1])
        mean_ = np.zeros(3)
        scale_ = np.ones(3)

    return dict(same_object_stable=bool(h1 == h2), different_seed_differs=bool(h1 != h3),
                dummy_stable=bool(H.params_hash(Dummy()) == H.params_hash(Dummy())),
                hashes=[h1, h3])


def main():
    dev = json.load(open(os.path.join(H.RES, "h9_s2s3_devref.json"), encoding="utf-8"))
    classes, _ = H.frozen_classes()
    cases = {}

    d2, d3 = dev["s2"], dev["s3"]
    cases["identity"] = dict(S2=SEC.judge_s2(copy.deepcopy(d2), d2, classes)["status"],
                             S3=SEC.judge_s3(copy.deepcopy(d3), d3)["status"])

    bad2 = copy.deepcopy(d2)
    bad2["per_class"]["Release"]["share_le2"] += 0.25
    cases["s2_shift"] = dict(S2=SEC.judge_s2(bad2, d2, classes)["status"])

    bad3 = copy.deepcopy(d3)
    bad3["buckets"]["6-1000000000"]["match"] = 0.85      # 长段不再比短段差 → 现象未复现
    cases["s3_no_gap"] = dict(S3=SEC.judge_s3(bad3, d3)["status"])

    no_conf = copy.deepcopy(d3)
    no_conf["long_ge6"]["share_pred_conf"] = 0.10        # 长段几乎不判成 Grasp
    cases["s3_low_conf"] = dict(S3=SEC.judge_s3(no_conf, d3)["status"])

    thin = copy.deepcopy(d3)
    thin["buckets"]["6-1000000000"]["n"] = 5
    cases["s3_thin"] = dict(S3=SEC.judge_s3(thin, d3)["status"])

    want = dict(identity=dict(S2="S2-PASS", S3="S3-PASS"),
                s2_shift=dict(S2="S2-SHIFT"),
                s3_no_gap=dict(S3="S3-NOT_REPLICATED"),
                s3_low_conf=dict(S3="S3-NOT_REPLICATED"),
                s3_thin=dict(S3="S3-UNDERPOWERED"))
    ok = all(cases[k][m] == want[k][m] for k in want for m in want[k])
    fp = fingerprint_test()
    ok = ok and fp["same_object_stable"] and fp["different_seed_differs"] and fp["dummy_stable"]
    out = dict(ok=bool(ok), got=cases, want=want, fingerprint=fp,
               note="自检只验证判定函数与指纹函数的行为；不训练、不产生任何封存侧结论")
    json.dump(out, open(os.path.join(H.RES, "h9_step0b_selftest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not ok:
        raise SystemExit("SELFTEST FAILED")
    print("SELFTEST PASS")


if __name__ == "__main__":
    main()
