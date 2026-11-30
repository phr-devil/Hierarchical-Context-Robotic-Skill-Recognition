# -*- coding: utf-8 -*-
"""H9 步骤 1：为 37 个封存 Episode 构建网格（特征与标签分文件落盘）。

**需授权**：H9_AUTHORIZED=1。本步骤不训练、不打分。
输出：
  results/sealed_features.npz  (ep, t, ALL)                 —— 步骤 2 唯一可读
  results/sealed_labels.npz    (label, is_bg, obj, pact, date) —— 步骤 3 才读
  results/h9_step1_manifest.json
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h9_common as H

MAN = os.path.join(H.RES, "h9_step1_manifest.json")


def main():
    spec = H.gate(need_sealed=True)
    classes, acts = H.frozen_classes()
    eps = H.load_split("test")
    epk = H.object_map(eps)
    print("sealed episodes=%d  classes=%d" % (len(eps), len(classes)), flush=True)

    G_e, G_t, G_y, G_p, G_d, G_o = [], [], [], [], [], []
    status = {}
    for e in eps:
        try:
            gep, gt, glab, gpa, gdt, gob = H.build_grid([e], classes, epk=epk, verbose=False)
            if len(gt) == 0:
                raise RuntimeError("empty grid")
            G_e.append(gep); G_t.append(gt); G_y.append(glab)
            G_p.append(gpa); G_d.append(gdt); G_o.append(gob)
            status[e] = dict(ok=True, n=int(len(gt)), n_annot=int((glab >= 0).sum()))
        except Exception as ex:                                   # noqa: BLE001
            status[e] = dict(ok=False, error="%s: %s" % (type(ex).__name__, ex))
            print("  FAILED %s -> %s" % (e, ex), flush=True)

    ok_eps = [e for e in eps if status[e]["ok"]]
    bad = [e for e in eps if not status[e]["ok"]]
    print("grid ok=%d failed=%d" % (len(ok_eps), len(bad)), flush=True)
    if len(bad) > 3:
        raise SystemExit("BLOCKED: %d 个封存文件无法通过原管线（上限 3）。停止，不替换、不修补。" % len(bad))
    if not ok_eps:
        raise SystemExit("BLOCKED: 无可评封存 Episode。")

    gep = np.concatenate(G_e); gt = np.concatenate(G_t); glab = np.concatenate(G_y)
    gpa = np.concatenate(G_p); gdt = np.concatenate(G_d); gob = np.concatenate(G_o)
    SH, FO, ALL = H.features(gep, gt)

    os.makedirs(H.RES, exist_ok=True)
    np.savez_compressed(os.path.join(H.RES, "sealed_features.npz"),
                        ep=gep, t=gt, ALL=ALL)
    np.savez_compressed(os.path.join(H.RES, "sealed_labels.npz"),
                        ep=gep, t=gt, label=glab, is_bg=(glab < 0), obj=gob, pact=gpa, date=gdt)

    # 原生段表：仅供 S2（网格分辨率删失）使用，不含任何预测信息
    segs = H.native_segments(ok_eps)
    np.savez_compressed(os.path.join(H.RES, "sealed_segments.npz"),
                        ep=np.array([r[0] for r in segs], dtype=object),
                        text=np.array([r[1] for r in segs], dtype=object),
                        start=np.array([r[2] for r in segs], np.float64),
                        end=np.array([r[3] for r in segs], np.float64))

    from collections import Counter
    real = [o for o in set(gob[glab >= 0].tolist()) if o != "action"]
    man = dict(spec_sha256=spec,
               n_episodes_requested=len(eps), n_episodes_ok=len(ok_eps),
               failed=bad, per_episode=status,
               n_frames=int(len(gt)), n_annot=int((glab >= 0).sum()),
               n_bg=int((glab < 0).sum()),
               n_eval_frames=int(((glab >= 0) & (gob != "action")).sum()),
               date_counts=dict(Counter(gdt.tolist())),
               objects=sorted(real), n_objects=len(real),
               class_counts={classes[i]: int((glab == i).sum()) for i in range(len(classes))},
               act_counts=dict(Counter(gpa[glab >= 0].tolist())),
               frames_per_ep={e: int((gep == e).sum()) for e in ok_eps},
               n_native_segments=len(segs),
               files={f: dict(sha256=H.sha256_file(os.path.join(H.RES, f)),
                              bytes=os.path.getsize(os.path.join(H.RES, f)))
                      for f in ("sealed_features.npz", "sealed_labels.npz", "sealed_segments.npz")})
    json.dump(man, open(MAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: man[k] for k in ("n_frames", "n_annot", "n_eval_frames",
                                          "n_objects", "date_counts")}, ensure_ascii=False))
    print("step1 done ->", MAN)


if __name__ == "__main__":
    main()
