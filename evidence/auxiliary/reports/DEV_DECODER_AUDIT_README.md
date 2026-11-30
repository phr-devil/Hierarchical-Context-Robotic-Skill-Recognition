# dev_decoder_audit_v1 — 背景屏蔽解码器核验与 DEV 敏感性

审查起点 `a3a43bd`（仓库 main，2026-11-19 快照）｜执行日 2026-11-19｜CPU only
授权范围：合成测试、DEV 历史工件核验、DEV 离折预测重新解码、本地验证脚本
未做：训练、调参、新种子、官方测试集访问、冻结件修改、GitHub 推送

## 四项结论

| 项 | 结果 |
|---|---|
| `CODE_VALIDATION` | **PASS**（13 项解码测试 + 54 项全量；300 组随机用例逐位等价；默认路径仍用冻结估计器） |
| DEV 工件 | **A/P `ARTIFACT_MISSING`**；S 臂完整可用 |
| 基线重放（S 臂） | **通过**，17 折与冻结逐折值最大差 `0.0` |
| 修正解码（A/P） | **未测**（`NOT_RUN`） |
| 修正解码（S 臂，补充） | F 0.6048 / M 0.6648 / hist 0.6719；M−F **+5.99 pp，17/17** |

## 文件

| 文件 | 内容 |
|---|---|
| `CODE_VALIDATION.md` | 阶段 1：测试、数值等价、默认路径、冻结件未改动、新增测试审查 |
| `DEV_ARTIFACT_AUDIT.md` | 阶段 2：可用工件表、缺失清单、对齐与互斥核验、冻结记录复算、两个溯源结论 |
| `DEV_DECODER_SENSITIVITY.md` | 阶段 3–5：重放、F/M 对照、逐折与逐类、判定、能与不能确定的事 |
| `d0_code_check.py` | 新旧实现逐位比较（需先导出 v2.0.1 的 `decode.py`） |
| `d1_replay_sf.py` | S 臂重放与 F/M 对照，产出全部数值 |
| `_decode_v2.0.1.py` | `git show v2.0.1:src/skillseg/decode.py` 的只读副本，仅供 d0 比较 |
| `results/d0_code_check.json` | 等价性检查结果与模块哈希 |
| `results/d1_sf_sensitivity.json` | 逐折结果、矩阵统计、输入与代码哈希 |

## 一句话

缺陷只存在于确认（测试）通路，且可被 DEV 标签逐位复现；它对 A/P 的影响无法用现有工件测量，
而在唯一可测的 S 臂上，换成修正矩阵会让 DEV segF1 提高 5.99 pp（17/17 折）。
