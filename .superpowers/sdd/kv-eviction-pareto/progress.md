# SDD ledger — plan: docs/superpowers/plans/2026-11-19-kv-eviction-pareto.md

## Setup rulings (2026-11-19)
- Ruling: 项目非 git repo；为 SDD 审查在 `/home/dwyane/inference-research` 执行 `git init` + 首个 commit，仅用于生成任务审查 diff；不改动研究文件、不替代 `.bak` 回滚机制；完成后可保留 .git（纯本地无害）。 — why: subagent-driven skill 的 review-package 硬性依赖 git；替代方案（手工 diff）易漏且不可复核。 — cost if wrong: 工作区多一个 .git 目录，随时可删，无研究数据风险。
- Ruling: workspace = `.superpowers/sdd/kv-eviction-pareto/`（项目内），ledger 本文件。 — why: sdd-workspace 脚本要求 git，故手工建等价目录。 — cost: 与脚本默认路径 `<repo>/.superpowers/sdd/<hash>` 不同，但本计划自洽。

## Pre-flight scan
（见下方表格，Task 1 派发前填）

## Tasks
- [ ] Task 1: 自定义 spec + 模型层 patch
- [ ] Task 2: 自定义 manager（释放中间块 + 超容量 admission）
- [ ] Task 3: TRITON_ATTN sink+window mask（最大风险）
- [ ] Task 4: PPL 双口径评测
- [ ] Task 5: NIAH 两类 needle
- [ ] Task 6: Pareto 汇总 + 论文
- [ ] Task 7: H2O 第二种策略

## Completions
（每任务完成后追加 `Task N: complete (...)`）
