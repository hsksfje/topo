# 旧版 C04 消融运行指南

此包运行原三规则 C04 的消融。原 C04 已归档为 A 组，下载后直接复用。历史 ID300 使用同一批 64×64 工况。在线模型为 **DeepSeek Flash 4.1，low 思考模式**，由本机 Ark 凭据授权。

## 1. 下载和环境

GitHub 分支为 [c04-ablation](https://github.com/hsksfje/topo/tree/c04-ablation)。可以下载该分支 ZIP，也可用 Git 只签出实验目录。

Windows PowerShell 示例。短路径便于兼容 Windows 的文件路径长度限制。把下方输出目录改到磁盘空间充足的盘符也可以。

```powershell
git clone --branch c04-ablation --single-branch --depth 1 --filter=blob:none --sparse https://github.com/hsksfje/topo.git C:\tc04
cd C:\tc04
git sparse-checkout set InitSkill-C04-Ablation
cd InitSkill-C04-Ablation
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux 示例。

```bash
git clone --branch c04-ablation --single-branch --depth 1 --filter=blob:none --sparse https://github.com/hsksfje/topo.git topo-c04
cd topo-c04
git sparse-checkout set InitSkill-C04-Ablation
cd InitSkill-C04-Ablation
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

将自己的 `.env.zj` 放在实验目录，或用 `--env-file` 指向已有文件。读取 `MODEL_API_KEY`，可选的 `MODEL_API_BASE_URL` 默认是 `https://ark.cn-beijing.volces.com/api/v3`。包内没有 API 凭据。验证、冒烟和候选回放无需配置 API。

## 2. 验证、冒烟、正式运行

Windows PowerShell。下面各阶段共用 `C:\c04\formal`，可以中断后用相同命令续跑。冒烟使用单独目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py c04_ablation.py verify
& $py c04_ablation.py smoke --out C:\c04\smoke --limit 2 --workers 4
& $py c04_ablation.py replay --out C:\c04\formal
& $py c04_ablation.py rules-only --out C:\c04\formal --env-file .env.zj --api-workers 24 --api-interval 1
& $py c04_ablation.py factorial --out C:\c04\formal --env-file .env.zj --api-workers 24 --api-interval 1
```

Linux 使用 `.venv/bin/python`，将输出目录换成 `runs/formal` 或其他本地目录。以下是一键全部运行的示例，包含第二批消融，API 请求量会高于首批。

```bash
.venv/bin/python c04_ablation.py all --out runs/formal --env-file .env.zj --api-workers 24 --api-interval 1
```

Windows 一键全部运行对应命令如下。

```powershell
& $py c04_ablation.py all --out C:\c04\formal --env-file .env.zj --api-workers 24 --api-interval 1
```

| 命令 | 内容 | API |
| :-- | :-- | :-- |
| `verify` | 校验数据分片、ID300 清单及旧版配置来源 | 无 |
| `smoke` | 用确定性替身验证并行 FE、归档回放及 B/C/D 提案输入，默认前 2 题 | 无 |
| `replay` | 复用原候选比较首解、前两份和完整三份，再按 C0、C10、C20 对同一三候选池重排。完整三份的 C30 结果即 A 组 | 无 |
| `rules-only` | 只补 B，保留真实 FE 与原角色、移除蒸馏规则 | 每题最多 2 个新增逻辑提案请求，另计重试 |
| `factorial` | 补齐 B/C/D，已有 B 自动跳过。A 用归档 | 每个待跑组每题最多 2 个新增逻辑提案请求，另计重试 |
| `drop-rules` | 逐条删除低分歧、高分歧或低体积分数规则，只重跑原本命中该条规则的工况 | 有 |
| `evidence` | 用同证据引用契约重蒸馏两版，对照是否提供代表例，再在线跑 ID300。使用包内冻结的 Evidence800 统计、代表例和 Dev200 审计 | 两次教师请求及在线提案，另计重试 |
| `roles` | 保留规则和 FE，后两轮改用同一通用修订提示 | 有 |
| `all` | 按回放、四组因子、逐条规则、教师证据、轮次角色执行 | 有 |

## 3. 并行与续跑

- `--workers` 默认使用当前进程可用的逻辑 CPU 数，Windows 进程池上限为 61。可以显式指定，例如 `--workers 24`。每个 FE 进程的 BLAS 限为单线程，以便多工况并行。内存吃紧时可降低进程数。
- `--api-workers` 控制同时在途 API 请求数，`--api-interval` 控制全局发请求间隔。多个工况的 API 和 FE 可以交错并行。实验程序在单个工况内按依赖顺序执行，避免多个组同时写同一检查点。
- 同一输出目录同一时刻只运行一个进程入口。保留 `data/`、`cases/`、`teacher/`，用原命令续跑。可以先用 `--limit 2` 在正式目录做小批试跑，随后去掉它扩大到 ID300。正式和冒烟目录需分开。
- 结果在 `SUMMARY.json` 和逐题 `results.csv`。汇总标注纳入题数和预定题数。主指标为封顶 T500 与相对 Uniform、完整 C04 的同题差。达到上限或求解失败计 500；同时输出终局柔度配对覆盖、C501、收敛数和 FE。表中的实际 API 尝试只计本消融使用的非复用请求，历史 A 的尝试已包含在归档原结果中。

## 4. 包内结构

| 文件或目录 | 作用 |
| :-- | :-- |
| `c04_ablation.py` | 命令入口、对照组、种子校验、CPU/API 调度和统计 |
| `run_id300.py`、`provider.py` | 原 C04 候选生成与 API 客户端，支持固定首候选和隐藏 FE |
| `numerics.py`、`fusion.py`、`src/` | 原版 FE/OC、密度配方和检查点续跑 |
| `trajectory_v1_teacher.md`、`skill_experiment.py` | 教师提示和原版规则匹配 |
| `data/c04/seed_*.zip` | 300 题原 A 组、参考场、900 份候选的试算前缀和检查点，以及已有赢家终局 |
| `data/c04/*.json` | 冻结 Skill、原运行配置、同题 Uniform、教师输入、Dev200 审计和校验清单 |
| `data/physical.zip`、`data/test_id300.jsonl` | 原 ID300 的工况与物理输入 |
| `pack_c04_ablation.py` | 在原工作区从历史运行结果构造数据包。直接下载运行时使用已打包的分片 |

候选分片约 225 MiB。建议为解压、检查点和新增运行目录预留至少几 GiB。分片采用普通 Git 文件，下载无需 Git LFS。
