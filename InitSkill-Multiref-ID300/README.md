# META64 ID300 · 裸 LLM 多参考融合

训练轨迹蒸馏 Skill 的单次生成、盲三选一及 FE 反馈请见 [三臂运行指南](RUN_TRAJECTORY_SKILL_zh.md)。

带冻结 Skill 的盲三选一、FE 反馈三选一和历史配对对照，请使用 [另一台设备的运行指南](RUN_SKILL_zh.md)。

使用原 META64 v3 的 ID300，不需要先跑训练或蒸馏。独立包内嵌原顺序的 300 个工况和 900 个经 SHA-256 核验的物理数组。模型为 `deepseek-v4-1-flash-261017`，开启 `low` 思考。工况的载荷、支承和体积约束保持原样。

## 实验组

每题先从当题生成 PG1、COARSE30 和主应力轨迹参考。粗网格不兼容时记录原因并尝试 PG2。LLM 决定哪些区域继承什么参考、如何改连接、增减哪里材料。程序融合、渲染并将滤波后物理体积校准到原目标。模型输入没有训练规则、历史终态或参考答案。

| 命令参数 | 生成与筛选流程 |
| --- | --- |
| `--arm single` | 一次调用生成一个融合初态，直接运行最多 500 细网格 OC 步。 |
| `--arm blind` | 一次调用提交三个不同的融合方案。冻结三份方案后，各从自己的初态试跑 30 步，按最小有效 C30 选一个赢家并续算。 |
| `--arm feedback` | 生成方案 1 → 试跑 30 步 → 将真实有限元反馈交给模型生成方案 2 → 独立试跑 30 步 → 将两个前缀反馈交给模型生成方案 3 → 独立试跑 30 步 → 选最小有效 C30 → 从赢家的原检查点续算。 |
| `--arm all` | 每题依次做上述三组，各题交错执行。 |

反馈包含 C0、C5、C10、C20、C30，以及第 30 步的物理密度、应变能、灵敏度分区摘要和数值残差。反馈组和单次生成组共用**第一份裸 LLM 提案**。反馈只读取该提案的 30 步前缀，即使单次组已完成 500 步。后两份方案仍是新初态，各自从 0 步开始。两个三选一组都由 LLM 提出全部候选。数值程序按最小有效 C30 决胜，并列按提议次序。若某候选无效或重复，结果按实际可用数量记录。当所有候选无效时该组记为失败。

## Windows 安装与运行

使用 64 位 Python 3.11。将你自己已有的 `.env.zj` 安全复制到这个目录，或者通过 `--env-file` 指向它。所需变量见 [.env.example](.env.example)。运行包没有凭据。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_id300.py verify
.\.venv\Scripts\python.exe run_id300.py smoke --workers 4
.\.venv\Scripts\python.exe run_id300.py run --env-file .env.zj
```

`smoke` 用本地固定的模拟提案，运行三条完整分支直到 35 步，验证了筛选和续跑。它使用独立的 `smoke_results/`。正式运行默认使用全部 300 题。可以先按顺序做少量真实请求，并从同一目录继续跑完整数据。

```powershell
.\.venv\Scripts\python.exe run_id300.py run --arm single --limit 8 --workers 28
.\.venv\Scripts\python.exe run_id300.py run --arm blind --limit 8 --workers 28
.\.venv\Scripts\python.exe run_id300.py run --arm feedback --limit 8 --workers 28
.\.venv\Scripts\python.exe run_id300.py run --workers 28 --api-workers 4 --api-interval 8
```

Linux 下使用相同参数，通过 `python3.11 -m venv .venv` 创建环境，用 `.venv/bin/python` 替换命令中的 Python 路径。

- **CPU 并行**。不指定 `--workers` 时使用设备可见的逻辑 CPU。Windows 单进程池上限为 61。每个数值进程的 BLAS 固定为单线程，多个工况和无需等待反馈的三候选前缀可并行。反馈组三轮在同题内有顺序依赖，跨题仍并行。API 使用单独的并发阈值和全局发请求间隔，429 按退避处理。
- **断点**。在同一目录重复原命令即可复用逐题结果、模型回执和 OC 检查点。不同组可以指定同一个输出目录。程序会锁住该目录，同一输出目录只启动一个命令。增加 `--limit` 或改回完整运行可以继续剩余工况。
- **计费**。记录参考 FE、赢家 FE、落选 FE、模型重试和 tokens。单走某个组时的工作时间用各个组成部分相加表示，另外记录本次执行的实际阶段墙钟。研究中共享第一份请求和相同轨迹，每组仍显示独立部署该策略所需的工作。最多 500 赢家步和 501 等效 FE 两个口径均保存。三条路径分别试跑完整 30 步时，两条落选路径最多增加 62 次细 FE。

正式数据写入 `results/`。优先查看 `SUMMARY.json`、`results.csv`，以及 `cases/<工况>/<组别>/result.json`。每题还保存实际请求、返回、各候选前缀和密度检查点。

## 来源

密度融合实现来自本项目的多参考实验。数值代码沿用本项目原 META64 SIMP/OC、PG1 和粗网格 MPC，作为冻结的独立副本。物理数据来自 [Meta-neural 拓扑优化公开数据](https://doi.org/10.5281/zenodo.21893871)，原数据采用 CC BY 4.0。本包只包含原 ID300 的载荷、支承和目标体积分数。
