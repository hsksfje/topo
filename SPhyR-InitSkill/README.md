# SPhyR × InitSkill · META64 独立运行包

本包复用 SPhyR 默认完整密度提示和答案解析，让 DeepSeek 4.1 Flash（`low`）直接生成原生 64×64 密度网格。输入包含准确的节点载荷、支承自由度和目标体积分数。输出按 `R01` 到 `R64` 检查，逐格映射到设计域，校准体积后交给 InitSkill SIMP/OC。默认最多运行 2,000 步。达到上限仍未满足原收敛判据的题记为截尾。

| 数据清单 | 工况数 | 用法 |
| --- | ---: | --- |
| `test_id300` | 300 | 默认第一阶段，带已核验的 Uniform 真收敛参照 |
| `train1000` | 1,000 | 默认第二阶段，逐题生成及评估初态 |
| `test_ood300` | 300 | 可单独运行，作为分布外评估 |
| `valid100` | 100 | Skill 进化完成后一次独立验收 |

四个清单和物理数组来自正式的 `META64_uniform_1000_100_300_v3`。各题的载荷、支承和目标体积均已打包，程序按 SHA-256 校验。裸 SPhyR 基准的 Train1000 是逐题推理和计算。ID300 的基准缓存见 [数据与缓存清单](data/BUNDLE.json)。

## 在另一台设备运行

以下以 Windows PowerShell 为例，Python 3.11 环境可用。

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/hsksfje/topo.git topo-sphyr
cd topo-sphyr
git sparse-checkout set SPhyR-InitSkill
cd SPhyR-InitSkill
python -m pip install -r requirements.txt
python benchmark.py verify
```

### ID300 · 16×16 布局 Skill

把 `.env.example` 复制为 `.env`，在本机填入方舟 `MODEL_API_KEY`。沿用示例中的 `MODEL_API_BASE_URL`。已有配置文件也可通过 `--env-file 路径` 指定。

DeepSeek 4.1 Flash low 读取当前工况与[英文布局 Skill](skills/sphyr-warm-start/SKILL.md)，直接输出 `R01:` 到 `R16:` 的 256 个密度值。程序在单元中心做双线性插值，超出粗网格中心范围时沿用最近边缘值，再将 64×64 密度投影到目标体积分数，运行最多 500 步 SIMP/OC。[中文译文](skills/sphyr-warm-start/SKILL_zh.md)

先跑 ID300 的前 3 题检查 API、解析和求解。再运行下一条命令，程序会在同一目录续跑全部 300 题。

```powershell
python benchmark.py start --split test_id300 --grid 16 --skill skills/sphyr-warm-start/SKILL.md --output results/id300-grid16-skill --limit 3
python benchmark.py start --split test_id300 --grid 16 --skill skills/sphyr-warm-start/SKILL.md --output results/id300-grid16-skill
```

要衡量 Skill 本身的作用，运行同样的 16×16 生成和 OC 设置，省略 `--skill`，输出到独立目录，再配对汇总。

```powershell
python benchmark.py start --split test_id300 --grid 16 --output results/id300-grid16-bare
python benchmark.py compare --skill-run results/id300-grid16-skill --bare-run results/id300-grid16-bare
```

每组的 `test_id300/REPORT_zh.md` 和 `results.csv` 含相对 Uniform 的双赢、近等柔度加速、真收敛、截尾、失败数及 C500。双赢要求两组真收敛、少步且柔度更低。近等柔度加速要求两组真收敛、少步且收敛柔度相对差的绝对值小于 1%。逐题目录保存原始提示、模型答复、密度和 OC 曲线。对 500 步内真收敛且物理哈希一致的 Uniform 参照复用归档，其余同题按 500 步预算重新计算。因 API 或格式故障失败的工况可在原命令加 `--retry-failed` 重试。并发可用 `--workers` 和 `--api-workers` 调整。

### 运行固定 20 方法轨迹蒸馏（第 29 版，500 步）

先在设备本地复制 `.env.example` 为 `.env` 并填入原实验 Ark API 密钥，然后运行：

```text
python evolve_multi.py prepare
python evolve_multi.py run
```

`prepare` 无需密钥。包内的 `data/fixed20_evidence.jsonl.gz` 只含 Train-Evidence 800 题的 16,000 条历史证据，含抽样柔度曲线、收敛状态、步数，以及可用的初始物理密度 16×16 缩略图。Uniform 已包含在 20 种配置中。完整原始归档约 4.7 GB，可用 `python multi_evidence/export.py <归档目录>` 重建证据包；常规运行直接使用随代码发布的证据包。固定方法只在离线蒸馏时作为证据，在线模型仍从工况和 Skill 直接生成一份 64×64 初态。

训练、Dev200、Valid100、ID300 和 OOD300 的每组新 OC 求解统一最多 **500 步**。`run` 使用 Train-Dev 筛选，Valid100 通过后依次跑 ID300、OOD300。也可以依次单独运行 `train`、`validate`、`test`。默认用设备可用逻辑 CPU 数开单线程 OC 求解进程，Windows 最多 61 个。用 `--workers` 调整 CPU 并行，用 `--api-workers` 与 `--request-interval` 调整远程请求。中断后用同一命令继续。输出在 `results/skill-evolution-fixed20/`，包含筛选回执、冻结 Skill、逐题 CSV 和带初态/末态图的报告。

需要测量「多了 20 种固定配置证据」的额外增益时，用同一入口跑 500 步的两来源分支：

```text
python evolve_multi.py run --two-source
python evolve_multi.py compare
```

两来源分支输出在 `results/skill-evolution-two-source-500/`。建议顺序跑两个分支，配置和划分一致时，后跑的分支可直接复用已完成的同题 Uniform 和裸 SPhyR 结果。自定义目录时用 `--peer-output` 指向另一分支。两分支均通过 Valid100 且完成测试时，`compare` 写出 `results/skill-evolution-fixed20/reports/FIXED20_ABLATION_zh.md` 和 JSON。只跑或只比较一个测试集时，可指定 `--split test_id300` 或 `--split test_ood300`。第 28 版的既有 2,000 步运行仍使用下方的 `evolve.py` 入口。

### 运行两来源 Skill 蒸馏与闭环进化（第 28 版，2,000 步）

在设备本地复制 `.env.example` 为 `.env`，填入 Ark API 密钥。`evolve.py` 使用 DeepSeek 4.1 Flash `low` 归纳规则、提出修订和生成原生 64×64 初态。以下命令适用于 PowerShell、Linux 和 macOS。

```text
python evolve.py prepare
python evolve.py run
```

`prepare` 校验数据并固定按物理工况分组的 800/200 划分，无需密钥。`run` 完成训练、一次 Valid100 验收，并在通过后依次执行 ID300、OOD300。也可分别运行 `python evolve.py train`、`python evolve.py validate` 和 `python evolve.py test`。测试可用 `--split test_id300` 只跑 ID300。重跑同一条命令会从已保存的回复、求解和决策继续。正式验收使用 2,000 步预算。

每个 OC 工况由一个单线程求解进程处理，默认按进程实际可用的逻辑 CPU 数启动并行进程。可用 `--workers` 显式指定，Windows 单池上限 61。例如有 28 个逻辑 CPU 的设备可执行 `python evolve.py run --workers 28 --api-workers 24 --request-interval 1`。API 请求与 OC 独立调度。`--api-workers` 控制请求并发，`--request-interval` 控制相邻请求的最短启动间隔，默认 5 秒。按 Ark 限流和设备内存调整这两个 API 参数及 CPU 进程数。同工况且实际提示相同的版本共享回复与 OC 结果。

训练先在 Evidence 800 上以裸 SPhyR 和 Uniform 蒸馏首版，再以每轮约 100 条新轨迹诊断当前版，最多提交 3 个修订候选给 Dev 200。Valid100 不参与修改。候选及最终验收要求净新增至少 3 道双赢、真收敛率不降低、无可用初态率不升高。近等柔度加速单列，两组均真收敛、用更少 OC 步数，且相对同题 Uniform 的收敛柔度差绝对值严格小于 1%。进化实验全部使用同一 CPU SIMP/OC 协议，ID300 可复用已校验的裸 SPhyR 文本回复。

默认输出为 `results/skill-evolution/`。`PARTITION.json` 保存分组，`rounds/` 保存诊断与候选回执，`ACCEPTANCE.json` 保存独立验收，`frozen/` 保存通过后的 Skill。`reports/<split>/REPORT_zh.md` 直接嵌入初态和末态图，逐题列出柔度、步数和加速指标。`--no-plots` 可跳过渲染，之后重跑 `test` 可从已缓存的密度补图。

### 运行原裸 SPhyR 基准

如果想先用包内的已有答复跑 ID300，无需 API 密钥：

```powershell
python benchmark.py start --split test_id300 --replay-only --workers 16
```

要自动完成 ID300 并接着跑 Train1000，在这台设备本地复制 `.env.example` 为 `.env`，填入原实验用的 Ark API 密钥，再执行：

```powershell
python benchmark.py start --workers 16 --api-workers 8 --request-interval 5
```

已有结果会复用。主阶段处理完 ID300 的所有工况后才启动 Train1000。若需先补跑 ID300 的请求失败，单独执行下列第一条。OOD300 也可以独立启动：

```powershell
python benchmark.py start --split test_id300 --retry-failed --workers 16
python benchmark.py start --split test_ood300 --workers 16
python benchmark.py status --split test_id300
```

`--workers` 控制本机并行 OC 进程，按可用 CPU 核数和内存调整。模型请求由远端执行，`--api-workers` 和 `--request-interval` 控制请求并行与节奏，遇到 429 会共享冷却。一次普通运行会保留请求失败、物理失败和截尾记录。尚未收到有效答复的题在 `--replay-only` 模式下保持待处理。

## 结果与复现

- 各阶段生成 `results/<split>/REPORT_zh.md` 和 `results.csv`。逐题报告直接嵌入初态图、收敛或截尾图，以及柔度和步数。
- 逐题目录保存实际题面、文本回复、初始与最终密度数组及逐步柔度。输出目录中的 `CONFIG.json` 记录该次 OC 上限和模型设置。
- 仅在生成初态与 Uniform 都真收敛时计算终局改善率。CSV 另有直接生成结构与 Uniform 收敛解的比较。
- ID300 同物理工况的历史 Uniform 参照来自 GPU CuDSS 双精度归档。便携版 OC 使用 SciPy/SuperLU 双精度，采用同一材料模型、滤波和更新规则。Train1000、OOD300 的 Uniform 由本包按当前配置求解。
- 跑完可把整个 `results` 目录打包回传。API 密钥放在设备自己的 `.env`，该文件在 Git 忽略列表中。不同 OC 上限请使用不同的 `--output` 目录。

源码出处。提示词和网格提取表达式取自 SPhyR `f8cc1a8`，载荷适配和求解来自当前 InitSkill 实现。[SPhyR 上游](https://github.com/philippds/SPhyR)
