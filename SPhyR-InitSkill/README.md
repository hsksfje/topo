# SPhyR × InitSkill · META64 独立运行包

本包复用 SPhyR 默认完整密度提示和答案解析，让 DeepSeek 4.1 Flash（`low`）直接生成原生 64×64 密度网格。输入包含准确的节点载荷、支承自由度和目标体积分数。输出按 `R01` 到 `R64` 检查，逐格映射到设计域，校准体积后交给 InitSkill SIMP/OC。默认最多运行 2,000 步。达到上限仍未满足原收敛判据的题记为截尾。

| 数据清单 | 工况数 | 用法 |
| --- | ---: | --- |
| `test_id300` | 300 | 默认第一阶段，带已核验的 Uniform 真收敛参照 |
| `train1000` | 1,000 | 默认第二阶段，逐题生成及评估初态 |
| `test_ood300` | 300 | 可单独运行，作为分布外评估 |

三个清单和物理数组来自正式的 `META64_uniform_1000_100_300_v3`。各题的载荷、支承和目标体积均已打包，程序按 SHA-256 校验。Train1000 在此流程里是逐题推理和计算；该方法没有模型训练步骤。ID300 缓存复用本机已收到的有效回复和已完成的 OC 轨迹，数量见 [数据与缓存清单](data/BUNDLE.json)。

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
