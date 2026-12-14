# PG1 和 COARSE80 的 ID300、OOD300、CR300 对照

| 方法 | 流程 |
| --- | --- |
| PG1 | 读取同题载荷、支承和体积分数 → 沿载荷至支承的几何连线构造密度初态 → 校准体积 → 直接运行细网格 SIMP/OC |
| COARSE80 | 保持载荷与支承的物理位置，构建半分辨率粗网格 → 粗网格 OC 更新 80 步 → 插值到原网格并校准体积 → 直接运行细网格 SIMP/OC |

ID300 和 OOD300 使用原 64×64 测试条件。CR300 为 256×256，沿用 CR300 的求解器及滤波设置。正式细网格优化使用最少 60、最多 500 次更新。无需训练或 LLM 推理。

## 已有历史结果

逐题核验工况资产哈希、求解参数、方法、收敛历史和终点。默认复用表中的有效终点，其余题补跑。

| 数据集 | PG1 已有有效终点 | COARSE80 已有有效终点 |
| --- | ---: | ---: |
| ID300 | 100/300 | 300/300 |
| OOD300 | 42/300 | 71/300 |
| CR300 | 0/300 | 0/300 |

ID300 的 COARSE80 已齐，封顶平均步数为 201.48、285 题真收敛。`--fresh` 可以重新计算两种方法的全部 1,800 条结果，使用单独的输出目录。

## Windows 下载和运行

已经下载 CR300 运行包的设备，在仓库根目录执行 `git pull --ff-only`，然后进入 `InitSkill-C04-CR300`。原虚拟环境可继续使用。

首次下载时，在 PowerShell 执行：

```powershell
git clone --depth 1 --filter=blob:none --sparse --branch c04-ablation https://github.com/hsksfje/topo.git C:\topo-cr
cd C:\topo-cr
git sparse-checkout set InitSkill-C04-CR300
cd InitSkill-C04-CR300
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

安装完依赖后，在同一目录执行：

```powershell
.\.venv\Scripts\python.exe tools\run_fixed_refs.py verify
.\.venv\Scripts\python.exe tools\run_fixed_refs.py smoke --workers 3 --out C:\fixed-smoke
.\.venv\Scripts\python.exe tools\run_fixed_refs.py run --out C:\fixed
```

`smoke` 是每套数据一道题的离线检查。正式 `run` 会并行补完三个数据集的两组结果。已有 CR300 正式结果时，可在 `run` 或 `report` 加 `--cr-uniform-from C:\cr`，其中 `C:\cr` 是原 CR300 输出目录。程序会核对 Uniform 的工况标识、求解器和步数上限。ID300 和 OOD300 的逐题 Uniform 已随包提供。

```powershell
.\.venv\Scripts\python.exe tools\run_fixed_refs.py report --out C:\fixed --cr-uniform-from C:\cr
```

## Linux

```bash
git clone --depth 1 --filter=blob:none --sparse --branch c04-ablation https://github.com/hsksfje/topo.git topo-cr
cd topo-cr
git sparse-checkout set InitSkill-C04-CR300
cd InitSkill-C04-CR300
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/run_fixed_refs.py verify
.venv/bin/python tools/run_fixed_refs.py run --out runs/fixed
```

## 并行、续跑和输出

- 同一命令交错调度 ID、OOD、CR，默认根据可用逻辑 CPU 和内存选择工作进程。只跑 ID/OOD 时默认使用全部可见逻辑 CPU。可用 `--workers N` 调整并发。CR 默认用 CHOLMOD，`--cr-solver superlu` 可改用 SuperLU 并应使用新的输出目录。
- 单独跑某个范围可加 `--datasets id ood` 或 `--datasets cr`。只跑一种方法可加 `--method pg1` 或 `--method coarse80`。同一输出目录只运行一个命令。重发原命令可复用已结算的题和检查点。
- 结果表为 `FIXED_REFS_COMPARISON.md`，逐题结果为 `fixed_refs_results.csv`，其中 `source` 标识历史来源或本次运行，`coarse_FE` 和 `fine_FE` 分别记录粗、细网格计算量。
- COARSE80 若遇到相关的粗网格 MPC 约束，记录初态构造失败。封顶平均步数仍以全量 300 题为分母，柔度改善以双方都有有效柔度的题为分母。CR300 的配对列在接入同一协议下完整的 Uniform 后生成。
- 若用 `--fresh` 重跑，报告和续跑也传同一参数并保留原输出目录。
