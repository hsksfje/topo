# CR300 跨分辨率初始化实验

在原定的 300 道 **256×256** 跨分辨率点载荷、点支承工况上比较初始化方法。模型与 Skill 使用已经冻结的版本。各组共用经验证的基准 FE/OC 求解器、同一高分辨率滤波尺度和 C04 的停止判据。优化至少 60 步，至多 500 步。CPU 默认使用 CHOLMOD 解细网格刚度方程，保留残差、体积和能量检查。若 Cholesky 分解失败，公用求解器回退至 SuperLU。

| 方法 | 首轮执行 |
| --- | --- |
| Uniform | 以体积分数作为每个元素的均匀初始密度 → 直接优化 |
| Ulu PCA＋NN、Wang PCA＋NN | 读取 CR 工况 → 已冻结的 64×64 模型预测 → 双线性插值到 256×256 并校准体积 → 优化 |
| Yu CNN | 以 256×256 工况的节点网格运行已冻结的全卷积预测器 → 校准 → 优化 |
| Meta-neural、Early Trajectories | 用原模型在 256×256 工况做零步预测 → 导出密度、校准 → 优化 |
| COARSE30 | 同题 128×128 上优化 30 步 → 插值至 256×256 → 校准体积 → 直接优化 |
| 等权融合 | 同题产生 PG1、COARSE30、应力轨迹等可用参考 → 等权平均 → 校准体积 → 直接优化 |
| 裸 LLM＋FE | 首份初态 → 30 步试算 → 读真实反馈再出一份 → 30 步试算 → 读前两份反馈出第三份 → 三份按有效 C30 选优 → 复用赢家检查点续跑 |
| C04 · 196.92 步 | 原始冻结 Skill → 首轮保留可用参考 → 后两轮分别做反馈融合和探索 → 三份按有效 C30 选优续跑 |
| C04 · 193.78 步 | 分组统计＋代表例 Skill → 同一三轮协议 |
| C04 · 194.89 步 | 第 1 次独立复跑 Skill → 同一三轮协议 |

三个步数是对应 Skill 的既有 **ID300** 成绩，用于辨认版本。**CR300 柔度和步数由本次运行重新计算。** 若 COARSE30 无可用解，独立固定方法记失败；多参考方法沿用原 C04 的可用参考及 PG2 补足逻辑。

## Windows 下载和首次运行

在 PowerShell 安装 Python 3.11 和 Git 后，建议使用短路径保存仓库和结果。依赖分成两个虚拟环境，普通基准及 FE/LLM 主程序使用 PyTorch、SciPy；Meta 与 Early 的原生推理使用 JAX、CVXOPT。

```powershell
git clone --depth 1 --filter=blob:none --sparse --branch c04-ablation https://github.com/hsksfje/topo.git C:\topo-cr
cd C:\topo-cr
git sparse-checkout set InitSkill-C04-CR300
cd InitSkill-C04-CR300

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

py -3.11 -m venv .venv-native
.\.venv-native\Scripts\python.exe -m pip install -r requirements-native.txt

.\.venv\Scripts\python.exe run_cr300.py verify
.\.venv-native\Scripts\python.exe run_cr300.py export-native --out C:\cr
.\.venv\Scripts\python.exe run_cr300.py run --methods first --out C:\cr --env-file C:\你的目录\.env.zj
```

最后一行使用设备本地的 `.env.zj`，调用 Ark DeepSeek Flash 4.1 low。先导出 Meta 和 Early 的 CR 初态，再运行全量首轮。第一轮包含 8 个共用基准和 4 个在线组，在线组总计 3,600 个逻辑候选请求。API 重试可能增加实际请求数。若想先检验 FE、候选生成和筛选在本机的数值代码，可跑以下离线检查，无需 API。

```powershell
.\.venv\Scripts\python.exe run_cr300.py smoke --methods online --out C:\cr-smoke --workers 1
```

## Linux

```bash
git clone --depth 1 --filter=blob:none --sparse --branch c04-ablation https://github.com/hsksfje/topo.git topo-cr
cd topo-cr
git sparse-checkout set InitSkill-C04-CR300
cd InitSkill-C04-CR300
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python3.11 -m venv .venv-native
.venv-native/bin/python -m pip install -r requirements-native.txt
.venv/bin/python run_cr300.py verify
.venv-native/bin/python run_cr300.py export-native --out runs/cr
.venv/bin/python run_cr300.py run --methods first --out runs/cr --env-file .env.zj
```

## 后续两轮与续跑

首轮结束后，可以自行决定再运行哪一轮。下面两条只跑裸 LLM＋FE 和三个 C04，按轮次独立请求，再将结果加入同一张表。

```powershell
.\.venv\Scripts\python.exe run_cr300.py run --methods online --repeat 2 --out C:\cr --env-file C:\你的目录\.env.zj
.\.venv\Scripts\python.exe run_cr300.py run --methods online --repeat 3 --out C:\cr --env-file C:\你的目录\.env.zj
```

- 任意一轮只跑一个方法时，可用 `--methods llm_fe`、`--methods c04_196`、`--methods c04_193` 或 `--methods c04_194`；`--methods baselines` 只跑八个基准。
- 首轮、后两轮和原生初态导出共用同一个 `--out`，同一个输出目录同一时间执行一个命令。中断后，用相同的编号、输出目录和命令续跑。程序复用落盘的请求回执及数值检查点。复跑轮次之间使用独立的 API 请求目录。
- 256×256 的一次 FE 比 64×64 昂贵。默认在可见 CPU 与内存允许范围内并行，单个 FE 进程使用单线程 BLAS。可用 `--workers` 更改 FE 并行度，`--api-workers` 更改 API 并发上限。Windows 的 FE 进程池上限为 61。若内存不足，应降低 `--workers`。如需全程使用 SuperLU，正式运行加 `--solver superlu` 并使用新输出目录。原生初态导出默认单进程，可用 `--native-workers 2` 启用两个进程。
- 首轮结果见 `CR300_COMPARISON.md`，含全量封顶平均步数、同题 ΔT500、真收敛比例和柔度改善。轮次逐题数据在 `cr300_results.csv`。步数对所有计划题封顶，柔度按有效同题配对，包含跑满 500 步的未收敛终点。

| 文件 | 作用 |
| --- | --- |
| `run_cr300.py` | CR300 数据核验、基准与 API 流程调度、按轮次汇总 |
| `run_id300.py`、`numerics.py`、`fusion.py` | 已有 C04 候选生成、密度配方、C30 筛选和 FE 检查点 |
| `data/cr300.zip`、`data/test_cr300.jsonl` | 300 道原始工况与逐文件校验 |
| `data/weights/` | 对应先前基准实验的五组冻结模型 |
| `data/skills/` | 三份原始 C04 Skill |

## 单独补跑 PG1 与 COARSE80

可在原 ID300、OOD300、CR300 三套工况上统一并行运行纯数值对照。运行包包含校验后的历史结果和两套 64×64 工况。[PG1 与 COARSE80 下载和运行指南](PG1_COARSE80_运行指南.md)
