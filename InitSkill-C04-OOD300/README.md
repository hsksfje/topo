# C04 的 OOD300 补跑

在同一批 300 道 64×64 分布外工况上，补跑 COARSE30、等权融合、裸 LLM＋FE 和 C04。所有正式新跑结果至少做 60 次 OC 更新才检查停止，上限为 500 次。Uniform、Ulu、Wang、Yu CNN、Meta-neural 和 Early Trajectories 的逐题终点已从历史轨迹按同一 C04 停止判据重取，运行时直接配对使用。

| 方法 | 运行流程 |
| --- | --- |
| COARSE30 | 同题粗网格优化 30 步 → 插值并校准材料用量 → 细网格直接优化 |
| 等权融合 | 生成同题 PG1、COARSE30 和应力轨迹参考 → 可用参考取等权平均 → 校准材料用量 → 细网格直接优化 |
| 裸 LLM＋FE | LLM 读工况和参考摘要并提交首份配方 → 试算 30 步 → LLM 依次结合前序配方和真实试算反馈再提出两份独立初态 → 每份各试算 30 步 → 取有效 C30 最小者续跑 |
| C04 | 同题参考＋最早冻结的三规则 Skill → 首轮保留可用参考 → 结合真实 30 步反馈做参考融合 → 结合前两份反馈探索第三份初态 → 取有效 C30 最小者续跑 |

COARSE30 若因粗网格约束相关而构造失败，该固定方法记录失败。其余需要多参考的组沿用原 C04 的参考准备逻辑，尝试用 PG2 补足，并以实际成功生成的参考运行。报告保留失败题，封顶步数计 500。柔度列使用有效同题配对，未收敛但跑到 500 步的终点也计入。正的柔度改善表示柔度更低。

随包的 `data/ood300/Skill.json` 来自最早的程序调用 API 蒸馏，校验 SHA-256 为 `6dce2c4687c7d0b86e015456707106fc65c25b6a5d0538e39136622f40a66364`。测试仅加载此文件。

## Windows PowerShell

安装 Python 3.11 和 Git。为缩短 500 步检查点目录的路径，建议使用短目录。

```powershell
git clone --branch c04-ablation --single-branch https://github.com/hsksfje/topo.git C:\topo-ood
cd C:\topo-ood\InitSkill-C04-OOD300
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_ood300.py verify
.\.venv\Scripts\python.exe run_ood300.py smoke --out C:\ood-smoke --workers 2
```

将设备已有的 `.env.zj` 留在本地。可将它放在运行包目录，也可通过 `--env-file` 使用它当前的绝对路径。程序读取 `MODEL_API_KEY`，并调用 Ark 的 DeepSeek Flash 4.1，开启 low 思考。

```powershell
.\.venv\Scripts\python.exe run_ood300.py run --out C:\ood --env-file .\.env.zj
```

## Linux

```bash
git clone --branch c04-ablation --single-branch https://github.com/hsksfje/topo.git topo-ood
cd topo-ood/InitSkill-C04-OOD300
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_ood300.py verify
.venv/bin/python run_ood300.py smoke --out runs/ood-smoke --workers 2
.venv/bin/python run_ood300.py run --out runs/ood --env-file .env.zj
```

## 分开运行与续跑

- 默认同时处理四种方法。不同工况并行，FE 进程默认用系统分配的逻辑 CPU，Windows 最多 61 个。每个 FE 进程使用单线程线性代数。API 另有最多 24 个并发槽，默认相邻请求启动间隔 1 秒，可通过 `--workers`、`--api-workers` 和 `--api-interval` 调整。
- 只跑固定方法可加 `--methods fixed`，此时无需 API。四个可分别运行的参数为 `--methods coarse30`、`--methods equal_mean`、`--methods llm_fe` 和 `--methods c04`。先跑固定方法、再跑全部时，可以直接使用同一 `--out`。
- 中断后，用原命令和原 `--out` 继续，程序重用已结算的工况、请求回执和已落盘的 FE 检查点。同一个输出目录同一时间只运行一个命令。修改代码、数据或冻结 Skill 后另用一个输出目录。
- `smoke` 跑前两题，使用模拟配方和 35 步上限。正式运行使用另一输出目录。
- 完成后查看 `OOD300_COMPARISON.md`。逐题数据在 `ood300_results.csv`，汇总指标与覆盖在 `SUMMARY.json`。可使用 `python run_ood300.py report --out <正式输出目录>` 从已经完成的文件重建表格。未跑全的方法在主表留空。

## 文件

| 文件 | 作用 |
| --- | --- |
| `run_ood300.py` | 验证 OOD 数据与冻结 Skill、并行调度、续跑与汇总 |
| `run_id300.py`、`provider.py`、`fusion.py` | 复用 C04 的三轮候选、真实 FE 反馈、模型请求与配方渲染 |
| `numerics.py`、`run_fixed_controls.py`、`src/` | 同题参考准备、等权融合、FE/OC 与检查点 |
| `data/ood300/` | 300 道工况、已复算的六组基准、最早冻结的 C04 Skill 与校验清单 |

## 两份追加 Skill 的 OOD300 对比

| 参数 | 冻结文件 | ID300 平均封顶步数 |
| --- | --- | ---: |
| `c04_examples` | `data/ood300/Skill_examples.json`，分组统计＋代表例消融版 | 193.78 |
| `c04_repeat1` | `data/ood300/Skill_repeat1.json`，第 1 次独立复跑版 | 194.89 |

两份 Skill 均直接读取其归档文件。每份 Skill 各自生成三份 OOD 初态，沿用先保留参考、看 30 步反馈后融合、再看反馈后探索的流程。各自按 C30 选优并续跑。两组使用相同的 OOD300 工况、参考准备流程和 Uniform 配对口径。

在已下载的仓库内切换到 `c04-ablation` 并更新，然后进入运行包目录。Windows PowerShell 中运行以下命令，使用本机实际的 `.env.zj` 路径。

```powershell
git pull --ff-only
cd InitSkill-C04-OOD300
.\.venv\Scripts\python.exe run_ood300.py verify
.\.venv\Scripts\python.exe run_ood300.py run --methods skills --out C:\ood-skills --env-file .\.env.zj
```

Linux 使用 `.venv/bin/python`，并把 `--out` 换成 `runs/ood-skills`。如果还未创建虚拟环境，先按上文安装依赖。首次使用这版代码时选一个新输出目录，续跑这两组时保留同一个目录。只想运行其中一组时，改用表中的单组参数。两组跑完后在同一份 `OOD300_COMPARISON.md` 里对比。
