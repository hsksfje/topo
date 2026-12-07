# 固定方法直选 Skill · ID300 SIMP 启动参数交叉实验

全程保留启动参数的续跑版本见 [设备 A](RUN_HOLD_DEVICE_A_zh.md) 和 [设备 B](RUN_HOLD_DEVICE_B_zh.md)。

沿用 META64 v3 原 ID300、固定 20 方法直选 Skill 当时实际选中的初态，以及两组原参数历史轨迹。包内有 300 题、600 条原始初态记录和 125 档参数表。运行在 CPU 上，无需 API 密钥或 LLM 调用。

| 初始场 | 原参数 | 启动调参 |
| --- | --- | --- |
| Uniform | S063 历史轨迹 | 同一任务与同一份 Uniform 初态重新求解 |
| 直选 Skill | S063 历史轨迹 | 同一任务与当时的实际 Skill 初态重新求解 |

S063 为 p=3、rmin=2.5、move=0.20。其余配置按 [profiles.csv](data/profiles.csv) 在前 **50 次 OC 更新**使用启动参数，然后恢复原参数到真收敛或 **总计 500 次 OC 更新**。提前真收敛时将末态柔度沿用到第 500 步。切换惩罚或滤波器时重新评价 FE。只切换 move 时复用当时的 FE。改变滤波半径的组采用原试验的有界体积校准并记录两次校准的偏移。

全量共 **74,400 条新增比较记录**。12 题的两份原始设计变量相同，逐参数复用其数值路径，各自计入初态成本，实际新增 **72,912 条数值求解**。先提交单参数档和旧对照 P20、P38、P39，再补齐其余组合。

## Windows 运行

使用 64 位 Python 3.11。在包目录用 PowerShell 执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py run
```

Linux 用 `python3.11 -m venv .venv`，并将命令中的 Python 换成 `.venv/bin/python`。

首次可先运行 `run.py audit`，复算三道原 ID300 工况的两种初态 C0–C50，与原轨迹核对。`run.py smoke` 执行 2 题 × 3 配置 × 2 初态的 70 步检查，默认写入独立的 `smoke_results/`。

- **CPU**。默认使用可见逻辑 CPU。Windows 单进程池最多 61 个进程。每个进程的 BLAS 固定为单线程，持续调度新轨迹，并复用同分辨率滤波矩阵缓存。可以显式用 `run.py run --workers 28`。
- **分段**。例如 `run.py run --profiles S062,S068,S073`。同一输出目录再次运行 `run.py run`，已结算轨迹直接复用。`--limit-cases 8` 跑原顺序前 8 题的完整 500 步协议。可用 `--output` 换盘，后续命令使用同一路径。
- **暂停**。按 Ctrl+C，或在另一终端执行 `run.py pause`。在途任务在安全边界保存，退出后再次运行即续跑。硬中断可能重算最后一个未保存区间。
- **进度与报告**。用 `run.py status` 查看进度。运行结束、暂停收尾或执行 `run.py report` 后读取 `results/profiles_summary.csv`、`paired_id300.csv` 和 `profiles_by_selected_method.csv`。逐步数值历史压缩写入 `sweep.sqlite`，活动轨迹使用小型检查点。回传前先暂停或等待当前进程结束，然后一起保存 `results/`。

## 评价口径

- 同题、同参数比较 Skill 与 Uniform，再计算相对 S063 的初始化收益变化。报告 C500、501 求解 FE 内柔度、计入初态成本后的 501 等效 FE 柔度、收敛步数、达标 FE、退化和失败。
- 真收敛、失败、500 步截尾分别统计。新机器的墙钟可比较同机的新轨迹。历史基线原墙钟与模型选择开销另存。
- [包清单](data/BUNDLE.json)固定原 ID300 工况身份和数据文件哈希。来源为 [Meta-neural 拓扑优化公开数据](https://doi.org/10.5281/zenodo.21893871)，原数据采用 CC BY 4.0。
