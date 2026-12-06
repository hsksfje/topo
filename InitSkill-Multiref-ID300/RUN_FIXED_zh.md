# ID300 固定等权融合和同参考固定三选一

两个对照使用原 META64 v3 ID300、同一套在线参考、同一套 SIMP/OC 实现，均无需模型或 API 凭据。默认提交 300 道工况，每道执行下面两组。

| 运行组 | 流程 |
| --- | --- |
| 固定等权融合单次（equal_mean） | 生成 PG1、COARSE30_MPC、STRESS_TRAJ_B025 → 各参考设计密度按单元做等权平均 → 用训练实验相同的函数投影到目标物理体积 → 直接运行细网格 OC 到真收敛或最多 500 次更新。 |
| 同参考固定三选一（fixed_screen） | 生成同一套参考 → 每个有效参考独立运行 30 次细网格 OC → 取有效最小 C30（并列按参考次序）→ 从赢家原第 30 步检查点继续到真收敛或总计 500 次更新。 |

COARSE30 不可用时按原独立运行协议尝试 PG2。各题将实际参考列表和失败写入结果。若某参考失败，使用其余有效参考；相同矩阵只求解一次。参考准备由两组复用，记账时各组承担独立部署所需的参考成本。筛选组计入落选轨迹的 FE，赢家从检查点续跑。结果同时保存 500 次更新预算终点柔度和等 501 总 FE 柔度。粗网格 FE 权重沿用历史对照。

包内自带历史裸 LLM 盲选和反馈各 300 条记录，按原工况配对。比较柔度时只使用双方有有效柔度的工况，真收敛和失败同时纳入总体。历史节点的 API 时间与本机 CPU 时间没有直接排名。

## 在另一台 Windows 设备运行

在 PowerShell 执行以下命令。代码只需要 64 位 Python 3.11 和依赖包。

```powershell
git clone --filter=blob:none --sparse --branch multiref-id300-fixed-controls https://github.com/hsksfje/topo.git topo-fixed-controls
cd topo-fixed-controls
git sparse-checkout set InitSkill-Multiref-ID300
cd InitSkill-Multiref-ID300
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_fixed_controls.py verify
.\.venv\Scripts\python.exe run_fixed_controls.py smoke --workers 4
.\.venv\Scripts\python.exe run_fixed_controls.py run
```

Linux 可运行相同 Git 命令，用 `python3.11 -m venv .venv` 创建环境，将 Python 路径替换为 `.venv/bin/python`。

- 正式命令默认使用 CPU 亲和性允许的逻辑 CPU 数。Windows 单进程池最多 61 个，每个 FE 进程的 BLAS 限为单线程。28 个逻辑 CPU 的设备可显式使用 `run --workers 28`。多个工况和筛选组的三个候选前缀同步调度。
- `smoke` 用前三题完整走两条分支，赢家上限 35 步，写入 `smoke_results_fixed/`。正式运行可加 `--limit 8` 先完整做 8 题，再去掉限制继续。
- `--arm equal_mean` 或 `--arm fixed_screen` 可单独跑一组。默认共用 `results_fixed/`，相同输出目录同一时间只启动一个运行命令。中断后重复命令继续，已结算的结果和已提交的数值检查点会复用。
- 可用 `--output` 把输出放到另一块磁盘。跑完看 `results_fixed/FIXED_COMPARISON.md`、`SUMMARY.json`、`results.csv`。候选前缀、胜者和数值检查点保存在 `results_fixed/cases/`。将 `results_fixed/` 压缩回传即可。
