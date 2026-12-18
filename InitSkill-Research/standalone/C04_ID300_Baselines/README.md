# ID300 十种基线同机计时

[下载独立运行包](https://github.com/hsksfje/topo/raw/main/InitSkill-Research/standalone/C04_ID300_Baselines.zip)。仓库需要登录时，请在浏览器登录后下载。解压后进入 C04_ID300_Baselines 目录。无需原仓库、训练、GPU、模型接口或 API 密钥。

每种方法有 300 个已初始化工况。inputs.npz 包含形状为 (300, 10, 4096) 的初始设计变量 x0，以及工况编号 names、外力向量 force、固定自由度掩码 fixed 和目标体积分数 volume。64 × 64 网格由 solver.py 重建。manifest.csv 逐条列出工况、物理组、方法、初态 SHA256、初始柔度与参考终点。参考值仅用于核验，求解器从第零步重新计算。

| 方法标识 | 论文方法 | 历史平均封顶步数 | 历史收敛数 |
|---|---|---:|---:|
| U | 均匀初态 | 243.78 | 271 |
| ulu | Ulu PCA+NN | 360.33 | 166 |
| wang | Wang PCA+NN | 360.52 | 178 |
| cnn | Yu CNN | 239.43 | 270 |
| meta | 元学习（10 步） | 273.88 | 256 |
| early | 元学习（5 步） | 274.77 | 255 |
| PG1 | 几何连线 | 249.54 | 262 |
| STRESS_TRAJ_B025 | 应力方向 | 256.87 | 259 |
| COARSE30_MPC | 粗网格法 | 213.30 | 278 |
| equal | 等权融合 | 191.88 | 284 |

## Windows

若上次跑 F 和 F + skill 的环境仍可用，优先在同一设备上激活该环境（Windows 11、Python 3.12.7、NumPy 1.26.4、SciPy 1.12.0）。进入解压后的目录，运行下文的通用命令即可。若需新环境，可安装 64 位 Python 3.12 后双击 RUN_WINDOWS.bat，自动创建虚拟环境、安装依赖、试跑并执行正式计时。

## 通用命令

适用 Python 3.11 或 3.12。已安装指定版本依赖时可跳过第一行。

```bash
python -m pip install -r requirements.txt
python run.py smoke --workers 1
python run.py full --workers 6
```

- smoke 对工况 030510 的十个初态完整求解，结果写入 results_smoke。可选的 `python run.py check --workers 6` 核验全部 3,000 个初态的哈希、过滤后体积和第零步柔度。二者都不计入正式结果。
- full 启动 6 个进程，每个进程的数值库线程数设为 1。每个工况的十种方法由同一个进程依次计算，顺序轮换，各方法在每个顺位出现 30 次。请避免并行运行其他大型任务。
- 每个工况完成后保存。中断后重复原命令，已完成的工况可续用，未完成的工况从头计算。若更换设备、版本或进程数，使用新目录，例如 `python run.py full --workers 6 --out results_repeat2`。不要向同一目录同时提交两次运行。
- 若希望在不同于上次复测的电脑上比较全部 12 种方法，请在该设备上另行运行 [F 和 F + skill 包](https://github.com/hsksfje/topo/raw/main/InitSkill-Research/standalone/C04_ID300_Timing.zip)，同样指定 `--workers 6`，两包分开运行。

## 结果回传

正式运行结束后回传自动生成的 **results_full.zip**。包含 environment.json、results.csv、summary.json 和 300 个 case 文件。主机标识用主机名的哈希前缀表示。核对 mode 为 full，cases 为 300，records 为 3000，每种方法 timed 为 300。reference_mismatches 若非零，请保留所有原始记录并核查 results.csv 中 reference_match 为 False 的行。跨平台数值差异可能影响停止步。

论文用 mean_all_seconds，分母为全部 300 例。逐例从第零步有限元分析计至首次收敛或第 500 步，包含未收敛工况的实际用时。计时范围与 F 和 F + skill 包一致，均不含训练、推理、参考构造、初态加载和校验。mean_converged_seconds 仅用于辅助分析。

在打包机上 3,000 个初态均通过哈希、体积和有限元检查。其中 4 个第零步柔度相对历史记录的偏差超过 1e-6（Wang 030125、030986，Ulu 030609、030986），最大相对偏差约 1.72e-5。程序保留原始参考和差异标记，未调整停止步。采用与原基准一致的平衡、能量检查和 Decimal 高精度校正，故个别病态工况可能较慢。
