# ID300 固定公式 F 与 F + skill 同机计时

**论文主指标为 mean_all_seconds**。正式运行完成且 pairs 为 300 时，每种方法的 300 份实际用时相加后除以 300，包含达到上限的工况。

本包包含 300 个工况，每个工况各有一份 F 和 F + skill 的初始设计变量，共 600 项。直接从已保存的初态做细网格有限元分析和最优性准则更新，无需原仓库、训练数据、模型接口或密钥。只测初始化完成后的求解时间，不能据此计算包含模型调用或参考构造的端到端时间。

## 下载
已登录 GitHub 时可直接[下载压缩包](https://github.com/hsksfje/topo/raw/main/InitSkill-Research/standalone/C04_ID300_Timing.zip)。若仓库要求登录，先在浏览器登录有权限的账号再下载。已登录 GitHub CLI 的终端也可执行以下命令，下载后解压。

```bash
gh api -H "Accept: application/vnd.github.raw+json" repos/hsksfje/topo/contents/InitSkill-Research/standalone/C04_ID300_Timing.zip > C04_ID300_Timing.zip
```

上面的二进制重定向命令适用于 Bash。Windows PowerShell 请用浏览器下载或用 curl.exe 下载公开文件。

## 在另一台设备上运行

下载同目录上一级的 C04_ID300_Timing.zip 并解压。在解压后的 C04_ID300_Timing 目录打开终端，使用 64 位 Python 3.11 环境。建议新建独立环境。Windows 已安装 Python 3.11 和 Python Launcher 时可双击 RUN_WINDOWS.bat，脚本会创建本地虚拟环境、安装依赖、试跑并启动单进程正式计时。手动运行方式如下。

```bash
python -m pip install -r requirements.txt
python run.py smoke
python run.py full
```

- smoke 对 problem_030777 的两个不同初态完整求解，预期均为 60 步，reference_mismatches 为 0。结果单独保存，正式计时会重新算这两个任务。
- 可选的 `python run.py check --workers 4` 校验所有初态的哈希、物理体积与第零步柔度，不执行正式计时。
- full 默认仅用一个求解进程，每个进程的常见数值库线程数设为 1。两种方法轮流先算，同一工况的两次求解在同一进程中先后运行。104 个工况的两种初态相同，仍各算一次。若需要六进程并行，改用 `python run.py full --workers 6 --out results_six`。并行计时会受资源争用影响，请保持同一批次配置固定。
- 中断后重复原命令即可，整对完成后保存，未完成的工况从第零步重算。独立重复实验请用 `python run.py full --out results_repeat2` 等新目录。请勿同时往同一目录运行两个任务。
- 正式运行前关闭其他高负载程序。运行期间不要切换电源模式。安装依赖后，求解完全离线。

## 结果回传

正式结果默认写入 results_full。建议压缩整个目录回传，其中包含以下文件。

| 文件 | 用途 |
|---|---|
| environment.json | 主机名散列、CPU、系统、Python、NumPy、SciPy、进程数、线程设置与输入校验值 |
| results.csv | 全部 600 项的工况、方法、秒数、步数、收敛状态、初末柔度和历史记录一致性 |
| summary.json | 两种方法的平均求解时间、平均收敛时间、收敛数、共同收敛样本数和配对节时 |
| pair_*.json | 每个工况的两次独立结果，用于断点续跑 |

mean_all_seconds 含收敛和达到 500 步上限的工况。mean_converged_seconds 只计本方法收敛的工况，只用于辅助分析。common_mean_seconds_saved_by_skill 在双方均收敛的工况上计算 F 用时减去 F + skill 用时，正值表示节省。all_mean_seconds_saved_by_skill 对全部工况计算同一差值。请先核对 pairs 为 300 及 reference_mismatches。不同平台的浮点误差可能改变停止步，差异会保留在 CSV 中，未按历史步数强行停止。

## 输入和计时范围

inputs.npz 内 x0 的形状为 (300, 2, 4096)，第二维按 F、F + skill 排列，使用 float64 设计变量。force 和 fixed 是同工况两种方法共用的外力向量与约束自由度掩码，volume 为目标体积分数，names 为工况编号。manifest.csv 给出顺序、工况组、动作、初态校验值与历史参考成绩。初态来自冻结轨迹中的 x0，problem_030237 的第二份初态取自原始动作输入。每份均经原记录的设计场 SHA-256 核验。原始工况来源为 https://zenodo.org/records/21893871 。

求解器沿用项目的 64 × 64 平面应力 SIMP、密度过滤、SciPy SuperLU、可行侧二分更新与连续窗口收敛判据。每个进程单独预热。从第零步有限元分析前开始计时，到首次满足停止条件或第 500 步结束。计入迭代期间的检查，不计读取输入、建立网格和过滤器、预热、模型推理、历史成绩核对、结果写盘或进程排队。与历史批次的磁盘日志开销可能不同，请使用本包新测的两列时间做同机比较。

历史参考值为 F 平均 189.7133 步、288 个工况收敛，F + skill 平均 185.7033 步、290 个工况收敛。
