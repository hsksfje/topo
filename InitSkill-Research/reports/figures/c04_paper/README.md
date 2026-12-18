# 论文复现

在压缩包根目录用 XeLaTeX 编译 C04_TwoStage_Paper.tex 三次，所需图片均已导出为 PDF。流程图附独立的 drawio 和 SVG 文件。原始实验路径及机器可读字段沿用归档标识，论文中固定公式记为 F，在线指引称为 skill，合用时标为 F + skill。

## 用包内数据复算

进入本目录后执行以下命令。需要 Python、NumPy 和 Matplotlib。

- `python verify.py` 核对四种主要方法的结果和三种动作回放。
- `python audit_times.py` 重建 rerun.csv 并打印第 4 章平均求解秒数。每行末三列依次给出收敛数、有效计时数和平均秒数。
- `python plot.py` 重绘 fig0 至 fig6，并输出四种主要方法的 curves.csv。fig4 的历史汇总取自论文主表。fig5 还读取 learned.npz 和 physical.npz，方法顺序以脚本为准。fig6 用 initials.npz 对齐四个工况的物理密度。
- data.npz 中 C、t、z 分别为逐步柔度、封顶步数和收敛标志。四列为均匀初态、粗网格、固定公式及 F + skill。停止后沿用末值。等权融合使用 id300_terminal_metrics.csv 及 fig7_mean_compliance.csv 的 equal_mean 列。两个文件中的其他旧方法不代表本文方法。
- Dev200_cases.csv 记录验证集三种候选的 600 个求解结果，Dev200.csv 是按平均封顶步数排序的汇总。

## 从项目原始归档重新提取

只有原项目的 output 和 standalone 数据齐全时才需要这一步。extract.py 提取四种方法的轨迹，recover.py 回放学习基线并读取初始拓扑，physical.py 同时调用 timing.py 跟踪归档求解时间，summarize.py 从分布外回传包读取粗网格时间。重新提取后再执行上述复算命令。详见根目录的设备核查文档。
