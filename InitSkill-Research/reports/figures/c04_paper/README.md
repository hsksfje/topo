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

## 设计域及工况样本

用 diagrams.net 打开 design_domain.drawio、dataset_examples.drawio 和 dataset_transfer.drawio。网格、箭头、支承、标注均为独立对象。灰度图是从求解器导出的终态密度，作为 PNG 嵌入。手动修改后可在 draw.io 直接导出同名 PDF。

在本目录执行 `python sample_plot.py`（NumPy、PyMuPDF）可用 sample_cases.json 和 sample_density.npz 重建三份 draw.io 文件，并从其 XML 导出 PDF 和 PNG。此操作会覆盖手工编辑。sample_cases.json 中 original 为清单字段，load 和 support 每行依次为两个节点下标和两个分量。密度矩阵第一行对应底边。

dataset_counts.csv 含四组共 1900 个工况。load_run 和 support_run 分别表示水平、竖直或对角方向有至少三个连续受力或支承节点。sample_extract.py 用于从完整项目归档重新提取，依赖 standalone 中的物理数据、output 中的训练轨迹与划分、fixed20_selector_evolution_v2 下的 ID 和 OOD 均匀初态记录，以及 C04_UNIFORM_CR 指向的 CR300 均匀初态求解输出目录。仅重绘无需这些归档。

样本图只采用 Uniform 收敛解。按图中每行从左到右的顺序，sample_cases.json 中的 key 对应 sample_density.npz 内同名数组，step 是收敛步。抽取时逐单元核对初始设计变量和物理密度均为目标体积分数，排除到 500 步仍未收敛的记录。训练集取 U.npz 的 rho_stop，ID300 与 OOD300 取 U/state_final.npz 的 density，CR300 取 uniform/result.json 指向的收敛步检查点的 density。对 CR300 仅补算示例候选，不用于估算全组性能。

在完整项目内使用 standalone/InitSkill-C04-CR300 的 Python 环境运行 `python sample_uniform_cr.py` 可单独复算图中三例高分辨率样本。该脚本调用原始求解器，无需大模型。默认输出为项目的 output/c04_sample_uniform_cr，已有求解结果将被复用。如需从头计算，可通过 C04_UNIFORM_CR 指定新的空目录。

从几何连线法示例切换到 Uniform 时，ID300 的 030445、030190 和 CR300 的 000538 到第 500 步仍未收敛，分别改用 030708、030609、000421，受力节点数保持不变。CR300 共补跑六个候选（原三例及按既有基线收敛情况选出的三例备选），优先展示原工况。000158 和 000538 从检查点续跑，收敛步数按优化轨迹计算，重复计算的步不计入图中样本的迭代步数。示例不用于计时或方法排名。

## ID300 配对计时

执行 `python timing_pairs.py` 可核对 ID300_Timing_Results.zip 与 paired.csv，复算 300 对平均节时和 95% 区间（NumPy default_rng，种子 42，重抽样 5000 次）。若项目内有 standalone/C04_ID300_Timing，还会校验程序和输入哈希及逐工况参考值。audit_times.py 对 fixed 和 F + skill 使用此批结果覆盖 times.csv 的旧计时。
