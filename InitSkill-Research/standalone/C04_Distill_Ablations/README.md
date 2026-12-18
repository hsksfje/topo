# C04 两阶段蒸馏消融实验

[下载完整运行包](https://github.com/hsksfje/topo/raw/main/InitSkill-Research/standalone/C04_Distill_Ablations.zip)。包含论文表 11 的三项必做实验及一项可选实验。无需原仓库和 GPU。正式运行会调用付费 Ark API，离线检查不需要密钥。

## 在 Windows 上开始

解压到短路径，例如 C:\ab。进入 C04_Distill_Ablations，在 PowerShell 中执行。使用 64 位 Python 3.11 或 3.12。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py test_offline.py
& $py run.py check --workers 6
& $py run.py smoke --single --workers 2
```

test_offline.py 使用本地模拟响应核查 22 个教师请求和三种在线指引，不访问 API。check 验证输入文件并重建参考公式及摘要。打包机的 Dev200 固定初态、ID300 固定初态与模型输入摘要分别匹配 200、300 和 300 份归档。浮点运算可能造成跨平台哈希不同，若摘要不匹配，先核对依赖与输入。smoke 用固定测试数据跑两个验证工况和两个复测工况，各更新两步，仅用于检查流程，结果独立保存。

## 正式运行

在包外的本机文本文件中填写一行 `MODEL_API_KEY=实际密钥`，例如 C:\keys\.env.zj。需要有权使用火山方舟 deepseek-v4-1-flash-261017。程序仅使用官方 Ark HTTPS 地址，上传相应组的训练摘要、案例或当前初态摘要。不要把密钥放入 Git 仓库或回传包。

以下命令任选一条，推荐第一条。多条命令分目录独立运行，会重复求解和计费。

```powershell
# 四项全跑
& $py run.py run --single --workers 6 --env-file C:\keys\.env.zj

# 仅三项必做
& $py run.py run --workers 6 --env-file C:\keys\.env.zj

# 只跑第一阶段两项
& $py run.py run --stage one --single --workers 6 --env-file C:\keys\.env.zj

# 只跑第二阶段两项
& $py run.py run --stage two --workers 6 --env-file C:\keys\.env.zj
```

Linux 可用 `python3.11 -m venv .venv`，然后执行 `source .venv/bin/activate` 和 `python -m pip install -r requirements.txt`。正式完整运行示例为 `python run.py run --single --workers 6 --env-file /path/to/.env.zj`。

| 运行范围 | 教师请求 | 在线决策 | 默认回传文件 |
|---|---:|---:|---|
| 全四项 | 22 | 900 | runs/run_both_single.zip |
| 三项必做 | 21 | 900 | runs/run_both.zip |
| 阶段一含可选项 | 7 | 0 | runs/run_one_single.zip |
| 阶段二 | 15 | 900 | runs/run_two.zip |

请求数按一次成功估算。格式修复、截断和网络重试可能增加调用，单次决策每轮最多四次尝试。进程数也影响在线并发。正式启动后可沿用原命令续跑，完成的请求和求解按目录缓存，未完成的求解从头计算。终止于接口错误时先核对余额、权限及限流，原命令重试会保存失败记录并重新请求。变更配置、独立复跑时另设 `--out C:\ab\repeat2`。不要同时运行同一个输出目录。切换 PowerShell 会话后需重新设置 $py。

## 实验设计

两阶段独立评价。阶段二始终从论文原始 F 出发，不使用阶段一消融生成的公式。教师与在线模型采用 low 推理强度及 0.2 温度。测试集结果不返回教师。控制组与消融组在本次运行中重新生成，原论文的固定 F 另列为参考，不能预设新生成版本会复现旧成绩。

| 论文机制 | 受控比较 | 具体操作 |
|---|---|---|
| 历史轨迹统计证据，必做 | history 对 no_history | 两组各生成三种方向。完整组读取原 792 个工况的统计及归纳观察。消融组不读历史证据或学习概率表，16 档概率由教师从物理先验估计。分别在同一 Dev200 验证选优。 |
| 多候选生成与筛选，可选 | history 对 single | 单独请求一次，事先固定第三个方向（局部融合），保留历史证据。生成后直接冻结，不参与验证排名。该对照联合改变候选数量、探索方向及筛选机会。 |
| 动作求解经验，必做 | reviewed 对 no_actions | 无经验组仅凭任务、特征定义和动作规范直接生成七段英文指引，教师不读取历史动作、案例、收益或统计。在线仍使用该指引。 |
| 反例与全量统计复核，必做 | reviewed 对 positive_only | 六个主题各使用相同的 16 份加速正例。仅正例组直接合成，完整组另读同一工况备选结果、匹配反例和 300 例统计再复核。两组共享正例归纳。 |

第一阶段的三种方向为骨架增强、保留概率、局部融合。单候选在获知新验证得分前独立生成。验证时按平均封顶步数升序、收敛数降序、相对均匀初态的柔度改善降序选择，仍并列时按提案序。Dev200 的均匀初态参照来自归档，ID300 重新求解均匀初态。阶段一 ID300 关闭在线编辑。单候选只代表一种预先指定的方向，宜通过多次独立复跑考察生成波动。

第二阶段共享同一冻结 F 和同一工况初始摘要。三版指引共用生成模板、英文格式检查、动作参数、3% 材料移动上限、体积及连通性校验。按工况轮换在线组顺序。三组都先做决策，再求解；不使用后验选优。主动保持、无效输出和校验回退分别记录。网络故障不会被默记为保持。新指引由程序自动校核格式与执行安全，不重做论文原先的人工英文编辑和中文翻译。此处的 no_actions 仍然有 skill。若要检验在线完全移除 skill，请使用另一个 [迁移及在线消融包](../C04_Transfer/README.md)。

## 产物与评价

- data/archive.npz 收录 Dev200 和 ID300 的 500 组物理输入、1,500 个参考初态、300 个冻结 F 初态和 Dev200 均匀初态柔度。data 还包括实际教师证据、正例与复核材料。只需这些归档，无需补跑训练历史。
- candidates.json、selected.json 和 dev.csv 保存候选、验证排名和入选公式。三个英文 Markdown 文件保存重新蒸馏的指引。stage1.csv、stage2.csv 保存 ID300 逐例结果。summary.json 汇总统计。各组未收敛按 500 步计，缺失不补零。完全相同的初态复用同工况求解结果，本包用于评估步数和质量，不能据此计算实际速度。
- 配对省步 steps_saved 为比较组减完整组，正数有利于完整组。CI95 按同工况有放回重抽样 5,000 次，种子 42。net_convergence 和 gain_delta_pp 为完整组减比较组，后者以百分点计。阶段二同时列出各组相对 F 的结果、减速比例、最大增步和失去收敛数。meets_joint_rule 表示平均省步大于零且收敛数和柔度改善均未下降，不表示统计显著。区间只反映工况抽样波动。
- 只需回传最终自动生成的 ZIP。完整原始请求、响应和缓存留在本机。不要上传本地密钥。
