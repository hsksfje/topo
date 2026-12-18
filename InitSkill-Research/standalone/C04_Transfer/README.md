# ID300、OOD300、CR300 迁移复测与无 skill 消融

[下载独立压缩包](https://github.com/hsksfje/topo/raw/main/InitSkill-Research/standalone/C04_Transfer.zip)。解压到短路径，例如 C:\topo。包含每组 300 个工况的载荷、约束、体积分数和任务清单，以及冻结公式、skill、区域编辑代码与求解器。输入按工况在目标机器上生成。在线组需要用户本机的 Ark 权限与费用预算。未包含密钥、预制决策或任何新实验成绩。

## 安装和检查

以下命令在解压后的 C04_Transfer 目录运行。建议使用 64 位 Python 3.11 或 3.12。Windows PowerShell 可用下列命令创建独立环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py smoke id --workers 1
.\.venv\Scripts\python.exe run.py smoke ood --workers 1
.\.venv\Scripts\python.exe run.py smoke cr --workers 1
```

后续示例中的 python 指向安装了上述依赖的解释器。在 Windows 未激活时可替换为 .\.venv\Scripts\python.exe。Linux 可执行 `python3.11 -m venv .venv`、`source .venv/bin/activate` 和 `python -m pip install -r requirements.txt`。

- verify 仅校验指定集合的 300 个工况和 900 个物理文件，例如 `python run.py verify cr`。
- smoke 在上述核验后对首个工况构造离线初态，并各做两步细网格更新，不调用 API。检查 runs 下对应的 cases 子目录及 results.csv。分布外首例的粗网格支承约束线性相关，会明确标为初始化失败。
- 正式实验使用 run。每组独立记录结果，smoke 的数据不会被正式实验复用。

## 选择实验

| --panel | 方法（均额外计算 Uniform 作为柔度基准） | 每个数据集计划在线决策数 |
|---|---|---:|
| offline（默认） | 几何连线、应力方向、粗网格、等权融合、F | 0 |
| blind | F、F + LLM（无 skill） | 300 |
| paired | F、F + LLM（无 skill）、F + skill | 600 |
| six | 五种离线方法和 F + skill | 300 |
| all | six 加上 F + LLM（无 skill） | 600 |

在线使用 Ark 的 deepseek-v4-1-flash-261017，需本机可访问该模型。将 `MODEL_API_KEY=你的实际密钥` 写入包外的本地文本文件，例如 C:\keys\.env.zj。默认只访问官方 Ark HTTPS 地址。请勿上传密钥。线上发送工况摘要、动作说明与相应指引，不发送求解轨迹或结果。每次决策最多尝试四次，格式修复和重试可能增加费用。进程间不共享限流器，遇到服务限流时减少并发并使用新输出目录。每个在线组单独记录调用和令牌。

**推荐组合**　ID300 做同批消融，OOD300 和 CR300 一次覆盖六种方法与无 skill 对照。三行依次运行，共计划 1,800 次在线决策。不要同时重复运行 all 和 six。

```powershell
python run.py run id  --panel paired --workers 6 --env-file C:\keys\.env.zj
python run.py run ood --panel all    --workers 6 --env-file C:\keys\.env.zj
python run.py run cr  --panel all    --workers 2 --env-file C:\keys\.env.zj
```

若只要六种方法，后两行用 `--panel six` 替代 all。若只补 ID300 无 skill 组，用 `--panel blind` 替代 paired。仅计算离线对照可直接执行 `python run.py run ood --panel offline --workers 6` 或 `python run.py run cr --panel offline --workers 2`。不同面板分目录保存，各自独立计算。CR300 每个工况为 256×256 网格，计算量大，建议用本机磁盘并留足数十 GB 空间，优先使用短路径和较少进程。并发配置不同的集合之间不作秒数排名。

## 无 skill 实验设计

1. 按同一物理组配对，直接使用冻结的 F 及其初始摘要。F 组不调用模型。两个在线组都从 F 开始，分别发起独立请求，交替谁先请求。所有决策均在该工况终态求解前完成。无组间答案共享或测试反馈。
2. 两组使用相同的模型、低推理强度、温度 0.2、初始输出预算 4,400 tokens、截断后预算 6,800、输出格式及重试逻辑。无 skill 组只移除 skill.md 从 Diagnose F 到 Execution 之前的策略段，保留共同任务、执行约束、特征定义和动作参数。有 skill 组保留完整策略。参考齐全时有 skill 的系统提示与原 ID300 一致。
3. 每次只选一个动作。保持原解、全局对比度调整、局部补强或材料转移。两组共用体积误差上限 1e−8、密度边界、已连接载荷保护、支承和载荷邻域保护及 3% 材料移动上限。非法输出或不可行修改退回 F，区分主动保持、无效输出及校验拒绝。网络或模型错误中止并保留日志，不记为主动保持。
4. 主比较为 F + skill 相对 F + LLM 的配对省步。辅助比较为两种在线组分别相对 F。每组报告全量封顶步数、收敛数、相对 Uniform 的柔度改善、有效配对数、动作计数和耗时。配对统计为左侧方法相对 vs 后方法，正省步表示左侧更快。95% 区间按工况有放回抽样 5,000 次，种子 42。检查净收敛数和平均柔度改善均不下降且平均省步为正。有效终点不完整时不作全量柔度结论。这是一次模型采样，区间不衡量重复调用的波动。
5. 与旧批次对比时，优先使用本包同一批次的 paired 或 all 结果。只跑 blind 并用历史技能结果配对会混入模型服务时间和随机性差异。

## 分布与网格处理

- ID、OOD 均用 64×64，CR 在原始 256×256 网格上构造参考和求解。粗网格分别为 32×32、128×128，先更新 30 步再插值。CR 沿用项目的 CHOLMOD 和滤波半径 10，64 网格半径 2.5。骨架、局部形态学窗口和保护圈维持原单元数，物理作用尺度随分辨率改变。此设置检验固定规则的直接迁移。
- 标准 F 的几何、粗网格、应力权重为 0.55、0.30、0.15。某个参考无法构造时，独立方法保留失败并按 500 步记账。等权融合对可用场求均值，F 对剩余原权重归一化，两个在线组共享该初态。结果以 missing_refs 和 formula_variant 标识。请分别查看 complete_refs 和 missing_refs。all 是包含降级处理的完整流程，不能当作每例都使用完整三参考 F 的成绩。
- 初态冻结后独立求解，最多 500 步，最早第 60 步收敛。不同方法即便初态相同也分别计算。计时取求解轨迹的秒数，包含运行中检查点开销，不含初态构造及 API；与独立 ID300 纯计时包的记录口径不同。无有效终点或计时的工况不填零。

## 续跑与结果回传

中断后在同一机器、相同配置下重复原命令。完整工况按 results.json 恢复，未完成的工况可复用已存决策与检查点。API 失败后先核对密钥和账户再续跑，失败请求将归档并重新请求。新一轮试验可指定 `--out C:\topo\repeat2`。本机保留 cases 下的初态、历史、终态和决策日志。

正式任务完成后回传 runs 下生成的 **id_paired_run.zip、ood_all_run.zip、cr_all_run.zip**（按实际面板命名）。每包仅包含 config.json、results.csv、summary.json。检查各方法 n 为 300，查看初始化失败、数值失败、达到上限以及共同有效配对数。请勿打包本机密钥或原始 API 请求目录。
