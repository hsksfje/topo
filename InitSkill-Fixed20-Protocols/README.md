# Fixed20 × P1–P5 · 蒸馏、ID300 选型与消融

先按 **P1 → P2 → P3 → P4 → P5**，每个协议先 F1 再 F2。每个设置独立蒸馏 P0，使用 Valid100 选版，在固定 Train200 回跑，最多更新四轮。冻结后本次只跑 **ID300**。程序按全部 300 题的平均封顶 OC 步数选出一个赢家，再运行首批和第二批消融。相同分数按编号排序。最终柔度、收敛率及 FE 开销随报告列出。

- F1：Fixed20 用于离线证据；在线菜单是 PG1、COARSE30 与应力轨迹。
- F2：共享离线历史证据，线上额外提供由当前工况计算的 COARSE80。
- 步数口径：真收敛取实际细网格 OC 步数，截尾、数值失败或无合法候选记 500。赢家的 30 步只计一次。最终柔度在同题双方真收敛的有效配对上比较。C501 与总等效 FE 单独报告。
- Valid100 以全量封顶步数、相对 Uniform 的最终柔度与真收敛数、相对父版的真收敛及配对覆盖验收。有效终点数量单列报告。无接纳版时结果注明 S0 回退；涉及未接纳 P0 的消融记为缺失。

| 协议 | 生成 | 筛选 | FE 可见性 |
| :-- | :-- | :-- | :-- |
| P1 | 三次顺序提案 | 最小 C30 | 后轮看已有的 30 步真实 FE |
| P2 | 一次单解 | 直接求解 | 首轮无候选反馈 |
| P3 | 一次提三份 | 最小 C30 | 先提交三份，之后程序试算 |
| P4 | 一次提三份 | 最小 C0 | 先提交三份，之后程序只算初始 FE |
| P5 | 三次顺序提案 | 最小 C0 | 后轮看已有的初始 FE 与空间摘要 |

## 1. 下载

需要 Git 和 **64 位 Python 3.11**。Linux、macOS、Windows PowerShell 均从同一分支下载：

~~~bash
git clone --depth 1 --single-branch --branch trajectory-skill-fixed20-protocols https://github.com/hsksfje/topo.git topo-fixed20
cd topo-fixed20/InitSkill-Fixed20-Protocols
~~~

也可在 GitHub 切换到该分支，从 **Code → Download ZIP** 下载后进入同名实验目录。

## 2. 建环境和配置 API

Linux／macOS：

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Windows PowerShell：

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

在另一台设备上私下复制你已有的 **.env.zj**，例如存为实验目录中的 .env.zj，或存在目录外并通过 --env-file 传绝对路径。仓库只提供 .env.example 占位文件。后续 PowerShell 命令把 python 换成 .\.venv\Scripts\python.exe。

生成与教师默认同为 **DeepSeek Flash 4.1（deepseek-v4-1-flash-261017）**，请求启用思考且 reasoning_effort 为 **low**。正式命令显式传入 --env-file .env.zj 即可。若另有同型号的方舟端点标识，先核对它对应同一模型；常规使用保持默认标识。

## 3. 准备与可选试跑

下面示例均在实验目录执行。用不同的输出目录区分 smoke 与正式实验。

~~~bash
python matrix.py verify --out runs/formal
python matrix.py smoke --out runs/smoke --cpu-workers 4 --case-workers 8
~~~

- verify 校验随包文件并建立 1,000 工况的训练索引，零 API、零 FE。
- smoke 用两题和本地模拟模型走通五种协议、ID300 选型和消融，并调用真实数值求解器。smoke 成绩不用于研究结论。

## 4. 正式运行顺序

想自动按顺序完成屏选和两批消融：

~~~bash
python matrix.py all --out runs/formal --env-file .env.zj
~~~

也可分三次运行：

~~~bash
python matrix.py screen --out runs/formal --env-file .env.zj
python matrix.py ablate-first --out runs/formal --env-file .env.zj
python matrix.py ablate-second --out runs/formal --env-file .env.zj
~~~

1. **screen**：完整跑 P1–P5 × F1/F2 的训练与 ID300。阶段结束看 runs/formal/screen/results.csv 和 runs/formal/selection.json。
2. **ablate-first**：自动读取 selection.json。用赢家的冻结 Skill 运行固定三参考、三次请求、30 步的 Skill × 显示／隐藏 FE 四臂。若赢家来自其他协议，报表标注这是将赢家 Skill 放到统一 P1 框架的对照。另在赢家自己的协议比较 S0、接纳的 P0、最终版，Valid100 的逐轮结果在 versions/ 下。
3. **ablate-second**：按赢家的候选协议分别移除 Fixed20 证据、移除 Train200 闭环证据，重新蒸馏 P0。用固定首候选做直跑对比，并从相同的 30 步候选池做 C18/C30 重选。若赢家采用 C0 或单解，30 步池由其固定首候选构造，结果明确标记为补充诊断。

中断后重复原命令与输出目录。已完成的候选、参考场、检查点和 API 回执会复用。改变模型、轮数或实验代码时使用新正式目录。仅重试失败的教师任务可加 --retry-teacher。没有必要同时启动多个 P 组。

### CPU 和 API 并行

默认探测系统可用 CPU 配额，按可用逻辑 CPU 开 FE 进程，Windows 进程池上限为 61。工况线程默认至少 8，通常是 CPU 进程数的 2 倍。数值库每个进程使用一个 BLAS 线程，避免嵌套争抢 CPU。P1–P5 顺序运行，同协议内不同工况并行，单题的顺序反馈始终按因果顺序执行。

例如另一台设备可用 32 个逻辑 CPU，可指定：

~~~bash
python matrix.py all --out runs/formal --env-file .env.zj --cpu-workers 32 --case-workers 64 --teacher-workers 8 --api-interval 1
~~~

若内存或 API 限制成为瓶颈，调整对应并行度或 API 请求间隔，保留原输出目录可续跑。

## 5. 包内数据、文件与输出

| 路径 | 内容 |
| :-- | :-- |
| experiment_outputs/train1000/multiref_history.zip | 已有 1,000 题多参考历史数值结算及可用主／备配方 |
| experiment_outputs/train1000/fixed20.json.gz | 已有 Fixed20 全部 20,000 条轨迹的逐题终点、状态、停止步及短程指标 |
| experiment_outputs/train1000/curves/ | 每个固定方法的完整逐步柔度曲线，数组索引 0 对应初始 FE |
| experiment_outputs/train1000/representative_density0.json.gz | 典型同题正反例中的第 0 步密度摘要，供离线蒸馏 |
| data/ | Train1000、Valid100 和 ID300 的清单、物理输入与已有参考场缓存 |
| matrix.py、protocols.py | 矩阵排程和五种生成／反馈协议 |
| experiment.py、numerics.py | 候选渲染、C0／C30 试算与筛选、OC 检查点和续跑计账 |
| capped.py、skill_updates.py、prompts/en/ | 全量封顶步数、约束验收、配对证据、教师提示与规范化 Patch |
| runs/formal/F1、F2/ | 每套方案的 Train200、Valid100、版本和 ID300 输出 |
| runs/formal/screen/、selection.json | 十套 ID300 汇总与最小平均迭代数赢家 |
| runs/formal/ablation/ | 去除证据源的 P0 实验与第二批汇总；其余赢家消融目录位于赢家的运行目录 |

Fixed20 完整曲线随包提供，教师主流程从压缩索引和代表性摘要取证。训练历史终点不当作真实 FE 反馈。旧 Train200 的提示、菜单或反馈协议不同的生成轨迹需要在新版重跑。已预计算的参考场与同运行中的统一基线可以共用。正式运行软件暂不包含 OOD300、CR300 调度入口。
