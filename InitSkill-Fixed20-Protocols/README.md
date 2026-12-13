# Fixed20 × P1–P5 · 蒸馏、ID300 选型与消融

先按 **P1 → P2 → P3 → P4 → P5**，每个协议先 F1 再 F2。每个设置独立蒸馏 P0，使用 Valid100 选版，在固定 Train200 回跑，最多更新四轮。冻结后本次只跑 **ID300**。开发侧消融使用 F1-P1，与 ID300 赢家筛选独立。程序按全部 300 题的平均封顶 OC 步数选出一个赢家，再按赢家的原生协议运行 ID300 消融。相同分数按编号排序。最终柔度、收敛率及 FE 开销随报告列出。

- F0：用原多参考 Train1000 归档和当前协议的 Train200 闭环单独蒸馏。在线使用 PG1、COARSE30 与应力轨迹。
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

生成与教师默认同为 **DeepSeek Flash 4.1（deepseek-v4-1-flash-261017）**，请求启用思考且 reasoning_effort 为 **low**。在线生成和教师请求的单次输出上限统一为 **16,384 tokens**，截断后的重试也使用同一上限。正式命令显式传入 --env-file .env.zj 即可。若另有同型号的方舟端点标识，先核对它对应同一模型；常规使用保持默认标识。

## 3. 准备与可选试跑

下面示例均在实验目录执行。用不同的输出目录区分 smoke 与正式实验。

~~~bash
python matrix.py verify --out runs/formal
python matrix.py smoke --out runs/smoke --cpu-workers 4 --case-workers 8
~~~

- verify 校验随包文件，建立 1,000 工况的训练索引，并安装 ID300 的三参考场及 900 条固定基线结果，零 API、零 FE。
- smoke 用两题和本地模拟模型走通五种协议、ID300 选型和消融，并调用真实数值求解器。smoke 成绩不用于研究结论。

## 4. 正式运行顺序

一次跑完开发侧消融、ID300 筛选和赢家消融：

~~~bash
python matrix.py all --out runs/formal --env-file .env.zj
~~~

分三次运行：

~~~bash
python matrix.py ablate-train --out runs/formal --env-file .env.zj
python matrix.py screen --out runs/formal --env-file .env.zj
python matrix.py ablate-id300 --out runs/formal --env-file .env.zj
~~~

| 命令 | 数据 | 执行内容 |
| :-- | :-- | :-- |
| `ablate-train` | Train1000、Train200、Valid100 | F1-P1 下比较 S0 与 P0、完整 P0 与分别去掉 Fixed20 或 Train200 闭环证据的 P0、完整 P0 与多轮更新后的冻结版。另固定同一 Skill，比较仅首轮、仅反馈轮、三轮都注入。验收和报表用 Valid100 |
| `screen` | Train1000、Train200、Valid100、ID300 | 按 P1–P5 × F1/F2 运行。输出十组 `screen/results.csv` 和赢家 `selection.json` |
| `ablate-id300` | ID300 | I1–I5。先比较赢家冻结 Skill、裸 LLM、适用的 S0 和显示／隐藏 FE；再在适用时做固定首解和同池 C0/C18/C30 重排，并比较同一 Skill 下 COARSE80 的有无 |

只想先跑 ID300 首批，或首批完成后续跑第二批：

~~~bash
python matrix.py ablate-id300-first --out runs/formal --env-file .env.zj
python matrix.py ablate-id300-second --out runs/formal --env-file .env.zj
~~~

P2 赢家执行 Skill 和参考菜单对照。P3、P4 的方案在任何 FE 反馈前生成，因此显示／隐藏 FE 只适用于 P1、P5。隐藏组复用对应显示组的第一份配方和前缀，后续请求只看前序配方。重排固定真实候选池与历史请求，补算缺失的 FE 和终局。筛选的模拟部署成本与实际补算 FE 分开列出。共同 ID300 承担筛选与诊断两种用途，汇报时标明。

中断后重复同一命令和输出目录。已完成的候选、参考场、检查点和 API 回执可复用。上一发布版 `38172c7` 的运行目录及兼容的历史运行目录在模型、轮数和数据一致时可直接续跑。更早的 `107cf00` 的 `screen` 缓存也可复用。已经克隆分支的设备，在仓库中执行 `git pull --ff-only`，再按上面的新版命令从原 `--out` 继续。命令中的 `--rounds` 若曾显式设置，续跑时使用同一个值。切换模型或实验参数时使用新正式目录。失败教师请求需要重开时可加 `--retry-teacher`。

### 补跑 F0 · 无 Fixed20 专项归档

在与 F1/F2 相同的 `--out` 上执行以下命令。可以先跑 F0，也可以在原有十组之后补跑。原有十组的筛选和赢家继续通过 `screen` 和 `selection.json` 管理。

~~~powershell
git pull --ff-only
.\.venv\Scripts\python.exe matrix.py screen-no-fixed20 --out D:\tf --env-file .env.zj --setting-workers 2
~~~

Linux 或 macOS 使用激活环境后的 `python`，并传入本机原有的输出目录。Windows 示例用 `D:\tf` 缩短路径。若原输出在长路径下，先将旧目录整份复制过去，再用短路径续跑。

F0-P1 至 F0-P5 各自从 S0 重新提取经验、蒸馏 P0、在 Valid100 验收并更新最多四轮，最后冻结并测 ID300。保留原有多参考归档和当前协议的 Train200 闭环，只移除 Fixed20 专项归档。原多参考归档本来含有的 COARSE80 历史轨迹继续保留，在线菜单仍只有三参考。同一协议可复用 F1 的裸 LLM、S0、固定基线和参考场。若已有 F1 使用旧输出预算，按历史结果解释该组对照。

- `F0/P1` 至 `F0/P5` 保存各自的 Skill、验收和逐题结果。
- `screen_no_fixed20/results.csv` 汇总五组 F0，`screen_no_fixed20/selection.json` 只在 F0 内排序。
- `fixed20_comparison/results.csv` 合并当前已完成的 F0/F1/F2 成绩。F1 可用时，F0 行的 `f0_minus_f1_mean_T` 为同协议 F0 减 F1 的平均封顶 OC 步数。

可用 `python matrix.py smoke-no-fixed20 --out runs/smoke_f0 --setting-workers 2` 做两题离线预检。正式 `all` 仍执行原 F1/F2 流程，F0 用独立命令补跑。

### ID300 数值缓存

发布包直接带上旧 C18/R4 实验中已跑完的 300 题三参考场（PG1、COARSE30 和应力轨迹），以及同一求解器下的 Uniform、COARSE30 原样、固定等权融合三臂结果，各 300 条。打包时逐题检查工况、输入文件哈希、网格与求解配置、初态和终局，重新按 FE 轨迹核对等效 FE 与 C501。发布包保留三参考密度和固定臂结果记录。训练仍从 Train1000 和 Train200 取证。

`verify` 和 `screen` 自动安装已校验的缓存，已有运行结果保留。第一次安装时日志显示各 300 条；再次安装时新文件数为 0。F2 的 COARSE80 扩展菜单仍由程序在当前工况按需构造，并在 F2 各协议间共享。LLM 候选试算和后续 OC 继续按对应协议运行。固定臂的 FE 开销仍按原实际计算量记账。

### CPU 和 API 并行

默认探测系统可用 CPU 配额，按可用逻辑 CPU 开 FE 进程，Windows 进程池上限为 61。工况线程默认至少 8，通常是 CPU 进程数的 2 倍。数值库每个进程使用一个 BLAS 线程。

`screen --setting-workers 2` 同时运行两个 F1/F2 × P1–P5 设置，参数也可取 3 或 4，默认 1。设置按 P1/F1、P1/F2、P2/F1、P2/F2 的顺序入队，先完成的设置先写入汇总。各设置共用同一 FE 进程池、API 限速器和已生成的参考场。单题的顺序反馈以及同一设置内的蒸馏、Valid100 验收和冻结仍按原流程执行。十组都结束后才选赢家。

另一台设备有 32 个可用逻辑 CPU 时，例如先跑两个设置：

~~~bash
python matrix.py screen --out runs/formal --env-file .env.zj --setting-workers 2 --cpu-workers 32 --case-workers 64 --teacher-workers 8 --api-interval 1
~~~

`--case-workers` 与 `--teacher-workers` 是共享的工况和教师线程预算，筛选会按并行设置数平分。上例每个设置最多 32 个工况线程和 4 个教师线程。改为 `--setting-workers 4` 时，各为 16 和 2。FE 进程仍合计 32 个，`--api-interval` 仍限制整次运行的请求启动频率。实际加速取决于 FE 利用率、API 响应和配额。使用一个命令管理同一 `--out` 的并行任务；中断后可在原目录换并行度续跑。给 `all` 传同一参数时，它只并行其中的 `screen` 阶段。

## 5. 包内数据、文件与输出

| 路径 | 内容 |
| :-- | :-- |
| experiment_outputs/train1000/multiref_history.zip | 已有 1,000 题多参考历史数值结算及可用主／备配方 |
| experiment_outputs/train1000/fixed20.json.gz | 已有 Fixed20 全部 20,000 条轨迹的逐题终点、状态、停止步及短程指标 |
| experiment_outputs/train1000/curves/ | 每个固定方法的完整逐步柔度曲线，数组索引 0 对应初始 FE |
| experiment_outputs/train1000/representative_density0.json.gz | 典型同题正反例中的第 0 步密度摘要，供离线蒸馏 |
| data/ | Train1000、Valid100 和 ID300 的清单、物理输入与已有参考场缓存 |
| data/id300_numeric.zip、data/id300_numeric.sha256 | 300 题三参考密度和 900 条固定基线结果，以及缓存校验值 |
| id300_cache.py | 用历史纯数值轨迹核对、打包和安装 ID300 共用缓存 |
| matrix.py、protocols.py、ablations.py | 矩阵排程、五种生成／反馈协议、两阶段消融与成对报表 |
| experiment.py、numerics.py | 候选渲染、C0／C30 试算与筛选、OC 检查点和续跑计账 |
| capped.py、skill_updates.py、prompts/en/ | 全量封顶步数、约束验收、配对证据、教师提示与规范化 Patch |
| runs/formal/F0、F1、F2/ | 每套方案的 Train200、Valid100、版本和 ID300 输出 |
| runs/formal/screen/、selection.json | 十套 ID300 汇总与最小平均迭代数赢家 |
| runs/formal/ablation/development/distillation/ | T1–T4。含每次教师提案的验收与逐轮开销、证据量、聚合指标和成对对照 |
| runs/formal/ablation/development/skill_placement/ | T5 的四组注入位置对照 |
| runs/formal/ablation/id300/{first,pool,menu}/ | ID300 赢家原生协议的 Skill／FE、首候选与固定池重排、参考菜单对照。各目录含 results.csv 和成对 contrasts 的 comparisons.csv |

Fixed20 完整曲线随包提供，教师主流程从压缩索引和代表性摘要取证。训练历史终点不当作真实 FE 反馈。旧 Train200 的提示、菜单或反馈协议不同的生成轨迹需要在新版重跑。已预计算的参考场与同运行中的统一基线可以共用。正式运行软件暂不包含 OOD300、CR300 调度入口。
