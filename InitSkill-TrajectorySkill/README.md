# 拓扑优化初始化 Skill 蒸馏

先在固定 Train200 跑同协议裸 LLM＋FE 和 S0＋LLM＋FE，再结合 Train1000 的历史轨迹蒸馏 P0。P0 可从新闭环中学习反馈修正。通过验收后在同一面板回跑并更新 Skill，最多四轮。每版先过 Valid100。冻结后用独立 Test300 跑原六组实验和 Uniform 对照。

## 从 GitHub 下载

使用发布分支 `trajectory-skill-train200`。仓库还有其他实验，下面的稀疏克隆只下载本实验目录。也可以打开该分支，选择 **Code → Download ZIP** 后进入同名目录。

```bash
git clone --depth 1 --single-branch --branch trajectory-skill-train200 --filter=blob:none --sparse https://github.com/hsksfje/topo.git
cd topo
git sparse-checkout set InitSkill-TrajectorySkill
cd InitSkill-TrajectorySkill
```

已有本地工作区时，直接进入现有实验目录。

## 环境和输入

Python 3.10–3.12，推荐 3.11。Linux、macOS 和 Windows 都有本地执行入口。建议留出充足磁盘保存 FE 前缀、检查点和 API 回执。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 用 `py -3.11 -m venv .venv` 创建环境，后续把 `python` 换成 `./.venv/Scripts/python.exe`。

`data/` 已带 Train1000、Valid100、历史 ID300 的清单、物理输入，以及 Train1000 的历史轨迹摘要和已预计算的 300 份参考场。默认分层种子会复用固定 Train200 和 Valid100 的参考场。改变抽样种子时，仅重新求解新增工况的参考场。准备阶段复用归档中的固定参考、等权融合和已有裸模型结算与配方。历史记录缺少当时可见的真实 FE 输入时，只用于参考选择和布局编辑。旧 ID300 的候选提示和本实验不同，供历史比较。

正式模型默认走火山方舟 `deepseek-v4-1-flash-261017`（low），教师默认同款。可通过环境变量 `MODEL_API_KEY` 或 `ARK_API_KEY` 提供密钥。也可将 `.env.example` 复制到本地 `.env`，填写密钥，或传入 `--env-file` 指向已有凭据文件。下载包只包含密钥占位文件。

## 从旧实验续跑

已完成两版 P0 的旧设备可以保留 `runs/formal_uniform`，用新目录跑修正版。请先停止旧实验。因为 S0 模板和 P0 的证据来源已变，建议从新版分支重新克隆到另一个目录。

```bash
git clone --depth 1 --single-branch --branch trajectory-skill-train200 --filter=blob:none --sparse https://github.com/hsksfje/topo.git topo-closed-loop
cd topo-closed-loop
git sparse-checkout set InitSkill-TrajectorySkill
cd InitSkill-TrajectorySkill
```

下面是已有 Python 3.11 的 Windows PowerShell 示例。在 Linux 或 macOS 用 `python3.11` 和 `./.venv/bin/python`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py migrate --from-old "D:\旧实验\runs\formal_uniform" --out runs/formal_closed_loop
.\.venv\Scripts\python.exe run.py all --out runs/formal_closed_loop --env-file "D:\凭据\ark.env" --cpu-workers 16 --case-workers 32
```

迁移无 API 请求。源目录可用旧 `runs/formal_uniform` 或解压后包含 `RUN.json` 和 `valid/cases` 的回传目录。迁移继承源模型、教师模型、语言和种子。若无旧目录，可直接用 `all` 创建新运行。选择其他生成模型时在首次配置用 `--model`，此时不复用不同模型的裸组。

| 数据 | 处理 |
| --- | --- |
| 旧 Valid100 Uniform 和裸 LLM＋FE | 同题物理、数值与请求契约匹配时复用，兼容性和数量见新目录 `MIGRATION.json` |
| Train1000、固定 Train200、预计算参考场 | 由随包数据恢复，保留原面板种子 |
| 旧 S0、两版 P0 和决策 | 保留在源目录。新模板的 S0 必须重跑，新 P0 使用新的历史及闭环证据 |
| 旧 165 条经验 | 保留为旧实验记录，新版按修订后的可观测约束和闭环速度目标重新提炼 |

`all` 先补 Train200 裸组和新版 S0 两臂。若想先做这一段，将 `all` 换为 `train-baselines`，完成后检查 `train/baselines/REPORT.md`。随后同一 `--out` 运行 `all`。第一次训练闭环完成后，程序选最多 6 个 S0 的 C30 与收敛成本表现不一致的训练题，离线续跑其余可比较候选。诊断不写回原臂分数，不调用 API。

P0 的历史证据与新闭环分别落在 `evidence/P0/history/` 和 `evidence/P0/closed_loop/`，各自分批提炼、归并，再生成完整候选 Skill。每条规则按「可见条件 → 配方动作 → 例外」保存。程序拒绝常见的终局信号，以及首轮规则中出现的前缀依赖。运行中断后用同一输出目录重复原命令，保留已完成的工况、检查点与回执。

### 从 lessons_000 失败的闭环版本续跑

旧 `runs/formal_closed_loop` 的 schema 为 5 时，用修订版创建新的输出目录。请保留原运行目录，迁移成功后程序会读取原目录的教师请求和回执。下面使用同一份环境和模型凭据，设定 Flash 4.1 low 作为新教师。生成模型继续沿用旧运行，以复用已验证的轨迹。

```powershell
.\.venv\Scripts\python.exe run.py migrate --from-old "D:\旧实验\runs\formal_closed_loop" --out runs/formal_teacher_repair --teacher-model deepseek-v4-1-flash-261017
.\.venv\Scripts\python.exe run.py all --out runs/formal_teacher_repair --env-file "D:\凭据\ark.env" --retry-teacher
```

验证通过的 Train200 裸组、S0 和 Valid100 的 Uniform、裸组、S0 可迁移。已有教师批次按输入指纹复用原模型回执。更换教师只影响后续调用。程序优先从旧失败回复中保留合格经验，再定向修复其余条目。查看 `MIGRATION.json` 的 Train、Valid 计数，及 `evidence/P0/closed_loop/batch_audit/lessons_000.json` 的逐条错误。只有诊断 ZIP 时可分析教师输出，完整 FE 续跑需要原运行目录。

## 本地运行

在 Linux 或 macOS，用 `cp .env.example .env` 建立凭据文件。PowerShell 对应 `Copy-Item .env.example .env`。编辑 `.env` 中的 `MODEL_API_KEY` 后可执行正式阶段。只做验证、预计算或 smoke 时可跳过凭据配置。


```bash
# 校验内置数据，零 API
python run.py verify --out runs/verify

# 离线走完四轮和七组，零 API，FE 使用实际求解器，每个集合两题
python run.py smoke --out runs/smoke --cpu-workers 2 --case-workers 4

# 整理 1000 份历史证据并锁定 200 题，零 API
python run.py prepare --out runs/local --language en

# 可提前并行生成固定 Train200 和 Valid100 的参考场，零 API
python run.py precompute --out runs/local --cpu-workers 6

# 跑 Train200 双基线、蒸馏 P0 和完成 Valid100 首版验证
python run.py initial --out runs/local --cpu-workers 6 --case-workers 12

# 复用已生成的初版和验收结果，执行通过版本的回跑与后续更新
python run.py evolve --out runs/local --cpu-workers 6 --case-workers 12

# 或一次跑到冻结。提供 Test300 输入时，冻结后自动跑七组
python run.py all --out runs/local
```

正式 Test300 以独立清单和输入为准。正式独立 Test300 尚需提供数据，内置历史 ID300 用于离线 smoke。清单为 300 行 JSONL，字段和资产路径约定与 `data/manifests/test_id300.jsonl` 相同。按物理分组、实际输入摘要和工况 ID 检查与 Train1000、Valid100、历史 ID300 的重叠。用下面任一方式传入物理输入。

```bash
# 已有解压好的数据目录
python run.py test --out runs/local --test-manifest /path/to/test300.jsonl \
  --test-root /path/to/dataset --cpu-workers 6 --case-workers 12

# 或已有物理数组的 ZIP，成员路径与清单对应
python run.py test --out runs/local --test-manifest /path/to/test300.jsonl \
  --test-physical /path/to/physical.zip --cpu-workers 6 --case-workers 12
```

所有正式阶段用同一个 `--out`。重跑同一命令会复用已有结果、成功的 API 回执和 FE 检查点，同题相同初始密度在各臂和版本之间共用数值路径。初版未通过时保留 S0 和验收报告，训练停止。后续某轮未通过时，允许基于训练证据同轮再送验一个版本，仍未通过则冻结父版。Smoke 用固定配方与虚拟教师，日志会标明夹具验收，产物不能用于正式测试。

`--cpu-workers` 默认使用系统对进程开放的 CPU 数，Linux 支持时计入 cgroup CPU 配额。数值进程内 BLAS 固定为单线程。`--case-workers` 默认是 CPU 进程数的两倍且至少 8，工况线程阻塞等待 API 时，其他工况可继续排队求解。`--teacher-workers` 默认 4，负责证据分批。所有模型请求共享默认 3 秒最小启动间隔，`--api-interval` 可按服务配额调整。线程、进程数和限流可在续跑时调整。教师请求耗尽重试后用 `--retry-teacher` 在同一目录续跑。

Valid100 先检查与 Uniform 的有效配对覆盖率至少 90%、平均同题 C501 相对变化 ≤0%、501 等效 FE 内真收敛题数至少持平，再要求平均预算内收敛成本低于父版。未在 501 预算内真收敛的工况按 502 计入全量速度均值，真实开销另报。P0 的父版是 S0。Uniform 从均匀密度直接开始 SIMP/OC，不构造多参考。可用 `--min-coverage` 在新运行创建时指定覆盖率。运行的代码、提示词、统计目标和配置都记录在 `RUN.json`。

`evidence/*/CONDENSED.json` 是给最终 Patch 的紧凑证据。归并只减少同类经验的重复，Patch 仍可同时修改多个区块和多条规则。正式测试报告包含 Uniform 及原六组的柔度、真收敛率、实际 FE 和平均收敛成本。

## 文件结构

| 文件 | 职责 |
| --- | --- |
| `run.py` | 数据准备、CPU 与工况并行、Valid100 验收、训练循环、冻结和七组评估 |
| `migration.py` | 旧输出核验、回执与数值缓存迁移 |
| `teacher_rules.py` | 解析三段式结构、复用合格旧经验、定向修复并保存审计 |
| `skill_updates.py` | 固定分层抽样、归档证据复用、新轨迹归纳、变更清单校验 |
| `experiment.py` | 自主生成首个配方、按顺序传 FE、按 C30 选优、统计各臂 FE |
| `numerics.py`、`fusion.py`、`src/` | 参考生成、配方渲染、密度校准、SIMP/OC、检查点 |
| `provider.py` | 方舟认证、限流、重试、token 回执、断点继续 |
| `prompts/en/`、`prompts/zh/` | 分轮生成、证据提炼、整版更新提示和 Skill 模板 |
| `dataset.py`、`data/` | 清单、输入哈希、归档证据和物理资产校验 |
| `results.py` | 同题指标和报告 |
| `smoke_fixture.py` | 离线 API 夹具，数值部分调用实际求解器 |

查看 `runs/local/train/PANEL.json` 获取固定子集，`runs/local/versions/*/` 查看每版的完整 Skill、Patch、差异和验收结果，`runs/local/skill/` 查看最终冻结文件，`runs/local/test/REPORT.md` 查看独立测试。逐次用量保存在各工况和教师的 `requests/` 回执中。
