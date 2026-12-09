# 拓扑优化初始化 Skill 蒸馏

在本地用 Train1000 的已有轨迹蒸馏初版，再用固定 Train200 的新三选一轨迹更新 Skill，最多四轮。每版先过 Valid100。冻结后用独立 Test300 跑原六组实验和 Uniform 对照。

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

已经在旧发布版跑出 `runs/formal` 时，从 **该设备** 的实验目录执行下列命令。先停止旧进程，让它保存现有结果。迁移只读取旧输出，使用新的 `runs/formal_uniform` 目录。

```bash
# 在 topo 仓库中更新之前下载的发布分支
git pull --ff-only origin trajectory-skill-train200

# 进入实验目录后执行，迁移本身不调用 API
python run.py migrate --from-old runs/formal --out runs/formal_uniform

# 从 P0 重新判定开始，合格后接着跑 Train200 和后续轮次
python run.py all --out runs/formal_uniform --cpu-workers 16 --case-workers 32
```

旧工作区若曾手动改过超时，建议用下载小节的克隆命令，并在仓库 URL 后加新目录名（例如 `topo-uniform`）。进入新克隆的实验目录，再用旧运行目录的绝对路径作为 `--from-old`。

在 Windows PowerShell，分别用 `./.venv/Scripts/python.exe` 替换 `python`。按设备规格调整进程数，省略时自动选择。若旧目录有不同名字，用实际路径替换 `--from-old`。已有 Ark 凭据文件时，在 `all` 命令加 `--env-file /path/to/ark.env`。密钥文件不参与迁移。

迁移完成后先看 `runs/formal_uniform/MIGRATION.json` 中的 `valid_rollouts`、`legacy_lessons` 和 `skipped`。实际复用了多少，以该报告为准。

| 旧产物 | 新流程怎样使用 |
| --- | --- |
| Train1000 历史、Train200 分层和预计算参考场 | 按随包数据和旧种子恢复，历史记录补读 Uniform |
| Valid100 的裸组、S0、已评估的 `p0_1` | 逐题核对物理身份、三轮提示、配方、回执和初态指纹。兼容的结果直接复用，缺项按题补跑 |
| `p0_1` 的既有文本与 Patch | 检验模板、版本与 Patch 后原样送新版验收。旧 PASS/FAIL 记录留在旧目录 |
| P0 分批经验和教师回执 | 匹配历史证据后复用。需要新候选时分组归并，并结合历史 Uniform、预算内真收敛和实际 FE 重新筛选 |
| 旧 `p0_2` 的截断请求 | 旧回执留在原目录。仅当 `p0_1` 在新门槛下仍不过时，才用归并后的经验重新提案 |
| Uniform 实验臂 | Valid100 新做一次纯 FE 求解。它是新版门槛，零模型请求 |

按当前计划，若 `p0_1` 重新验收通过，直接进入固定 Train200，不再产生 `p0_2`。若不通过，归并后的训练经验用于下一次 P0 提案。若该候选也失败，流程停在 P0，留下新版报告。

旧版使用 150 秒超时时，个别设备可能手动改成 600 秒。新版默认 600 秒。公开分支中既有 `generate.txt` 与模板保持相同，使已付费的三轮轨迹可以按请求输入匹配。更新手工修改的工作区之前，请保留旧工作目录与旧运行结果。可以使用新克隆来避免工作区冲突，并将旧 `runs/formal` 的绝对路径传给 `--from-old`。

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

# 只蒸馏 P0 和验证 S0、裸组、P0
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
| `skill_updates.py` | 固定分层抽样、归档证据复用、新轨迹归纳、变更清单校验 |
| `experiment.py` | 自主生成首个配方、按顺序传 FE、按 C30 选优、统计各臂 FE |
| `numerics.py`、`fusion.py`、`src/` | 参考生成、配方渲染、密度校准、SIMP/OC、检查点 |
| `provider.py` | 方舟认证、限流、重试、token 回执、断点继续 |
| `prompts/en/`、`prompts/zh/` | 分轮生成、证据提炼、整版更新提示和 Skill 模板 |
| `dataset.py`、`data/` | 清单、输入哈希、归档证据和物理资产校验 |
| `results.py` | 同题指标和报告 |
| `smoke_fixture.py` | 离线 API 夹具，数值部分调用实际求解器 |

查看 `runs/local/train/PANEL.json` 获取固定子集，`runs/local/versions/*/` 查看每版的完整 Skill、Patch、差异和验收结果，`runs/local/skill/` 查看最终冻结文件，`runs/local/test/REPORT.md` 查看独立测试。逐次用量保存在各工况和教师的 `requests/` 回执中。
