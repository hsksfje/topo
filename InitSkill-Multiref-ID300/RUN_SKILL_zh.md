# ID300 冻结 Skill 三选一 · 另一台设备的运行指南

本包使用原 ID300 和上一轮全量 Train1000 蒸馏后的四条冻结规则，同时附带历史无 Skill 的盲选及 FE 反馈各 300 条精简记录。安装后只需跑两条新增分支。模型是 `deepseek-v4-1-flash-261017`，思考档为 `low`。两个带 Skill 分支总计 1,200 次逻辑模型请求，重试另计。

| 运行组 | 实际流程 |
| --- | --- |
| Skill＋盲三选一 | 工况 → PG1、COARSE30、应力轨迹参考 → 按四项特征匹配冻结规则 → 一次请求三个融合方案 → 有效的独立初态各跑 30 步 → 选最小 C30 → 检查点续跑到真收敛或最多 500 步 |
| Skill＋FE 反馈三选一 | 同样的工况、参考和规则 → 候选 1 跑 30 步 → 将 FE 前缀反馈交给下一次请求 → 候选 2 独立跑 30 步 → 将已有反馈交给第三次请求 → 候选 3 独立跑 30 步 → 选最小有效 C30 → 检查点续跑 |

后续候选仍从自己的第 0 步密度开始。规则只提供提示建议，在线可用参考以当题生成的参考为准。筛选方式、FE 预算、格式重试和模型设置沿用回传的无 Skill 独立版本。每个三选一组都计入两条落选路径实际产生的 FE。挑选解的 30 步和后续 500 步共用赢家轨迹。历史基线为另一批已归档的独立生成，配对控制工况和策略，两批之间仍存在采样及 API 波动。

## 1. 获取代码

新设备可在 PowerShell 或 Bash 中运行以下命令。稀疏检出只下载需要的目录。

```sh
git clone --filter=blob:none --sparse --branch multiref-id300-frozen-skill https://github.com/hsksfje/topo.git topo-frozen-skill
cd topo-frozen-skill
git sparse-checkout set InitSkill-Multiref-ID300
cd InitSkill-Multiref-ID300
```

准备 Python 3.11，以及设备上已有的 `.env.zj`。通过 `--env-file` 指向它。包不需要训练数据、旧结果 ZIP 或 API 响应。数据、Skill 和精简历史对照已随代码提供。

## 2. Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_id300.py verify --frozen-skill
.\.venv\Scripts\python.exe run_id300.py smoke --frozen-skill --limit 2 --workers 4
.\.venv\Scripts\python.exe run_id300.py run --frozen-skill --env-file "D:\your-path\.env.zj"
```

## 3. Linux Bash

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_id300.py verify --frozen-skill
.venv/bin/python run_id300.py smoke --frozen-skill --limit 2 --workers 4
.venv/bin/python run_id300.py run --frozen-skill --env-file /your/path/.env.zj
```

把示例中的凭据路径换成实际位置。`verify` 和 `smoke` 使用本地数据，不调用 API。`smoke` 用模拟提案测试两个分支和续算，赢家上限 35 步。最后的 `run` 才实际调用 API，默认跑两个分支各 300 题。

## 4. 并行与续跑

- 一个命令同时调度两组和多个工况。默认使用设备可见的全部逻辑 CPU；Windows 的单进程池上限是 61 个进程。每个 FE 进程的 BLAS 限为单线程。28 个逻辑 CPU 时可以显式加 `--workers 28`。
- API 独立调度，默认 `--api-workers 4 --api-interval 8`，收到 429 后退避。盲选的三个初态可并行试算，反馈同一工况的三轮有前后依赖，多个工况仍可并行。
- 如需先做少量真实请求，在正式命令后加 `--limit 4`。成功后用相同输出目录去掉该参数即可继续剩余工况。也可用 `--arm blind` 或 `--arm feedback` 分别跑两组。两组可以共用结果目录，先后运行；单个输出目录同一时间只启动一个进程。
- 正式结果默认在 `results_skill/`，可用 `--output` 指向其他磁盘。中断后重复同一命令复用已结算工况、已保存的模型回执及 FE 检查点。

## 5. 查看和回传

| 文件 | 内容 |
| --- | --- |
| `results_skill/SKILL_COMPARISON.md` | 带 Skill 对历史无 Skill 的配对比较，以及带 Skill 时反馈对盲选的比较。包括有效分母、等 FE 柔度、真收敛和退化数。 |
| `results_skill/SKILL_COMPARISON.json` | 上表数值，另含 FE、重试、tokens 和退化率。 |
| `results_skill/SUMMARY.json`、`results.csv` | 本次各组总体统计与逐工况记录。 |
| `results_skill/cases/<工况>/SKILL_MATCH.json` | 每题在线特征和实际匹配的冻结规则。 |
| `results_skill/cases/<工况>/<blind 或 feedback>/result.json` | 生成方案、前缀评价、胜者、预算内柔度和最终状态。 |

正式运行结束后，将 `results_skill/` 压缩回传。凭据文件应保留在自己设备，回传包只选结果目录。
