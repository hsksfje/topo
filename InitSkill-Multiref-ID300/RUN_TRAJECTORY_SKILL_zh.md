# 原训练轨迹蒸馏 Skill · ID300 三条运行线

使用原 Train1000 的 Evidence800 提炼、Dev200 复核的 `data/trajectory_distilled_skill.json`，在原 ID300 各跑 300 题。模型为 DeepSeek Flash `deepseek-v4-1-flash-261017`，思考档 low。新 Skill 文件和三种无 Skill 策略各 300 条的逐题对照随分支中的 ID300_trajectory_skill_local_inputs.zip 提供。

| 参数 | 运行流程 |
| --- | --- |
| `--arm single` | 工况与三参考 → 匹配训练轨迹 Skill → LLM 一次生成一个有目的的融合方案 → 从第 0 步直接跑 OC，最多 500 次更新。 |
| `--arm blind` | 工况与三参考 → 匹配同一 Skill → LLM 一次提交保留参考、融合、探索三个方案 → 各跑 30 步 → 按最小有效 C30 选赢家 → 原检查点续跑。 |
| `--arm feedback` | 同一 Skill → 先提交保留参考的锚点 → 跑 30 步，反馈真实 FE → 生成第二份独立初态 → 再跑 30 步，反馈已有结果 → 生成第三份独立初态 → 三个候选按最小有效 C30 选赢家，原检查点续跑。 |

本版没有改动三条训练规则，以及盲选、反馈的角色建议。单次生成有自己的建议和请求目录，反馈第一轮有独立的锚点请求。旧无 Skill 基线的反馈第一轮复用了旧单次生成请求，因此两者的配对衡量的是整套策略差异。筛选分支将参考 FE 和落选路径 FE 计入总预算。每题三个分支分别需要 1、1、3 次逻辑请求，完整实验共 1,500 次，重试另计。

## 在另一台 Windows 设备运行

在 PowerShell 中执行，使用 64 位 Python 3.11。进入运行目录后，解压同目录的输入包。确认 data/trajectory_distilled_skill.json 和 data/historical_no_skill_three_arms.json 已存在，再运行验证和正式命令。示例中的凭据路径按实际位置替换。

```powershell
git clone --filter=blob:none --sparse --branch multiref-id300-trajectory-skill https://github.com/hsksfje/topo.git topo-trajectory-skill
cd topo-trajectory-skill
git sparse-checkout set InitSkill-Multiref-ID300
cd InitSkill-Multiref-ID300
Expand-Archive .\ID300_trajectory_skill_local_inputs.zip -DestinationPath . -Force
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_id300.py verify --frozen-skill --skill-file data/trajectory_distilled_skill.json --historical-baseline data/historical_no_skill_three_arms.json
.\.venv\Scripts\python.exe run_id300.py smoke --frozen-skill --skill-file data/trajectory_distilled_skill.json --historical-baseline data/historical_no_skill_three_arms.json --limit 3 --workers 4
.\.venv\Scripts\python.exe run_id300.py run --frozen-skill --skill-file data/trajectory_distilled_skill.json --historical-baseline data/historical_no_skill_three_arms.json --env-file "D:\your-path\.env.zj" --output results_id300_trajectory_skill_three_arms
```

Linux 使用同样的 Git 命令，以 `python3.11 -m venv .venv` 创建环境，运行时将 Python 路径替换为 `.venv/bin/python`，用 `unzip -o ID300_trajectory_skill_local_inputs.zip` 解压输入包。

- `verify` 和 `smoke` 均无 API 调用。正式命令默认同时安排三条分支及多个工况，按设备可见逻辑 CPU 启动数值进程。Windows 单池最多 61 个进程，FE 进程的 BLAS 固定单线程。28 个逻辑 CPU 可加 `--workers 28`。
- API 调用独立限流，默认 `--api-workers 4 --api-interval 8`。同一题的反馈轮必须按顺序执行，多题可以并行。
- 加 `--limit 8` 可先试 8 题，再用同一输出目录去掉限制。用 `--arm single`、`--arm blind` 或 `--arm feedback` 可以只跑一条线。同一目录一次只启动一个命令。中断后重复命令复用已保存结果、请求和 FE 检查点。本版使用上方新输出目录，便于与此前只跑两臂的目录区分。
- 运行结束看 `results_id300_trajectory_skill_three_arms/SKILL_COMPARISON.md`。它给三组各自相对历史无 Skill、三选一相对当前单次、反馈相对当前盲选的同工况对照，包含真收敛、等预算柔度、退化及 FE 成本。将整个结果目录压缩回传。
