# META64 多参考融合主实验 · 跨设备续跑

本包包含正在运行过的主实验、原物理数据和暂停时的续跑快照。由 PG1、COARSE30 和主应力轨迹提供同题参考，使用 DeepSeek Flash 4.1（`deepseek-v4-1-flash-261017`）的 `low` 思考模式。先完成原 Train1000，再进行 Skill 蒸馏、Dev200、原 Valid100 和原 ID300。正式验证和测试比较裸 LLM 单次、LLM+Skill 单次、裸 LLM 一次生成三个候选的 30 步筛选。 [实验计划](EXPERIMENT_PLAN.md)

## 快速开始

Windows 64 位 Python 3.11 的 PowerShell 命令：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_campaign.py prepare
.\.venv\Scripts\python.exe run_campaign.py status
.\.venv\Scripts\python.exe run_campaign.py campaign --env-file "D:\your-path\.env.zj" --retry-connection
```

如果 `.env.zj` 已在包目录，`--env-file` 可省略。请使用自己的火山方舟密钥。需要的字段见 [.env.example](.env.example)。Linux 可用 `python3.11 -m venv .venv`，将命令中的 Python 路径换成 `.venv/bin/python`。

默认输出为 `results/`，也可通过 `--output` 指向空间更大的盘。同一目录重复运行会复用已落盘的物理输入、请求、结果和检查点。避免多个进程使用同一个输出。暂停可按 Ctrl+C，等待正在处理的请求和轨迹落盘后再关闭终端。训练、蒸馏、验证和测试依次执行。查看 `results/CAMPAIGN.json`、`train/SUMMARY.json`、`valid/SUMMARY.json` 和 `id/SUMMARY.json` 判断阶段和结果。

## 并行与速度

- 默认按设备可见逻辑 CPU 建立 FE 进程池。每个进程的 BLAS 为单线程。Windows 单进程池最多 61 个并行进程。
- 新队列按工况流水调度。当前工况跑 FE 时，其他工况可同时生成参考或请求 LLM。任一工况完成后立即补入下一道，适合多核设备。
- 数值和 API 并发分开。默认 `--api-workers 4 --api-interval 8`，全局两次新请求至少间隔 8 秒，收到 429 自动退避。如方舟额度较低，可单独降低 API 并发或拉长间隔，FE 进程数仍可保持较高。
- 手动指定 CPU 和队列窗口的示例：

```powershell
.\.venv\Scripts\python.exe run_campaign.py campaign --env-file .env.zj --workers 28 --api-workers 4 --inflight 56 --retry-connection
```

## 快照与数据

[续跑快照清单](resume/SNAPSHOT.json)记录已完成的训练题数和校验哈希。快照保存已结算小试与训练结果、原模型请求及回执、参考密度和完整数值历史。已经完成的数值路径用紧凑格式保存；任何尚未完成的路径带原检查点用于直接续算。完整的原工况顺序和数据哈希见 [数据清单](data/BUNDLE.json)。附带的 OOD/CR 清单只用于校验原训练配置的历史身份。正式队列到 ID300 结束。

发布包使用 [Meta-neural 拓扑优化公开数据](https://doi.org/10.5281/zenodo.21893871)的原载荷、支承和目标体积分数，原数据采用 CC BY 4.0。运行包保存模型请求与回执作为复现材料，凭据由运行时本地读取。
