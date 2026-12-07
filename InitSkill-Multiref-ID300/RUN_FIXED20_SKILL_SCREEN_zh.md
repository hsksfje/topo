# ID300 固定20＋Skill 三选一

[下载输入包](downloads/ID300_fixed20_skill_screen_inputs.zip?raw=true) · [下载完整运行包](downloads/ID300_fixed20_skill_screen_portable.zip?raw=true)

原 META64 ID300 → 每题工况＋原固定20方法卡＋v2 冻结 Skill 的适用规则 → DeepSeek Flash 4.1（low）一次提名三种不同的固定方法 → 三条候选分别用原 SIMP/OC 参数跑 30 步 → 选有效柔度最小者 → 从赢家的第 30 步检查点继续，直到真收敛或累计 500 步。

粗网格 MPC 支承约束不独立时，提名前屏蔽两种粗网格方法。30 步柔度相同按提名顺序选。候选数值失败时，用其他有效候选筛选。API 限次重试后仍拿不到三个不同的合法方法，或三个候选都无有效柔度时，该题记为 `no_usable_candidate`。

## 从完整运行包启动

将 `ID300_fixed20_skill_screen_portable.zip` 解压，然后进入解压出的 `InitSkill-Multiref-ID300` 目录。这个包已包含物理输入、冻结规则、方法卡和历史对照。直接执行下文从 `py -3.11 -m venv .venv` 开始的命令。

## 从 GitHub 分支安装

GitHub 分支自带 ID300 的物理输入。将本页顶部的 `ID300_fixed20_skill_screen_inputs.zip` 下载到运行设备。ZIP 包含冻结规则、方法卡和同题历史对照。下面将 ZIP 路径和 `.env.zj` 路径替换成你的实际位置。

```powershell
git clone --filter=blob:none --sparse --branch fixed20-skill-id300-screen30 https://github.com/hsksfje/topo.git topo-fixed20-skill
cd topo-fixed20-skill
git sparse-checkout set InitSkill-Multiref-ID300
cd InitSkill-Multiref-ID300
Expand-Archive -Path "D:\Downloads\ID300_fixed20_skill_screen_inputs.zip" -DestinationPath .
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python run_fixed20_skill_screen30.py verify
& $python -u run_fixed20_skill_screen30.py smoke --workers 4
```

验证通过后，先用同一正式输出目录跑 8 题，再启动完整 300 题。保留目录，程序会跳过已结算题，并复用已保存的请求与数值检查点。

```powershell
& $python -u run_fixed20_skill_screen30.py run --limit 8 --env-file "D:\private\.env.zj"
& $python -u run_fixed20_skill_screen30.py run --env-file "D:\private\.env.zj"
```

Linux 用同一 Git 分支。进入运行目录后，用 `unzip` 解包，创建 Python 3.11 虚拟环境，再以虚拟环境中的 `python` 执行上述命令。

默认按进程可用逻辑 CPU 配置数值进程池，Windows 上限 61。每个数值进程的 BLAS 为单线程，候选试算与不同工况可同时在进程池中执行。用 `--workers N` 手动指定数值进程数。API 单独控制，默认最多 4 个请求并发、请求发起间隔 8 秒。网络配额允许时可用 `--api-workers` 和 `--api-interval` 调节。

正常每题一轮模型提名，完整运行预计 300 轮，重试会增加实际请求量。`.env.zj` 使用本机已有的 Ark 配置。离线 `verify` 和 `smoke` 均无需 API。正式运行暂停后，以同一命令和输出目录继续。

## 结果与口径

- `results_fixed20_skill/COMPARISON.md` 将本组与 Uniform、COARSE80、原 Skill 直选和旧固定三选一逐题比较。旧固定三选一曾混用 LLM 和查表提名，适合做历史参考。原 Skill 直选与本组的对比同时反映了候选数和 FE 筛选的变化。
- 同题更快按两组都真收敛时的赢家 OC 步数计算。双赢进一步要求最终柔度更低。平均 I500 按全部有有效柔度的配对计算，同真收敛平均柔度改善单列。百分比分母为当前计划运行的题数，全集为 300。
- `results.csv` 给出赢家终点柔度、总等效 FE、落选等效 FE，以及把落选试算与各候选初始化成本计入后的 501 等效 FE 柔度。OC 步数衡量赢家路径收敛速度，总等效 FE 衡量整套三选一的计算成本。
- `cases/` 保存逐题候选、每条路径的 FE 账本、模型请求记录与检查点。结束后保留整个结果目录，汇报用 `COMPARISON.md`、`SUMMARY.json` 和 `results.csv`。
