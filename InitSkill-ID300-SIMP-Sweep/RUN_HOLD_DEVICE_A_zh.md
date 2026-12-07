# 设备 A · ID300 SIMP 全程保留启动参数

[下载设备 A 的完整运行包](downloads/ID300_SIMP_hold_device_A.zip?raw=true)

设备 A 跑 **62 档 × 300 题 × Uniform／原固定20直选 Skill = 37,200 条轨迹记录**。分组规则先按编号排列 S001–S125，去掉沿用历史的 S063，再按顺序交替分给 A、B。设备 A 负责排在第 奇数 位的档（S001、S003、…、S061、S064、S066、…、S124）。两台设备分别输出，档位无重叠。

冻结的旧初态 → 原档参数重放 0–50 步 → 每条核对历史切换前 C50 → 第 50 步保存密度、梯度和轨迹 → 保持同一 p、rmin、move 继续到真收敛或累计 500 步。

原回传没有第 50 步切换前的密度/梯度，因此要重放前缀。相对柔度误差高于 1e-7 时程序停止。整个求解用 CPU，无需 API 或 GPU。

## 下载安装

**直接运行包。** 把 `ID300_SIMP_hold_device_A.zip` 下载到设备 A，解压并进入 `InitSkill-ID300-SIMP-Sweep`。包内已含该设备的历史核对输入。从下方「安装与运行」开始。

**GitHub 安装。** 可在 PowerShell 执行以下命令。冻结初态与物理输入沿用旧分支数据，本次回传的历史参考从本地运行包拷入。

```powershell
git clone --filter=blob:none --sparse --branch id300-simp-hold50 https://github.com/hsksfje/topo.git topo-simp-hold-A
cd topo-simp-hold-A
git sparse-checkout set InitSkill-ID300-SIMP-Sweep
cd InitSkill-ID300-SIMP-Sweep
```

将运行包同名目录下的 `data/hold_a.json.gz` 复制到这里的 `data/`。手边只有原始 `results_package_20261206.zip` 时，可在安装依赖后执行 `python extract_hold_reference.py "D:\Downloads\results_package_20261206.zip" --part A`，临时需要约 1.1 GB 空间。

## 安装与运行

在 PowerShell 中执行：

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py run.py verify --hold-part A
& $py -u run.py smoke --hold-part A --workers 4
& $py -u run.py run --hold-part A
```

Linux 可用 `python3.11 -m venv .venv`，接着使用 `.venv/bin/python` 运行相同命令。测试输出写入 `smoke_hold_A/`，正式输出写入 `results_hold_A/`。默认按可见逻辑 CPU 并行，Windows 最多 61 个工作进程，BLAS 每进程单线程。也可以在正式命令添加 `--workers N`，按实际内存和 CPU 资源调整。

另开终端用 `run.py status --hold-part A` 看进度。按 Ctrl+C 会请求安全暂停，待进程退出后用同一正式命令续跑，复用已结算结果和检查点。首次也可加 `--limit-cases 2` 小跑完整 500 步协议，通过后去掉该选项续跑全量。

## 结果

回传 `results_hold_A/hold_profiles_summary.csv`、`hold_paired_id300.csv`、`HOLD_SUMMARY.json` 与 `STATUS.json`。如需逐步轨迹，等进程退出后再一并拷回 `sweep.sqlite` 及仍存在的 SQLite 旁文件。

- `Skill_vs_U_raw_*` 是同题同档比较，共用该档原生目标函数。更快和双赢只在两边都真收敛的同题统计。
- `hold_vs_switch_common_*` 比较本次全程保持参数与历史 50 步切回的路径。新结果用原 p=3、rmin=2.5 对保存的设计副本做统一 FE 评价，必要时只校准副本的体积。比较包含终点及 501 总等效 FE 截点。
- 统一评价属于独立测量，额外 FE 记在 `comparison_FE`，不改变轨迹和 OC 成本。正的柔度改善比例表示柔度下降。
