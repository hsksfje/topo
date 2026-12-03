# ID300 网格分辨率对照 · 另一台设备续跑说明

本包比较原生 64×64 SPhyR 初态与 10×10 初态映射到 64×64 后的效果。10×10 组用双线性插值、体积投影和最多 2,000 步的 SIMP/OC。包内包含全部 300 个 10×10 网格、原生 64×64 对照、Uniform 参照，以及本机已经结算的 21 道。设备会续跑剩余 279 道，全程无需模型 API 或密钥。

## 1. 下载、校验并解压

在 GitHub 打开同目录的 ZIP 文件，点击 **Download raw file** 下载。以下命令以 Windows PowerShell 为例，在 ZIP 所在目录运行。

```powershell
Get-FileHash .\SPhyR_ID300_10x10_vs_64x64_OC_portable.zip -Algorithm SHA256
Expand-Archive -Path .\SPhyR_ID300_10x10_vs_64x64_OC_portable.zip -DestinationPath .\grid-compare
cd .\grid-compare\SPhyR-ID300-GridCompare
```

SHA-256 应为 `58f288f353ece866f626621cfe2c60fc4d00244b1e4901008a860030070da0b8`。

## 2. 安装依赖并检查断点

建议使用 Python 3.11。下面的命令会在解压目录内创建独立环境，无需激活 PowerShell 脚本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\compare_sphyr_grid_sizes.py --report-only
```

第三条只校验输入与既有断点、恢复原生 64×64 对照图片并生成报告。打开 `output/sphyr_id300_grid10_vs_grid64_oc/REPORT_zh.md`，应看到 10×10 组已结算 21/300，原生 64×64 组已有 300 道结果。之后无需联网即可求解。

## 3. 启动续跑

```powershell
.\.venv\Scripts\python.exe tools\compare_sphyr_grid_sizes.py
```

程序按设备可用的逻辑 CPU 数开求解进程。若内存压力大，可在命令末尾加 `--workers 12` 等实际需要的进程数。保持设备唤醒。终端显示本次新增结算的题数，报告显示含已导入结果的累计题数。

需要中断时按 `Ctrl+C`。完全退出后，从同一个目录重复启动命令即可继续。已写完逐题结果的工况直接复用，尚未保存结果的在途工况会重跑。同一结果目录只需打开一个求解进程。

## 4. 核对完成状态并回传

在 `output/sphyr_id300_grid10_vs_grid64_oc/` 下查看：

- `REPORT_zh.md` 包含两组的初态、末态、收敛步数、柔度和汇总。
- `results.csv` 包含 300 道逐题数据，可筛选真收敛、截尾和失败。
- `SUMMARY.json` 中 `mapped.n` 达到 300 表示全部结算。截尾和失败包含在结算数内。

回传时，把 `output/sphyr_id300_grid10_vs_grid64_oc/` 和 `output/sphyr_id300_grid64_oc/returned_id300/` 保持原有相对目录结构一起压缩。后者含报告引用的原生 64×64 图片。

```powershell
Compress-Archive -Path .\output\sphyr_id300_grid10_vs_grid64_oc, .\output\sphyr_id300_grid64_oc -DestinationPath .\SPhyR_ID300_grid_compare_results.zip
```
