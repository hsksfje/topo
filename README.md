# NG-TO · META64／C04 复现

在完整 Train1000 上先训练 FiLM–SIREN 神经压缩模型，再训练条件潜空间扩散。ID300、OOD300、CR300 各 300 题。每题只采样一个初态并校准体积，再用 C04 SIMP／OC 跑到真收敛，最多 500 次 OC 更新。CR300 按原题的 256×256 网格求解。基于论文和已公开的 NITO 边界条件编码器实现，安装脚本会从原仓库下载固定版本的两个所需文件。[NG-TO 论文](https://doi.org/10.1016/j.ast.2026.111850) · [NITO 源码](https://github.com/ahnobari/NITO_Public/tree/48bb051d5b63e44dbb471d88ab058835eb2e9c79)

## 1. 下载代码与输入数据

在 Windows PowerShell 或 Linux 终端执行，Windows 建议使用短路径。

```bash
git clone --branch ng-to-reproduction --single-branch --depth 1 https://github.com/hsksfje/topo.git ngto
cd ngto
```

也可以直接下载 [GitHub 分支 ZIP](https://github.com/hsksfje/topo/archive/refs/heads/ng-to-reproduction.zip)。将从原设备拷来的 **`NGTO-C04-inputs.zip`** 放到代码根目录，与 `run_ng_to.py` 同级。输入包包含四份工况数据、全部 1,000 个 Uniform 标签和可用的 ID／OOD 历史 C04 对照。输入包由本地单独交接，GitHub 分支提供代码和校验清单。

## 2. 创建 Conda 环境

```bash
conda env create -f environment.yml
conda activate ng-to-c04
```

在已激活的 Conda 环境里，按设备选择一条命令安装 PyTorch。以下分别适用于 CUDA 12.1 的 NVIDIA 环境和 CPU 环境。[PyTorch 2.5.1 安装选项](https://pytorch.org/get-started/previous-versions/#v251)

```bash
# NVIDIA GPU
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# CPU
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

安装数据和依赖源码，再核对标签与环境。若原设备同时拷来了固定版本的 `NITO_Public`，可用 `--nito-source 路径` 读取本地文件。

```bash
python prepare_inputs.py NGTO-C04-inputs.zip
python run_ng_to.py verify --labels
python -c "import torch; from cvxopt import cholmod; print(torch.__version__, torch.cuda.is_available())"
```

可先用少量工况验证接口。该命令产出的模型用于短流程检查，正式评估需要 Train1000 产出的冻结权重。

```bash
python run_ng_to.py smoke --out runs/smoke --split all --device cpu --cr-solver cholmod
```

## 3. 正式训练与评测

```bash
python run_ng_to.py train --out runs/train --device cuda
python run_ng_to.py evaluate --model runs/train/model.pt --out runs/evaluate --device cuda --split all --fixed-controls --cr-solver cholmod
```

CPU 设备将 `--device cuda` 换成 `--device cpu --threads 6`，线程数按设备调整。训练默认沿用论文的 500 轮 NCF、5,000 轮扩散；显存不足可用 `--ncf-batch` 和 `--diffusion-batch` 减小批量。配置改变时使用新的输出目录。保持原环境、原命令和输出路径即可从最近检查点续跑。CR300 的 FE／OC 由 CPU 求解，CHOLMOD 可切换为 `--cr-solver superlu`。

`--split id`、`--split ood`、`--split cr` 可以逐套运行。Uniform 始终配对，`--fixed-controls` 另运行 COARSE30 和等权融合。旧 C04 ID／OOD 对照以同题 Uniform 的状态、停止步和柔度核对后纳入。各套汇总保存在 `runs/evaluate/{id,ood,cr}/SUMMARY.json` 和 `results.csv`。冻结模型为 `runs/train/model.pt`，对应的 `FROZEN.json` 需一起保留。
