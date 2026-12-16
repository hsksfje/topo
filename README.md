# NG-TO、DGNN 与 GNN-INR · META64／C04 复现

三种方法均用完整 Train1000 训练，在 ID300、OOD300、CR300 各 300 题上评测。每题生成一个初态并校准体积，再用 C04 SIMP／OC 跑到真收敛，最多 500 次 OC 更新。CR300 按原题的 256×256 网格求解。NG-TO 依次训练 FiLM–SIREN 和条件潜空间扩散，安装脚本会从 NITO 原仓库下载固定版本的边界条件编码器。[NG-TO 论文](https://doi.org/10.1016/j.ast.2026.111850) · [NITO 源码](https://github.com/ahnobari/NITO_Public/tree/48bb051d5b63e44dbb471d88ab058835eb2e9c79)

[DGNN 与 GNN-INR 运行步骤](#4-dgnn-与-gnn-inr)

## 1. 下载代码与输入数据

在 Windows PowerShell 或 Linux 终端执行，Windows 建议使用短路径。

```bash
git clone --branch ng-to-reproduction --single-branch --depth 1 https://github.com/hsksfje/topo.git ngto
cd ngto
```

已克隆该分支的设备可在原目录执行 `git pull --ff-only`，输入包会随代码更新下载到根目录。已有的 `ng-to-c04` 环境可继续使用。

也可以下载 [GitHub 分支 ZIP](https://github.com/hsksfje/topo/archive/refs/heads/ng-to-reproduction.zip)。如果只缺数据，可直接下载 [NGTO-C04-inputs.zip](https://raw.githubusercontent.com/hsksfje/topo/ng-to-reproduction/NGTO-C04-inputs.zip)，保存到与 `run_ng_to.py` 同级的目录，例如 `C:\ngto\NGTO-C04-inputs.zip`。输入包包含 Train1000 的全部 1,000 个 Uniform 标签、三套测试工况及 ID／OOD 历史 C04 对照。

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

## 3. NG-TO 正式训练与评测

```bash
python run_ng_to.py train --out runs/train --device cuda
python run_ng_to.py evaluate --model runs/train/model.pt --out runs/evaluate --device cuda --split all --fixed-controls --cr-solver cholmod
```

CPU 设备将 `--device cuda` 换成 `--device cpu --threads 6`，线程数按设备调整。训练默认沿用论文的 500 轮 NCF、5,000 轮扩散；显存不足可用 `--ncf-batch` 和 `--diffusion-batch` 减小批量。配置改变时使用新的输出目录。保持原环境、原命令和输出路径即可从最近检查点续跑。CR300 的 FE／OC 由 CPU 求解，CHOLMOD 可切换为 `--cr-solver superlu`。

`--split id`、`--split ood`、`--split cr` 可以逐套运行。Uniform 始终配对，`--fixed-controls` 另运行 COARSE30 和等权融合。旧 C04 ID／OOD 对照以同题 Uniform 的状态、停止步和柔度核对后纳入。各套汇总保存在 `runs/evaluate/{id,ood,cr}/SUMMARY.json` 和 `results.csv`。冻结模型为 `runs/train/model.pt`，对应的 `FROZEN.json` 需一起保留。

## 4. DGNN 与 GNN-INR

两种方法共享第 1、2 节的代码检出、Conda 环境和输入包。完整 Train1000 训练后，分别在 ID300、OOD300、CR300 上测试。每题将校准后的初态交给 C04 SIMP／OC，真收敛即停，封顶 500 次更新。

- **DGNN** 逐层重建动态 KNN 图并用 EdgeConv 预测节点密度，随后映射回四边形单元。生成初态计 0 次 FE。CR300 对 257×257 个节点做分块全图 KNN。
- **GNN-INR** 从均匀设计的一次 FE 提取位移与应力，再用图编码器生成隐式密度网络的权重。CR300 使用原分辨率完成 FE、图编码和分块查询。均匀场求解作为 1 次初始化 FE 计入总开销。

### 校验与短流程

```bash
conda activate ng-to-c04
python run_dgnn.py verify --labels
python run_gnn_inr.py verify --labels
python run_dgnn.py smoke --out runs/dgnn-smoke --split id --device cpu
python run_gnn_inr.py smoke --out runs/gnn-inr-smoke --split id --device cpu
```

短流程用 4 个训练工况训练小模型，在所选测试集的首题上检查接口，OC 预算为 10 次。加 `--split all` 可分别检查三套测试集的首题，包括 256×256 的 CR 工况。

### 正式训练与评测

```bash
python run_dgnn.py train --out runs/dgnn-train --device cuda
python run_dgnn.py evaluate --model runs/dgnn-train/model.pt --out runs/dgnn-eval --split all --device cuda --fixed-controls --cr-solver cholmod

python run_gnn_inr.py train --out runs/gnn-inr-train --device cuda
python run_gnn_inr.py evaluate --model runs/gnn-inr-train/model.pt --out runs/gnn-inr-eval --split all --device cuda --fixed-controls --cr-solver cholmod
```

仅有 CPU 时，将正式命令中的 `--device cuda` 换成 `--device cpu --threads 6`，线程数按设备调整。每种方法的默认训练轮数为 200，可在训练前通过 `--epochs` 指定。大网格的 FE／OC 在 CPU 上求解，显式设置 `--cr-solver superlu` 可切换线性求解器。

`--split id`、`--split ood`、`--split cr` 可分开评测。两种方法均同题运行 Uniform，`--fixed-controls` 另加 COARSE30 和等权融合。ID300、OOD300 的旧 C04 对照来自输入包，同题 Uniform 的停止状态、步数及柔度一致时纳入。使用原命令、环境和输出路径即可继续未完成的运行。

请保留训练目录里的 `model.pt`、`FROZEN.json` 和 `training_history.json`，以及评测目录下三个分组的 `results.csv` 和 `SUMMARY.json`。这些文件包括终点柔度、500 步封顶指标、收敛数量及初始化和后续求解的 FE 开销。
