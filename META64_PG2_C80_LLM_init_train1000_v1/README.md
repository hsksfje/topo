# META64 Train1000：PG2 / COARSE80＋三类LLM初始化

本包将三篇论文的思路适配到现有SIMP/OC：局部掩码补全S、软种子I、二值布局与修复D；分别使用**PG2和COARSE80两个父初态**。这是本地方法，不是论文原样复现。载荷、支承、目标体积分数和细网格求解参数固定。

- [逐项方法说明](METHODS_zh.md)
- [效果表模板](RESULTS_zh.md)：目前待正式运行，不填入模拟提案或旧实验成绩。
- 物理输入随包提供，仍是原`META64_stratified_3000_v1/manifests/train1000.jsonl`的同一1000条，**没有重新抽样**。
- 不带源最优拓扑、参考柔度、保存的源应变能标签或历史教师轨迹。两个父初态均在本轮当前工况自行生成；在批次内部共享，不复用其他实验结果。

## 1. 默认跑什么

|范围|配置|任务—方法组合|正常API调用数，不含重试|
|---|---|---:|---:|
|默认`main`|U、PG2、COARSE80＋两个父底稿各S/I/D三种LLM|9000|6000|
|完整`controlled`|主实验＋规则、随机、同一LLM网格不修复等14种对照|23000|仍是6000|
|仅`fixed`|U、PG2、COARSE80|3000|0|

完整对照版的23种**不是历史筛选保留的23种清单**。D_GRID_RAW和D_GRID_REPAIR共享一次生成，规则/随机对照不调用API。先跑main、再对同一输出扩为controlled，会跳过成功轨迹并复用本轮提案，只补缺少的对照。

**默认总细网格OC硬上限500步**，不接受2000步参数。达到稳定条件提前停；500步仍未收敛记`max_steps`。C80前置80粗OC/81粗FE、父初态FE与API时间另外记录，不能当免费。

## 2. 更新与环境

已下载仓库，在仓库根目录：

```bash
git pull --ff-only
cd META64_PG2_C80_LLM_init_train1000_v1
```

首次下载可先`git clone https://github.com/hsksfje/topo.git`。

```bash
conda env create -f environment.yml
conda activate meta64-paper-init
python verify.py
python run.py --stage prepare
```

已有`meta64-backfill`等完全等价环境也可以使用。依赖Python 3.11、NumPy 1.26.4、SciPy 1.12.0、Matplotlib 3.8.4、OpenAI SDK 3.6.0。不需要CUDA、PyTorch、Rhinoceros或OpenEnv，也不要把下载的第三方仓库直接安装进本环境。

随包`physical_inputs.zip`约15.4 MB，首次prepare校验并解压到`data/`。prepare不做FE、不发API。`DATA_AUDIT.json`记录原Train1000清单SHA256及只使用forces/normals/target_vf的边界。

## 3. 一条命令运行主实验

在仓库之外准备凭据文件，例如Windows的`C:/private/ark.env`：

```dotenv
MODEL_API_KEY=在这台设备自行配置的密钥
MODEL_API_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
```

Windows Anaconda Prompt：

```bat
python -u run.py --execute-api --env-file C:/private/ark.env
```

Linux：

```bash
python -u run.py --execute-api --env-file /home/yourname/private/ark.env
```

模型固定为`deepseek-v4-1-flash-261017`，明确发送`reasoning_effort=low`和`thinking.type=enabled`。这是数值场文本输入，不使用未经核实的图片接口。

默认按可用逻辑CPU减1启动数值进程，每进程BLAS/OpenMP为1线程。16个可用逻辑处理器的i7-10700通常使用15个进程。Linux考虑亲和性及标准cgroup v2配额，Windows读取进程可用CPU掩码。

API默认4并发，和数值进程池独立；生成一个合法提案即可排入CPU优化，HTTP等待不会占住数值worker。例如：

```bat
python -u run.py --execute-api --env-file C:/private/ark.env --workers 15 --api-workers 8
```

API吞吐不足时CPU可能空闲，这是生成瓶颈，不能通过盲目增加数值进程解决。API并发根据账号限流适度调整；429触发共享退避。

默认不加`--execute-api`不会收费：会完成可运行的物理基线/对照，缺LLM提案的格子保持未完成，不用Uniform替代。之后加上execute-api可继续。

## 4. 单独跑PG2或C80，也可分设备

PG2一组：U、PG2及三种PG2＋LLM，共5000组合，正常3000次调用：

```bat
python -u run.py --parents PG2 --execute-api --env-file C:/private/ark.env --output outputs/pg2_500_run01
```

C80一组：U、COARSE80及三种C80＋LLM，共5000组合，正常3000次调用：

```bat
python -u run.py --parents C80 --execute-api --env-file C:/private/ark.env --output outputs/c80_500_run01
```

单独PG2不会去算未使用的C80父底稿。API硬上限按每个输出目录独立计数；分设备时不要误以为共享同一个调用账本。也可以直接默认both在一台设备完整运行。

## 5. 完整规则/随机对照

```bat
python -u run.py --profile controlled --execute-api --env-file C:/private/ark.env
```

如果main已经在默认输出完成，使用这条会补充14种对照；有效API提案和成功轨迹跳过，正常不会再新增6000次生成。可以同样加`--parents PG2`或`--parents C80`做单父受控实验。

仅物理基线：

```bash
python -u run.py --profile fixed
```

不同设备同时运行时，请分别选择父组或明确分工，不要把两个设备重复跑同一份main。单台设备不要同时启动两个各占满CPU的进程池。

## 6. API失败与恢复

408/409/429、5xx、连接/超时会自动等待再重试：60秒起，逐步到900秒，并尊重更长Retry-After；全局最短发起间隔1秒，每请求最多24次瞬态重试。**每个输出默认硬上限8000次尝试，包含重试**；不是6000次之外的额外8000次。

JSON截断、越界、超出修改预算、解码非法会记录为invalid，不偷偷改成规则方法。显式重试：

```bat
python -u run.py --execute-api --env-file C:/private/ark.env --retry-invalid --retry-failed
```

旧提案/错误保留归档，新一次语义生成用新的revision请求ID并计费，仍计入同一总上限。若请求有attempt却没有回执，程序不会盲目重发，需要先核对提供方结算状态。不要删除requests账本来“恢复预算”。永久鉴权/参数错误（400/401/403/404/405/422）会写入`API_STOP_REQUESTED.json`并停止后续API发起，避免整批重复失败。修复配置后使用`--resume --retry-invalid --retry-failed`恢复；不要删除请求账本。

API调用没有发出时不会被标成成功LLM；每次真实调用保存请求、原响应、解析结果、模型ID、用量和finish reason。凭据只在本机读取，不进入这些文件和回传包。

## 7. 实时监控、暂停和检查点

另开终端，激活环境并进入本目录：

```bash
python monitor.py
```

使用自定义输出时：

```bash
python monitor.py --output outputs/pg2_500_run01
```

每10秒显示父初态准备、模型生成、数值结算、API尝试数、worker数和当前步数。只看一次可加`--once`。

安全暂停：

```bash
python -c "from pathlib import Path; Path('outputs/train1000_500_run01/PAUSE_REQUESTED').touch()"
```

已发送HTTP请求会先保存回执；数值任务保存检查点后停，新任务不再排入。恢复时使用原profile/parents/output选项，并加：

```bat
python -u run.py --resume --execute-api --env-file C:/private/ark.env --retry-failed
```

必要时同时加`--retry-invalid`。每10步保存数值检查点，强制退出通常最多重做最近未保存的10步。JSON/NPZ对Windows暂时文件访问拒绝有有限重试；避免云盘同步目录、Excel等程序占住实时文件。

## 8. 输出与效果表

默认目录：

```text
outputs/train1000_500_run01/
  config.json                  # 数据、代码、协议和模型冻结身份
  progress.json
  parents/<task>/U|PG2|C80/     # 本轮父密度、FE、成本、哈希
  proposals/<task>/<method>/    # LLM提案、解码校验与revision
  requests/<request-id>/        # 原请求、回执、用量与重试历史
  tasks/<task>/<method>/
    initializer.json
    state_0000.npz
    state_0050.npz
    state_0500.npz             # 真正到达500时保存
    state_final.npz
    checkpoint.npz
    history.json
    result.json
  reports/results.csv
  reports/method_summary.csv
  reports/REPORT_zh.md
```

每个新方法既与Uniform比，也与对应PG2/COARSE80父方法比。I500是同任务停机/500步预算终点的相对柔度改善，正值更好；严格双赢和更快接近均要求双方500步内真收敛，不把截尾当收敛。未全齐时各行配对不同，不作正式同样本排名。

求解保持penal=3、rmin=2.5、move=0.2、xmin=1e-6，连续10次max|Δx|≤0.01、相对ΔC≤1e-4、11个柔度状态相对极差≤5e-4，体积误差≤1e-8、FE残差<1e-6，最早60步认证。

完整父准备成本必须进入单方法独立部署比较，不能因批次共享而当成免费。共享批次真实总费用与单方法端到端费用是两种账，分别解释。

## 9. 回传

计算完成或安全暂停后：

```bash
python run.py --stage export
```

自定义输出：

```bash
python run.py --stage export --output outputs/pg2_500_run01
```

会在`exports/`下生成一个回传目录，内含约512 MB一个的ZIP分片、各片SHA256、`RETURN_MANIFEST.json`和`EXPORT_COMPLETE.json`。**复制整个回传目录，不要只复制其中一个ZIP**，放回原设备：

```text
InitSkill-Research/output/paper_methods_returns/
```

分片覆盖父初态、提案、原回执、全部轨迹、配置与报告；不含凭据或无关历史结果。原设备据manifest逐文件校验后再合并，不按柔度挑重复结果中的最好值。

## 10. 验证范围

`VALIDATION.json`记录小规模离线检查。可运行`python self_test.py`复查一次单任务23配置的52步真实FE/OC、模拟429重试/401停止/调用上限和ZIP分片回传；不访问网络、不产生API费用，诊断输出仅写入`validation/`和`exports/`。

52步与模拟提案只允许显式诊断模式，不能当正式LLM成绩；正式默认始终500步。当前本机没有启动这6000次付费生成或1000任务大批次。

不能手改数值代码、模型或协议后继续混入同一输出；身份检查会拒绝。可在同一冻结协议下改变CPU/API并发、从main扩展controlled或补另一父组。
