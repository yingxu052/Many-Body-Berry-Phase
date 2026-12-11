# Clean / disorder Gutzwiller Berry 相位扫描

ZIP 解压后即可用普通 Python 脚本运行。入口是 `scan.py`。给定晶格边长 \(L\)、投影强度 \(g\) 和无序宽度 \(W\)，脚本扫描所有组合，计算 XYXY 路径的 \(\theta_C\)、XXYY 路径的 \(\theta_R\)，以及 \(\theta_{\rm top}=\theta_C-\theta_R\)。

## 快速运行

在 macOS 或 Linux 上，用 Python 3.9 或以上版本。在解压后的 `gutzwiller_scan` 目录执行：

~~~bash
python3 -m pip install -r requirements.txt
python3 scan.py scan --out-dir runs/quick \
  --sizes 4 6 --g 0 0.5 0.9 1 --disorder 0 1 \
  --steps 16 --samples 24 --batches 4 --burn 600
~~~

这个例子只用来检查流程。它会生成 `runs/quick/results.jsonl`、`scan.png` 和 `scan.pdf`。较少的扭转步数和蒙卡样本适合快速验证。

## 跑尺寸和 \(g\) 的网格

~~~bash
python3 scan.py scan --out-dir runs/full \
  --sizes 4 6 8 10 12 16 20 \
  --g 0 0.5 0.8 0.9 1 \
  --disorder 0 1 --disorder-seed 11 \
  --steps 32 --samples 960 --batches 8 \
  --workers 1 --blas-threads 1 --rss-limit-mib 1100
~~~

每算完一个点，程序就更新 `results.jsonl`。中断后用同一条命令即可继续。`--workers`、`--blas-threads`、`--rss-limit-mib` 和 `--no-plot` 可在重启时调整。修改物理参数、蒙卡采样参数或扫描网格时，使用新的 `--out-dir`。同一个结果目录只允许一个计算进程写入。

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--sizes` | 正方形 torus 的边长列表，实际系统为 \(L\times L\) | `4 6 8` |
| `--g` | 论文 convention 的 Gutzwiller 强度，范围 \(0\le g\le1\) | `0 0.5 0.9 1` |
| `--disorder` | 无序宽度列表，`0` 代表 clean | `0 1` |
| `--disorder-seed` | 固定无序实现所用的随机种子 | `11` |
| `--steps` | 每条闭合路径的离散重叠数，需为 4 的倍数，最小为 8 | `32` |
| `--samples` | occupation 方法的每链保留样本数，或 expansion 方法的每阶基准样本数 | `256` |
| `--batches` | 独立链数或独立展开采样批次数，至少 2 | `8` |
| `--burn` | occupation 方法每链丢弃的初始提议数 | \(\max(1200,16L^2)\) |
| `--blocks` | 每链分块数，用来比较累计估计。`--samples` 取偶数并能被它整除 | `4` |
| `--mc-seed` | 蒙卡随机种子 | `131` |
| `--method` | `auto`、`occupation` 或 `expansion`。`auto` 在 \(0<g\le0.5\) 用展开法，在 \(g>0.5\) 用占据采样 | `auto` |
| `--expansion-order` | 展开法逐阶分层取样的最高阶数。其余阶仍在尾部采样 | \(\min[L^2,\lceil0.16L^2+17\rceil]\) |
| `--tail-samples` | 展开法超过截止阶后，每批额外抽取的尾部样本 | `4` |
| `--phase-branch C R` | 最小尺寸自由态 \(\theta_C/\pi,\theta_R/\pi\) 的解缠锚点 | `-0.65 -0.17` |
| `--workers` | 并行高斯帧、链或重叠计算的工作线程数 | `1` |
| `--blas-threads` | BLAS 线程设置 | `1` |
| `--rss-limit-mib` | 可选。父进程定期查询 RSS，超过指定值会停止计算并保留已完成的点 | 默认关闭 |
| `--no-plot` | 仅计算并保存数据，稍后另行出图 | 默认自动出图 |

`g=0` 直接使用自由态 BdG 重叠。大尺寸和强投影需要更长时间。可比较累计估计、分链 \(\hat R\) 和独立种子复算来检查收敛。`--rss-limit-mib` 的查询周期约为 0.5 秒，实际峰值可能短暂超过它。无序的实空间 BdG 缓存主要占用磁盘，例如 \(L=20\)、32 步、一个无序样本通常接近 1 GB。

## 只出图

用附带的数据出图：

~~~bash
python3 scan.py plot --input examples/reference_scan.jsonl --out runs/reference
~~~

从已经计算的文件里选取部分尺寸和投影强度：

~~~bash
python3 scan.py plot --input runs/full/results.jsonl --out runs/strong \
  --sizes 8 10 12 16 20 --g 0.9 1 --disorder 0 1
~~~

`--out` 接收去掉扩展名的路径。出图所选的数据要形成完整的 \(L\times W\times g\) 网格，而且使用同一个 `--steps`。每种 \(W\) 一列，从上到下依次为两条原始路径、减法相位和相对 \(-\pi/2\) 的绝对偏差。对数面板保留中心值和实线，误差跨过零时只画上侧误差。

## 模型和数据口径

- 模型固定 \(t=t_1=1,\ m=-2,\ \Delta_p=0.25,\ \Delta_s=0.125,\ \alpha_x=0.17,\ \alpha_y=0.29\)，使用直切线和正方形周期边界。\(\alpha\) 是复跃迁相位，路径上的扭转角由 `--steps` 离散。
- 无序是晶胞标量势 \(V_r\sim {\rm Uniform}[-W/2,W/2]\)。同一晶胞的两种轨道共用 \(V_r\)，Nambu 粒子和空穴块符号相反。固定 \(L,W,\text{seed}\) 后，所有 \(g\) 和两条路径使用同一个样本。需要无序平均时，用不同 `--disorder-seed` 分别计算并保留各自的结果目录。附带示例使用一个无序种子，误差条只统计蒙卡波动。
- 投影算符为 \(P_G(g)=\prod_r(1-g\,n_{r,c}n_{r,d})\)。重叠中的双占据权重为 \((1-g)^2\)。`g_paper` 是输入的 \(g\)，`gamma=-log(1-g)` 是内部变换参数，\(g=1\) 时记为 `null` 并使用完全投影。
- 相位数组 `free`、`projected`、`mc_standard_error` 按 `[C/pi, R/pi, (C-R)/pi]` 排列。`L`、`disorder_width`、`disorder_seed`、`steps`、`g_paper` 和 `seed` 标明计算条件。`convergence` 在采用分块的 occupation 计算中保存累计结果和分链诊断。尺寸误差和扭转角网格误差需另做对照。
- 自由 BdG 行列式给出加倍的几何相位。脚本用 `--phase-branch` 对每种 \(W\) 的第一个尺寸选支，并按升序尺寸延续原始相位的分支。只跑孤立的大尺寸、尺寸间隔很大或无序较强时，应提供附近可信结果的 \(\theta_C/\pi,\theta_R/\pi\) 作锚点，并核对分支。图中的 \(-\pi/2\) 是当前模型的比较基准。
- 示例 JSONL 来自已有的 32 步扫描，覆盖 \(g=0,0.5,0.8,1\) 和 \(L=4,6,8,10,12,16,20\)。不同曲线的采样预算可从各行元数据查看。

## 文件

| 文件 | 用途 |
|---|---|
| `scan.py` | 参数检查、扫描、缓存复用和断点续跑 |
| `plot_scan.py` | 根据已有 JSONL 绘制多面板图 |
| `complex_hopping_braiding.py` | 复跃迁 BdG 模型及 clean 的条带分解 |
| `gutzwiller_large.py` | 高斯缓存、重叠和有限投影的展开估计 |
| `hard_gutzwiller_mc.py` | 占据图样蒙卡，支持高 \(g\) 和完全投影 |
| `free_fermion_code/` | 路径、切线、自由费米子及高斯重叠例程 |
| `examples/reference_scan.jsonl` | 可直接出图的计算数据 |

要从 Python 调用单点，可在此目录导入 `gutzwiller_large.prepare` 准备缓存，再调用 `hard_gutzwiller_mc.compute`。`g_paper=` 参数用论文 convention，`phase_branch=` 用 \(\pi\) 作为单位。
