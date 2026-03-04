
# 多智能体探索（通信受限 + 信息价值门控 + 多跳通信）

本项目实现了在通信受限环境中，以“信息价值”为导向的自适应门控与多跳通信策略的多智能体强化学习（MARL）框架。当前仓库默认以“无 UDE”的实现为基线（no_ude）。
## 环境布局说明

本项目采用 **100×100 米复杂城市环境**，模拟真实场景中的多功能区域布局，共包含 **67 个障碍物**，形成高复杂度的探索任务。环境设计充分体现了项目在复杂环境下的路径规划和协同探索能力。

### 五大功能区域

1. **办公区（左上角）**
   - 位置：(8-26, 8-40)
   - 特点：L型主楼配合多个附属建筑，形成复杂的建筑群落
   - 包含 6 个独立建筑单元，模拟办公园区的密集布局

2. **商业区（右上角）**
   - 位置：(65-94, 8-36)
   - 特点：T型商场为主体，两侧分布小型商铺
   - 包含 7 个建筑单元，模拟商业中心的多样化结构

3. **中央广场（中心区域）**
   - 位置：(38-62, 38-62)
   - 特点：**四向开放式设计**，具有明确的入口通道
   - **北入口**：(46-52, 38) 宽度 6 米
   - **南入口**：(46-52, 62) 宽度 6 米
   - **西入口**：(38, 48-52) 宽度 4 米
   - **东入口**：(62, 48-52) 宽度 4 米
   - 内部包含装饰柱和中央雕塑，适合测试精细路径规划

4. **住宅区（左下角）**
   - 位置：(8-36, 65-94)
   - 特点：密集小区布局，10 栋独立住宅单元
   - 左右两列住宅配合配套设施，考验智能体在狭窄空间的协调能力

5. **工业区（右下角）**
   - 位置：(68-96, 68-94)
   - 特点：大型厂房、仓库及门卫室组成的复杂园区
   - 包含 7 个工业建筑单元，模拟真实的生产区域

### 道路网络

- **横向主干道**：贯穿东西，配合道路岛和路边设施
- **纵向主干道**：连接南北，包含中轴道路设施
- **散布建筑**：在主要区域之间分布 12 个小型建筑，增加路径规划难度

### 环境挑战

- **障碍密度高**：67 个障碍物分布于 10,000 平方米空间
- **多层次结构**：从大型建筑群到小型设施，尺度跨度大
- **通道多样性**：既有宽阔的主干道，也有狭窄的建筑间隙
- **中心可达性**：测试智能体发现并利用广场入口的能力
- **区域差异性**：不同功能区具有不同的空间特征，要求自适应探索策略

### 初始配置

- **地图尺寸**：100×100 米
- **无人机数量**：6 架
- **起始位置**：(50, 50) - 位于中央广场内部
- **能量限制**：2000 单位
- **通信范围**：25 米（可调）
核心特点
- 自适应通信拓扑：`AdjPredictor` 动态预测边；`top-k`/阈值控制带宽。
- 信息价值门控：`InfoController` 为每个节点学习连续门控强度，优先分配稀缺带宽。
- 多跳图消息传递：`ActorGAT` 两层 GAT 聚合 2-hop 信息，提升协同探索效率。
- 集中式 Critic（CTDE）：`CriticCentralGlobal` 拼接全局统计（覆盖率/能量/时间）稳定价值估计。
- PPO 稳定技巧：优势归一化、价值剪切、熵正则退火、KL 早停、梯度裁剪。

目录速览
- `train.py` 训练入口（支持 `--abl-variant` 消融开关）
- `models.py` Actor/Critic/邻接预测器/门控模块
- `env.py` 环境定义，含探索覆盖率等全局信号
- `utils.py` 日志与权重保存
- `scripts/run_ablations.ps1` 一键批量跑基线与消融
- `scripts/plot_compare.py` 聚合日志并绘制对比图

安装依赖并启用 GPU 训练（Windows PowerShell）
```powershell
cd "C:\Users\jolyne\Desktop\12.1（11.25留档副本）"

# 激活已创建好的虚拟环境（示例）
.& .\.venv\Scripts\Activate.ps1

# 安装 GPU 版 PyTorch（CUDA 12.1，对应 nvidia-smi 中 CUDA 12.x）
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 安装其余依赖
pip install -r .\requirements.txt

# 验证 GPU 是否可用
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

快速开始（基线 no_ude，使用 GPU 训练）
```powershell
python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --seed 0
```

消融实验（最能体现本项目优势的三项，默认会自动用 GPU）
1) 静态半径拓扑（禁用学习邻接，仅物理半径）
```powershell
python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --abl-variant topo_static_phys --seed 0
```
2) 去除信息价值门控（保留学习邻接，但不做门控）
```powershell
python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --abl-variant topo_no_gating --seed 0
```
3) 单层 GAT（削弱多跳聚合能力）
```powershell
python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --abl-variant arch_single_gat --seed 0
```

多种子批量（示例：5 个种子，GPU 训练）
- 基线
```powershell
$seeds = 0,1,2,3,4
foreach ($s in $seeds) {
	python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --seed $s
}
```
- 静态半径拓扑
```powershell
$seeds = 0,1,2,3,4
foreach ($s in $seeds) {
	python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --abl-variant topo_static_phys --seed $s
}
```
- 去除信息价值门控
```powershell
$seeds = 0,1,2,3,4
foreach ($s in $seeds) {
	python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --abl-variant topo_no_gating --seed $s
}
```
- 单层 GAT
```powershell
$seeds = 0,1,2,3,4
foreach ($s in $seeds) {
	python .\train.py --episodes 3000 --steps-per-episode 500 --comm-range 25 --top-k 3 --abl-variant arch_single_gat --seed $s
}


```

一键批量脚本（包含基线 + 三消融，GPU 环境下运行）
```powershell
pwsh .\scripts\run_ablations.ps1 -Episodes 3000 -StepsPerEpisode 500 -Seeds @(0,1,2,3,4) -CommRange 25 -TopK 3
```

对比图生成
```powershell
# 画覆盖率曲线（均值±标准差）与最终覆盖率柱状图（均值±标准差）
python .\scripts\plot_compare.py --tail-k 50
```
输出位于 `logs/compare_coverage.png` 与 `logs/compare_final_bar.png`。

日志与权重
- 训练日志：`logs/training_logs_<mode>[_<variant>]_<episodes>_seed<seed>.csv`
- 邻接统计：`logs/adj_stats_<...>.csv`
- 权重：`checkpoints/ckpt_<mode>_ep<ep>.pt` 与 `checkpoints/final_<...>.pt`

复现实验建议
- 公平对比：保持 `--comm-range`、`--top-k` 与训练预算一致（带宽可比）。
- 多种子：建议 3–5 个随机种子并报告均值±标准差。
- 关键指标：覆盖率-回合曲线 AUC、最终覆盖率、达到特定覆盖阈值的最早回合/步数。

---

## 项目解读（原理与实现细节）

### 任务与目标
- 任务：多无人机（多智能体）在二维栅格环境中进行协同探索，最大化覆盖率并兼顾能量与时间成本。
- 约束：通信受限（距离约束/带宽预算），需要在有限的通信下实现高效信息交换与协同决策。

### 系统架构（模块与作用）
- Actor（策略）— `ActorGAT`
	- 两层 GAT 进行 2-hop 聚合，捕获多跳邻居信息；后接 MLP 输出每个智能体的动作分布参数（均值/共享标准差）。
	- 单层变体 `arch_single_gat` 用于消融多跳能力。
- 邻接预测器 — `AdjPredictor`
	- 基于节点特征动态预测边的概率矩阵（O(N²)）。结合物理半径掩码与 `top-k`/阈值实现稀疏通信。
- 信息价值门控 — `InfoController`
	- 生成每个节点的连续门控 `g∈[0,1]`，外积 `g_i·g_j` 作为边的通信权重，优先保留“信息价值高”的链路。
	- 消融 `topo_no_gating` 会将门控恒置 1（无门控）。
- Critic（价值）— `CriticCentralGlobal`
	- CTDE：训练期集中，执行期分布。Critic 看到拼接后的“所有节点特征 + 全局统计 extras（覆盖率/能量/时间）”。
	- Extras 仅入 Critic，不入 Actor，保证执行时不依赖全局通信。
- RolloutBuffer（`buffer.py`）
	- 存储一回合轨迹，基于 GAE(γ,λ) 计算优势与回报。

### 通信受限的建模与控制
- 物理半径掩码：`build_adj_matrix(positions, comm_range)` 给出可通信对的上界。
- 学习邻接：`AdjPredictor` 输出软概率；阈值/`top-k` 转为稀疏边集。
- 稀疏正则：损失项中加入邻接稀疏度惩罚（`alpha_sparse * mean(adj)`），控制平均度以匹配带宽预算。

### 信息价值门控（动机与效果）
- 连续门控允许“频宽按需分配”，将带宽集中给“有新信息/关键位置”的节点，提高全局探索效率、减少重复覆盖。
- 对照实验：无门控→相同边预算下重复覆盖与无效通信增多，样本效率与稳定性下降。

### 多跳通信（两层 GAT 的意义）
- 一层 GAT 仅聚合 1-hop 信息；两层能传递 2-hop 线索（多跳），更快扩散关键区域的情报，促进分工与去重。
- 对照实验：`arch_single_gat` 收敛变慢、早期 AUC 下降。

### 训练流程（`train.py`）
1. 采样阶段（每步）
	 - 构造节点特征：位置/能量/局部探索密度 + one-hot ID。
	 - 计算邻接：物理掩码 ×（学习邻接）×（门控外积）；二值化得到图结构。
	 - Actor 采样动作；环境推进；记录 logp、价值 V(s)、奖励等到 buffer。
	 - 同步计算全局统计 `extras=[coverage, energy_total_norm, t_norm]`（仅供 Critic）。
2. 结束/Bootstrap：计算最后状态价值，GAE 生成优势与回报。
3. PPO 更新（多 epoch / mini-batch）
	 - 重新基于特征/位置计算邻接（保持可学习）；
	 - 策略损失（裁剪）、价值损失（含 value clipping）、熵正则（随 episode 衰减）；
	 - KL 近似阈值早停、梯度裁剪，提升稳定性。

### 指标与对比
- 主指标：覆盖率-回合曲线（均值±标准差）、最终覆盖率、达到阈值（如 80%）的最早回合/步数。
- 辅助指标：平均度/边更新率、每 100 步新增探索格子数、训练时间/显存峰值。
- 图表：`scripts/plot_compare.py` 输出曲线与最终值柱状图（支持多种子聚合）。

### 消融设计与意义（内置三项）
- `topo_static_phys`：仅物理邻接（去自适应），展示动态拓扑的收益。
- `topo_no_gating`：无门控（仅学习邻接），展示“信息价值引导”的带宽分配作用。
- `arch_single_gat`：单层 GAT，展示多跳信息聚合的价值。

### 公平性与带宽对齐
- 对比实验需对齐 `comm_range`/`top-k`/阈值/稀疏正则，使平均度相近，避免“带宽不同”造成偏差。
- 训练预算一致（回合数、步数、评估频率），随机种子多次重复并报告均值±标准差。

### 关键超参（常用）
- `--episodes`：训练回合数；`--steps-per-episode`：每回合步数。
- `--comm-range`：物理通信半径。
- `--top-k` / `--adj-threshold`：学习邻接的稀疏控制。
- `--alpha-sparse`：邻接稀疏正则权重。
- `--ppo-epochs` / `--clip-eps` / `--vf-clip` / `--batch-size`：PPO 超参。
- `--seed`：随机种子；`--save-interval`/`--log-interval`：保存与打印频率。
- `--abl-variant`：消融变体开关（见上文）。

### 局限性与后续方向
- 复杂度：学习邻接为 O(N²)，更大规模可考虑近邻检索/稀疏注意力/分簇。
- 经验利用：当前以 on-policy 为主，可探索混合回放与 PER 的稳健性收益。
- OOD 评测：可扩展到更大/更噪/障碍更复杂的场景以验证泛化鲁棒性。
- 连续门控形态：可引入对边的方向性门控或代价感知的通信预算调度。

### 一键全流程示例
批量运行（baseline + 三消融）并自动生成对比图：

```powershell
./scripts/run_ablations.ps1 -Episodes 3000 -StepsPerEpisode 200 -Seeds @(0,1,2,3,4) -CommRange 15 -TopK 8 -SaveInterval 200 -LogInterval 5 -AutoPlot $true
```

执行完成后查看：`logs/compare_coverage.png` 与 `logs/compare_final_bar.png`。

若只想运行训练而暂不绘图：

```powershell
./scripts/run_ablations.ps1 -AutoPlot $false
```

自定义消融集合：使用 `-Variants @( '', 'topo_static_phys', 'arch_single_gat')` 等形式；空字符串代表 baseline。

快速检查最近日志：

```powershell
Get-ChildItem .\logs -Filter training_logs_* | Sort-Object LastWriteTime -Descending | Select-Object -First 8
```
有效训练脚本
& .\.venv\Scripts\Activate.ps1; python .\train.py --episodes 2000 --steps-per-episode 1500 --comm-range 22.0 --ppo-epochs 6 --clip-eps 0.2 --adj-threshold 0.4 --alpha-sparse 5e-3 --top-k 3 --soft-adj-training --save-interval 100 --log-interval 1 --seed 42
恢复训练
C:/Users/jolyne/Desktop/12.1（11.25留档副本）/.venv/Scripts/python.exe .\train.py --episodes 2000 --steps-per-episode 1500 --comm-range 22.0 --ppo-epochs 6 --clip-eps 0.2 --adj-threshold 0.4 --alpha-sparse 5e-3 --top-k 3 --soft-adj-training --save-interval 100 --log-interval 1 --sim-save-interval 500 --resume .\checkpoints\ckpt_no_ude_ep1800.pt --seed 42


single_GAT恢复训练的部分
& .\.venv\Scripts\Activate.ps1; python .\train.py `
  --episodes 2000 --steps-per-episode 1500 `
  --comm-range 22.0 --ppo-epochs 6 --clip-eps 0.2 `
  --adj-threshold 0.4 --alpha-sparse 5e-3 --top-k 3 `
  --soft-adj-training --save-interval 100 --log-interval 1 `
  --seed 42 --abl-variant arch_single_gat `
  --resume .\checkpoints\ckpt_no_ude_ep1500.pt


$runDir = "runs\train_20260209"; New-Item -ItemType Directory -Force $runDir | Out-Null; C:/Users/jolyne/Desktop/12.1（11.25留档副本）/.venv/Scripts/python.exe .\train.py --episodes 1000 --steps-per-episode 1500 --comm-range 22 --ppo-epochs 6 --clip-eps 0.2 --adj-threshold 0.4 --alpha-sparse 5e-3 --top-k 3 --seed 42 --save-interval 100 --log-interval 1 --sim-save-interval 100



$runDir = "runs\train_20260209"; New-Item -ItemType Directory -Force $runDir | Out-Null; C:/Users/jolyne/Desktop/12.1（11.25留档副本）/.venv/Scripts/python.exe .\train.py --episodes 1000 --steps-per-episode 1500 --comm-range 22 --ppo-epochs 6 --clip-eps 0.2 --adj-threshold 0.4 --alpha-sparse 5e-3 --top-k 3 --seed 42 --save-interval 100 --log-interval 1 --sim-save-interval 100 --resume .\checkpoints\ckpt_no_ude_ep300.pt
