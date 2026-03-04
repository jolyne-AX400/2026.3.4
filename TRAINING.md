# 高复杂度环境训练指南

## 环境说明

这个新环境在相同的100×100米地图上，通过调整参数大幅提升了难度：

- **探索覆盖更精细**：标记半径从2米降到1米，每一步覆盖面积减少75%，需要更密集的探索路径
- **移动更慢**：单步位移从2.0米降到1.2米，移动更精细，对路径规划要求更高
- **资源更紧张**：总能量从2000增加到2500，但相对要求更严苛
- **效率压力更早**：惩罚暖启动从1200步缩短到600步，无人机必须更早开始考虑能量效率

环境包含67个障碍物，模拟真实城市：办公楼、商业中心、中央广场（四向开口）、住宅区、工业园区。这个配置充分考验系统的多智能体协同、通信优化和精细路径规划能力。

## 训练指令

启动高复杂度训练：

```powershell
& .\.venv\Scripts\Activate.ps1; python .\train.py --episodes 3000 --steps-per-episode 1800 --comm-range 16 --ppo-epochs 8 --clip-eps 0.2 --adj-threshold 0.35 --alpha-sparse 8e-3 --top-k 2 --soft-adj-training --save-interval 100 --log-interval 1 --seed 42
```

**关键参数**：
- `--episodes 3000`：训练3000轮
- `--steps-per-episode 1800`：每轮1800步
- `--comm-range 16`：通信范围仅16米（地图对角线的11%），强制多跳通信
- `--top-k 2`：每个无人机最多连接2个邻居
- `--ppo-epochs 8`：8轮PPO优化，充分学习
- `--save-interval 100`：每100轮保存一次模型

## 实时仿真

训练过程中会定期保存检查点（checkpoint）。查看仿真效果（例如查看100轮后的模型）：

```powershell
& .\.venv\Scripts\Activate.ps1; python .\visualize_simulation.py --ckpt checkpoints/ckpt_no_ude_ep100.pt --steps 800 --comm-range 16 --delay 0.03
```

这会打开一个实时窗口，展示无人机的探索过程：
- **左侧**：地图 + 无人机位置 + 轨迹 + 通信连接
- **右侧**：覆盖率、能量状态等实时信息

也可以保存视频供离线观看：

```powershell
& .\.venv\Scripts\Activate.ps1; python .\visualize_simulation.py --ckpt checkpoints/ckpt_no_ude_ep500.pt --steps 1200 --save-video
```

然后用FFmpeg合成MP4：

```powershell
ffmpeg -framerate 20 -i logs/sim_video/frame_%04d.png -c:v libx264 -pix_fmt yuv420p simulation.mp4
```

## 预期结果

在这个极限环保下，高效的多智能体协作策略能达到60-80%的探索覆盖率。该配置充分展示了项目在资源受限、通信受限场景中的技术优势。
