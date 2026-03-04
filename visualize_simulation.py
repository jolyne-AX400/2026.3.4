"""
实时可视化仿真脚本 - 加载训练好的模型进行可视化演示
使用方法:
    python visualize_simulation.py --ckpt checkpoints/ckpt_no_ude_ep100.pt --steps 500
"""
import os
import argparse
import torch
import matplotlib
matplotlib.use('TkAgg')  # 交互式后端
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, Circle
import numpy as np
from pathlib import Path
import time

from env import SimpleEnv
from graph_utils import build_adj_matrix
from models import ActorGAT, ActorGATSingle


def visualize_simulation(ckpt_path, steps=500, comm_range=16.0, delay=0.05, save_video=False):
    """
    实时可视化无人机探索过程
    
    Args:
        ckpt_path: checkpoint路径
        steps: 仿真步数
        comm_range: 通信范围
        delay: 帧间延迟(秒)
        save_video: 是否保存为视频帧
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    print(f"加载模型: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    node_feat_dim = ckpt.get('node_feat_dim', 8)
    abl_variant = ckpt.get('abl_variant', None)
    
    if abl_variant == 'arch_single_gat':
        actor = ActorGATSingle(node_in_dim=node_feat_dim, gat_hidden=64, action_dim=3).to(device)
    else:
        actor = ActorGAT(node_in_dim=node_feat_dim, gat_hidden=64, action_dim=3).to(device)
    
    actor.load_state_dict(ckpt['actor_state_dict'])
    actor.eval()
    
    # 创建环境
    env = SimpleEnv(seed_value=42)
    obs = env.reset()
    
    # 设置可视化
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax_map, ax_info = axes
    
    # 创建保存目录
    if save_video:
        video_dir = Path('logs/sim_video')
        video_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"开始仿真 (共{steps}步)...")
    
    for step in range(steps):
        # 获取动作
        from train import node_features_from_obs
        feats = node_features_from_obs(obs, max_energy=env.sg.V.get('ENERGY', 2500.0)).to(device)
        positions = torch.tensor([o['uav_position'] for o in obs], dtype=torch.float32).to(device)
        adj = build_adj_matrix(positions, comm_range=comm_range).to(device)
        
        with torch.no_grad():
            mean, std = actor(feats, adj)
            actions = mean  # 确定性动作
        
        # 执行动作
        next_obs, rewards, done, info = env.step(actions.cpu().numpy())
        
        # 可视化当前状态
        ax_map.clear()
        ax_info.clear()
        
        # 左图：地图 + 无人机位置 + 轨迹 + 通信连接
        map_viz = env.explored_map.copy().astype(float)
        map_viz[env.mapob == env.OB] = 0.5  # 障碍物灰色
        
        ax_map.imshow(map_viz.T, cmap='RdYlGn', origin='lower', alpha=0.7, vmin=0, vmax=1)
        
        # 绘制障碍物边框
        for x, y, w, h in env.sg.V['OBSTACLE']:
            rect = Rectangle((x, y), w, h, linewidth=1, edgecolor='black', 
                           facecolor='none', alpha=0.8)
            ax_map.add_patch(rect)
        
        # 绘制通信连接
        adj_np = adj.cpu().numpy()[0]  # 第一个batch
        uav_positions = [o['uav_position'] for o in next_obs]
        for i in range(len(uav_positions)):
            for j in range(i+1, len(uav_positions)):
                if adj_np[i, j] > 0:
                    ax_map.plot([uav_positions[i][0], uav_positions[j][0]], 
                              [uav_positions[i][1], uav_positions[j][1]], 
                              'b--', alpha=0.3, linewidth=1)
        
        # 绘制无人机轨迹
        colors = plt.cm.rainbow(np.linspace(0, 1, env.n))
        for i in range(env.n):
            if len(env.uav_paths[i]) > 1:
                path = np.array(env.uav_paths[i])
                ax_map.plot(path[:, 0], path[:, 1], '-', color=colors[i], 
                          alpha=0.4, linewidth=1.5)
        
        # 绘制无人机当前位置
        for i, (pos, energy) in enumerate(zip(uav_positions, env.energy)):
            if energy > 0:
                # 通信范围圆
                circle = Circle(pos, comm_range, color=colors[i], 
                              alpha=0.1, fill=True)
                ax_map.add_patch(circle)
                # 无人机位置
                ax_map.plot(pos[0], pos[1], 'o', color=colors[i], 
                          markersize=12, markeredgecolor='black', 
                          markeredgewidth=1.5, label=f'UAV{i+1}')
                # 能量文字
                ax_map.text(pos[0], pos[1]-3, f'{energy:.0f}', 
                          fontsize=7, ha='center', color='white',
                          bbox=dict(boxstyle='round', facecolor=colors[i], alpha=0.7))
        
        ax_map.set_xlim(0, env.mapx)
        ax_map.set_ylim(0, env.mapy)
        ax_map.set_title(f'步数: {step+1}/{steps} | 覆盖率: {info["explored_ratio"]*100:.2f}%', 
                        fontsize=14, fontweight='bold')
        ax_map.set_xlabel('X (m)')
        ax_map.set_ylabel('Y (m)')
        ax_map.legend(loc='upper right', fontsize=8, ncol=2)
        ax_map.grid(True, alpha=0.2)
        
        # 右图：统计信息
        stats_text = f"""
仿真统计信息

━━━━━━━━━━━━━━━━━━━━━━━━━━
当前步数: {step + 1} / {steps}
探索覆盖率: {info['explored_ratio']*100:.2f}%
可探索区域: {env.explorable_cells} 格
已探索格数: {np.sum(env.explored_map)} 格

━━━━━━━━━━━━━━━━━━━━━━━━━━
无人机状态:
"""
        for i in range(env.n):
            energy_pct = env.energy[i] / env.sg.V['ENERGY'] * 100
            stats_text += f"  UAV{i+1}: 能量 {env.energy[i]:.0f} ({energy_pct:.1f}%)\n"
        
        stats_text += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━
通信参数:
  通信范围: {comm_range} m
  Top-K: 2
  
环境参数:
  地图: {env.mapx}×{env.mapy} m
  障碍物: {len(env.sg.V['OBSTACLE'])} 个
  标记半径: {env.sg.V['MARK_RADIUS']} m
  单步位移: {env.sg.V['STEP_SCALE']} m
"""
        
        ax_info.text(0.05, 0.95, stats_text, transform=ax_info.transAxes,
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax_info.axis('off')
        
        plt.tight_layout()
        plt.pause(delay)
        
        # 保存帧
        if save_video and step % 10 == 0:
            fig.savefig(video_dir / f'frame_{step:04d}.png', dpi=100)
        
        obs = next_obs
        
        if done:
            print(f"仿真结束 (第{step+1}步)")
            break
    
    print(f"\n最终覆盖率: {info['explored_ratio']*100:.2f}%")
    print("按任意键关闭窗口...")
    plt.ioff()
    plt.show()
    
    if save_video:
        print(f"\n视频帧已保存至: {video_dir}")
        print("可使用 ffmpeg 合成视频:")
        print(f"  ffmpeg -framerate 20 -i {video_dir}/frame_%04d.png -c:v libx264 -pix_fmt yuv420p simulation.mp4")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='可视化无人机探索仿真')
    parser.add_argument('--ckpt', type=str, default='checkpoints/ckpt_no_ude_ep100.pt',
                       help='Checkpoint路径')
    parser.add_argument('--steps', type=int, default=500, help='仿真步数')
    parser.add_argument('--comm-range', type=float, default=16.0, help='通信范围')
    parser.add_argument('--delay', type=float, default=0.05, help='帧间延迟(秒)')
    parser.add_argument('--save-video', action='store_true', help='保存视频帧')
    
    args = parser.parse_args()
    
    visualize_simulation(
        ckpt_path=args.ckpt,
        steps=args.steps,
        comm_range=args.comm_range,
        delay=args.delay,
        save_video=args.save_video
    )
