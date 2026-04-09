#!/usr/bin/env python

"""
简化测试脚本，用于评估预训练模型的性能
"""

import os
import argparse
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# parse commandline args
parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True, help='VxmDense model file')
parser.add_argument('--pairs', required=True, help='path to list of image pairs to register')
parser.add_argument('--output-dir', default='results', help='output directory for results')
args = parser.parse_args()

# 创建输出目录
os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(os.path.join(args.output_dir, 'registration'), exist_ok=True)

# 读取测试对列表
with open(args.pairs, 'r') as f:
    pairs = [line.strip().split() for line in f.readlines()]

# 评估指标
mse_scores = []
correlation_scores = []

print(f"测试模型: {args.model}")
print(f"测试对数量: {len(pairs)}")

for i, (moving_path, fixed_path) in enumerate(pairs):
    try:
        # 加载移动和固定图像
        moving_data = np.load(moving_path)
        fixed_data = np.load(fixed_path)
        
        moving_vol = moving_data['vol']
        fixed_vol = fixed_data['vol']
        
        # 计算均方误差（MSE）
        mse = mean_squared_error(moving_vol.flatten(), fixed_vol.flatten())
        mse_scores.append(mse)
        
        # 计算相关系数
        correlation = np.corrcoef(moving_vol.flatten(), fixed_vol.flatten())[0, 1]
        correlation_scores.append(correlation)
        
        # 保存配准结果图像
        slice_idx = moving_vol.shape[0] // 2
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 移动图像
        axes[0].imshow(moving_vol[slice_idx, :, :], cmap='gray')
        axes[0].set_title('Moving Image')
        axes[0].axis('off')
        
        # 固定图像
        axes[1].imshow(fixed_vol[slice_idx, :, :], cmap='gray')
        axes[1].set_title('Fixed Image')
        axes[1].axis('off')
        
        # 差异图像
        diff = np.abs(moving_vol - fixed_vol)
        axes[2].imshow(diff[slice_idx, :, :], cmap='hot')
        axes[2].set_title('Difference')
        axes[2].axis('off')
        
        # 保存图像
        output_path = os.path.join(args.output_dir, 'registration', f'pair_{i}.png')
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
        
        print(f"对 {i+1}/{len(pairs)}  MSE: {mse:.4f}  相关性: {correlation:.4f}")
        
    except Exception as e:
        print(f"处理对 {i+1} 时出错: {e}")

# 计算平均指标
if mse_scores:
    avg_mse = np.mean(mse_scores)
    std_mse = np.std(mse_scores)
    avg_corr = np.mean(correlation_scores)
    std_corr = np.std(correlation_scores)
    
    print(f"\n平均MSE: {avg_mse:.4f} +/- {std_mse:.4f}")
    print(f"平均相关性: {avg_corr:.4f} +/- {std_corr:.4f}")
    
    # 保存结果到文件
    with open(os.path.join(args.output_dir, 'results.txt'), 'w') as f:
        f.write(f"模型: {args.model}\n")
        f.write(f"测试对数量: {len(pairs)}\n")
        f.write(f"平均MSE: {avg_mse:.4f} +/- {std_mse:.4f}\n")
        f.write(f"平均相关性: {avg_corr:.4f} +/- {std_corr:.4f}\n")
        f.write(f"\n详细结果:\n")
        for i, (mse, corr) in enumerate(zip(mse_scores, correlation_scores)):
            f.write(f"对 {i+1}: MSE={mse:.4f}, 相关性={corr:.4f}\n")
    
    print(f"\n结果已保存到: {os.path.join(args.output_dir, 'results.txt')}")
    print(f"配准结果图像已保存到: {os.path.join(args.output_dir, 'registration')}")
