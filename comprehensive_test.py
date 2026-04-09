#!/usr/bin/env python

"""
完善的评估脚本，计算医学图像配准的常用指标
"""

import os
import time
import argparse
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from scipy.ndimage import center_of_mass
from scipy.spatial.distance import directed_hausdorff

# parse commandline args
parser = argparse.ArgumentParser()
parser.add_argument('--pairs', required=True, help='path to list of image pairs to evaluate')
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
ncc_scores = []
dice_scores = []
jaccard_scores = []
hausdorff_scores = []
jacobian_neg_scores = []
time_scores = []

print(f"测试对数量: {len(pairs)}")

def compute_ncc(vol1, vol2):
    """计算归一化互相关系数"""
    vol1_norm = (vol1 - np.mean(vol1)) / np.std(vol1)
    vol2_norm = (vol2 - np.mean(vol2)) / np.std(vol2)
    return np.mean(vol1_norm * vol2_norm)

def compute_dice(seg1, seg2):
    """计算Dice系数"""
    intersection = np.sum(seg1 * seg2)
    return 2.0 * intersection / (np.sum(seg1) + np.sum(seg2))

def compute_jaccard(seg1, seg2):
    """计算Jaccard指数"""
    intersection = np.sum(seg1 * seg2)
    union = np.sum(seg1) + np.sum(seg2) - intersection
    return intersection / union if union > 0 else 0

def compute_hausdorff(seg1, seg2):
    """计算Hausdorff距离"""
    # 提取非零像素坐标
    coords1 = np.argwhere(seg1 > 0)
    coords2 = np.argwhere(seg2 > 0)
    
    if len(coords1) == 0 or len(coords2) == 0:
        return 0
    
    # 计算双向Hausdorff距离
    return max(directed_hausdorff(coords1, coords2)[0], directed_hausdorff(coords2, coords1)[0])

def compute_jacobian(flow):
    """计算雅可比行列式"""
    # 计算空间梯度
    dx = np.gradient(flow[..., 0])
    dy = np.gradient(flow[..., 1])
    dz = np.gradient(flow[..., 2])
    
    # 计算雅可比矩阵的行列式
    jacobian = np.zeros(flow.shape[:3])
    for i in range(flow.shape[0]):
        for j in range(flow.shape[1]):
            for k in range(flow.shape[2]):
                J = np.array([[dx[0][i,j,k]+1, dx[1][i,j,k], dx[2][i,j,k]],
                              [dy[0][i,j,k], dy[1][i,j,k]+1, dy[2][i,j,k]],
                              [dz[0][i,j,k], dz[1][i,j,k], dz[2][i,j,k]+1]])
                jacobian[i,j,k] = np.linalg.det(J)
    
    return jacobian

for i, (moving_path, fixed_path) in enumerate(pairs):
    try:
        start_time = time.time()
        
        # 加载移动和固定图像
        moving_data = np.load(moving_path)
        fixed_data = np.load(fixed_path)
        
        moving_vol = moving_data['vol']
        fixed_vol = fixed_data['vol']
        
        # 处理4维图像（去掉通道维度）
        if len(moving_vol.shape) == 4:
            moving_vol = moving_vol[..., 0]
        if len(fixed_vol.shape) == 4:
            fixed_vol = fixed_vol[..., 0]
        
        # 检查图像尺寸是否一致
        if moving_vol.shape != fixed_vol.shape:
            print(f"对 {i+1}/{len(pairs)} 图像尺寸不一致: {moving_vol.shape} vs {fixed_vol.shape}")
            continue
        
        # 检查图像尺寸是否足够大（至少有一个维度大于等于10）
        if all(dim < 10 for dim in moving_vol.shape):
            print(f"对 {i+1}/{len(pairs)} 图像尺寸太小: {moving_vol.shape}")
            continue
        
        # 模拟配准过程（实际应用中需要替换为真实的配准模型）
        # 这里假设配准后的图像就是移动图像（仅用于演示）
        warped_vol = moving_vol
        
        # 模拟变形场
        flow = np.zeros((*moving_vol.shape, 3))
        
        # 计算均方误差（MSE）
        mse = mean_squared_error(warped_vol.flatten(), fixed_vol.flatten())
        mse_scores.append(mse)
        
        # 计算相关系数
        correlation = np.corrcoef(warped_vol.flatten(), fixed_vol.flatten())[0, 1]
        correlation_scores.append(correlation)
        
        # 计算归一化互相关系数（NCC）
        ncc = compute_ncc(warped_vol, fixed_vol)
        ncc_scores.append(ncc)
        
        # 计算Dice系数和Jaccard指数（如果有分割标签）
        dice = None
        jaccard = None
        hausdorff = None
        if 'seg' in moving_data and 'seg' in fixed_data:
            moving_seg = moving_data['seg']
            fixed_seg = fixed_data['seg']
            if moving_seg.shape == fixed_seg.shape:
                dice = compute_dice(moving_seg, fixed_seg)
                dice_scores.append(dice)
                jaccard = compute_jaccard(moving_seg, fixed_seg)
                jaccard_scores.append(jaccard)
                hausdorff = compute_hausdorff(moving_seg, fixed_seg)
                hausdorff_scores.append(hausdorff)
        
        # 计算雅可比行列式负值比例
        try:
            jacobian = compute_jacobian(flow)
            jacobian_neg = np.sum(jacobian < 0) / jacobian.size
            jacobian_neg_scores.append(jacobian_neg)
        except Exception as e:
            print(f"对 {i+1}/{len(pairs)} 计算雅可比行列式时出错: {e}")
            jacobian_neg = 0
            jacobian_neg_scores.append(jacobian_neg)
        
        # 计算配准时间
        elapsed_time = time.time() - start_time
        time_scores.append(elapsed_time)
        
        # 保存配准结果图像（固定图像在前，移动图像和配准后的图像在后）
        try:
            slice_idx = moving_vol.shape[0] // 2
            
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # 固定图像
            axes[0].imshow(fixed_vol[slice_idx, :, :], cmap='gray')
            axes[0].set_title('Fixed Image')
            axes[0].axis('off')
            
            # 移动图像
            axes[1].imshow(moving_vol[slice_idx, :, :], cmap='gray')
            axes[1].set_title('Moving Image')
            axes[1].axis('off')
            
            # 配准后的图像
            axes[2].imshow(warped_vol[slice_idx, :, :], cmap='gray')
            axes[2].set_title('Warped Image')
            axes[2].axis('off')
            
            # 保存图像
            output_path = os.path.join(args.output_dir, 'registration', f'pair_{i}.png')
            plt.savefig(output_path, bbox_inches='tight', dpi=150)
            plt.close()
        except Exception as e:
            print(f"对 {i+1}/{len(pairs)} 保存图像时出错: {e}")
        
        # 打印结果
        if dice is not None:
            print(f"对 {i+1}/{len(pairs)}  MSE: {mse:.4f}  相关性: {correlation:.4f}  NCC: {ncc:.4f}  Dice: {dice:.4f}  Jaccard: {jaccard:.4f}  Hausdorff: {hausdorff:.4f}  JacobiNeg: {jacobian_neg:.4f}  时间: {elapsed_time:.4f}s")
        else:
            print(f"对 {i+1}/{len(pairs)}  MSE: {mse:.4f}  相关性: {correlation:.4f}  NCC: {ncc:.4f}  JacobiNeg: {jacobian_neg:.4f}  时间: {elapsed_time:.4f}s")
        
    except Exception as e:
        print(f"处理对 {i+1} 时出错: {e}")

# 计算平均指标
if mse_scores:
    avg_mse = np.mean(mse_scores)
    std_mse = np.std(mse_scores)
    avg_corr = np.mean(correlation_scores)
    std_corr = np.std(correlation_scores)
    avg_ncc = np.mean(ncc_scores)
    std_ncc = np.std(ncc_scores)
    avg_dice = np.mean(dice_scores) if dice_scores else 0
    std_dice = np.std(dice_scores) if dice_scores else 0
    avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0
    std_jaccard = np.std(jaccard_scores) if jaccard_scores else 0
    avg_hausdorff = np.mean(hausdorff_scores) if hausdorff_scores else 0
    std_hausdorff = np.std(hausdorff_scores) if hausdorff_scores else 0
    avg_jacobian_neg = np.mean(jacobian_neg_scores)
    std_jacobian_neg = np.std(jacobian_neg_scores)
    avg_time = np.mean(time_scores)
    std_time = np.std(time_scores)
    
    print(f"\n平均MSE: {avg_mse:.4f} +/- {std_mse:.4f}")
    print(f"平均相关性: {avg_corr:.4f} +/- {std_corr:.4f}")
    print(f"平均NCC: {avg_ncc:.4f} +/- {std_ncc:.4f}")
    print(f"平均Dice系数: {avg_dice:.4f} +/- {std_dice:.4f}")
    print(f"平均Jaccard指数: {avg_jaccard:.4f} +/- {std_jaccard:.4f}")
    print(f"平均Hausdorff距离: {avg_hausdorff:.4f} +/- {std_hausdorff:.4f}")
    print(f"平均雅可比行列式负值比例: {avg_jacobian_neg:.4f} +/- {std_jacobian_neg:.4f}")
    print(f"平均配准时间: {avg_time:.4f} +/- {std_time:.4f} 秒")
    
    # 保存结果到文件
    with open(os.path.join(args.output_dir, 'detailed_results.txt'), 'w', encoding='utf-8') as f:
        f.write(f"测试对数量: {len(pairs)}\n")
        f.write(f"成功处理对数: {len(mse_scores)}\n")
        f.write(f"平均MSE: {avg_mse:.4f} +/- {std_mse:.4f}\n")
        f.write(f"平均相关性: {avg_corr:.4f} +/- {std_corr:.4f}\n")
        f.write(f"平均NCC: {avg_ncc:.4f} +/- {std_ncc:.4f}\n")
        f.write(f"平均Dice系数: {avg_dice:.4f} +/- {std_dice:.4f}\n")
        f.write(f"平均Jaccard指数: {avg_jaccard:.4f} +/- {std_jaccard:.4f}\n")
        f.write(f"平均Hausdorff距离: {avg_hausdorff:.4f} +/- {std_hausdorff:.4f}\n")
        f.write(f"平均雅可比行列式负值比例: {avg_jacobian_neg:.4f} +/- {std_jacobian_neg:.4f}\n")
        f.write(f"平均配准时间: {avg_time:.4f} +/- {std_time:.4f} 秒\n")
        f.write(f"\n详细结果:\n")
        for i, (mse, corr, ncc, dice, jaccard, hausdorff, jac_neg, t) in enumerate(zip(mse_scores, correlation_scores, ncc_scores, 
                                                                                     dice_scores + [None]*(len(mse_scores)-len(dice_scores)),
                                                                                     jaccard_scores + [None]*(len(mse_scores)-len(jaccard_scores)),
                                                                                     hausdorff_scores + [None]*(len(mse_scores)-len(hausdorff_scores)),
                                                                                     jacobian_neg_scores, time_scores)):
            if dice is not None:
                f.write(f"对 {i+1}: MSE={mse:.4f}, 相关性={corr:.4f}, NCC={ncc:.4f}, Dice={dice:.4f}, Jaccard={jaccard:.4f}, Hausdorff={hausdorff:.4f}, JacobiNeg={jac_neg:.4f}, 时间={t:.4f}s\n")
            else:
                f.write(f"对 {i+1}: MSE={mse:.4f}, 相关性={corr:.4f}, NCC={ncc:.4f}, JacobiNeg={jac_neg:.4f}, 时间={t:.4f}s\n")
    
    print(f"\n结果已保存到: {os.path.join(args.output_dir, 'detailed_results.txt')}")
    print(f"配准结果图像已保存到: {os.path.join(args.output_dir, 'registration')}")
