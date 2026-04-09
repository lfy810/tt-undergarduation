import os
import numpy as np
import nibabel as nib

# 设置输入和输出目录
input_dir = 'data/disc1'
train_output_dir = 'data/oasis/train'
test_output_dir = 'data/oasis/test'

# 确保输出目录存在
os.makedirs(train_output_dir, exist_ok=True)
os.makedirs(test_output_dir, exist_ok=True)

# 收集所有NIfTI文件和.img/.hdr文件
nifti_files = []
for root, dirs, files in os.walk(input_dir):
    for file in files:
        if file.endswith('.nii') or file.endswith('.nii.gz'):
            nifti_files.append(os.path.join(root, file))
        elif file.endswith('.img'):
            # 检查对应的.hdr文件是否存在
            hdr_path = os.path.join(root, file.replace('.img', '.hdr'))
            if os.path.exists(hdr_path):
                nifti_files.append(os.path.join(root, file))

# 划分训练和测试集（80%训练，20%测试）
total_files = len(nifti_files)
train_size = int(total_files * 0.8)
train_files = nifti_files[:train_size]
test_files = nifti_files[train_size:]

# 转换训练集
print(f"转换训练集：{len(train_files)}个文件")
for i, file_path in enumerate(train_files):
    try:
        # 加载NIfTI文件
        img = nib.load(file_path)
        vol = img.get_fdata()
        
        # 归一化到0-1范围
        vol = (vol - vol.min()) / (vol.max() - vol.min())
        
        # 生成简单的分割
        seg = np.zeros_like(vol, dtype=np.int32)
        seg[vol > 0.1] = 1
        
        # 保存为npz文件
        output_path = os.path.join(train_output_dir, f'scan_{i}.npz')
        np.savez(output_path, vol=vol, seg=seg)
        print(f"转换完成：{output_path}")
    except Exception as e:
        print(f"转换失败 {file_path}: {e}")

# 转换测试集
print(f"\n转换测试集：{len(test_files)}个文件")
for i, file_path in enumerate(test_files):
    try:
        # 加载NIfTI文件
        img = nib.load(file_path)
        vol = img.get_fdata()
        
        # 归一化到0-1范围
        vol = (vol - vol.min()) / (vol.max() - vol.min())
        
        # 生成简单的分割
        seg = np.zeros_like(vol, dtype=np.int32)
        seg[vol > 0.1] = 1
        
        # 保存为npz文件
        output_path = os.path.join(test_output_dir, f'scan_{i}.npz')
        np.savez(output_path, vol=vol, seg=seg)
        print(f"转换完成：{output_path}")
    except Exception as e:
        print(f"转换失败 {file_path}: {e}")

print(f"\n数据转换完成！")
print(f"训练集：{len(train_files)}个文件")
print(f"测试集：{len(test_files)}个文件")
