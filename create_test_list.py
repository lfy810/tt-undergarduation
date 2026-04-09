import os
import argparse

# 解析命令行参数
parser = argparse.ArgumentParser()
parser.add_argument('--input-dir', default='data/oasis/test', help='输入数据目录')
parser.add_argument('--output-file', default='test_pairs.txt', help='输出测试对列表文件')
args = parser.parse_args()

# 设置数据目录
data_dir = args.input_dir

# 检查目录是否存在
if not os.path.exists(data_dir):
    print(f"错误：目录 {data_dir} 不存在")
    exit(1)

# 获取所有npz文件
files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz')]

# 检查是否有足够的文件
if len(files) < 2:
    print(f"错误：目录 {data_dir} 中没有足够的npz文件")
    exit(1)

# 创建测试对列表
with open(args.output_file, "w") as f:
    for i in range(len(files) // 2):
        moving = files[i * 2]
        fixed = files[i * 2 + 1]
        f.write(f"{moving} {fixed}\n")

print(f"创建了 {len(files)//2} 个测试对")
