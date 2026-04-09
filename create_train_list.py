import os

# 设置数据目录
data_dir = "data/oasis/train"
# 获取所有npz文件
files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz')]

# 创建训练列表
with open("train_list.txt", "w") as f:
    for file in files:
        f.write(f"{file}\n")

print(f"创建了 {len(files)} 个训练文件")
