import torch

# 检查 CUDA 是否可用
if torch.cuda.is_available():
    print("✅ PyTorch 可以使用 GPU！")
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"GPU 数量: {torch.cuda.device_count()}")
    print(f"当前 GPU 名称: {torch.cuda.get_device_name(0)}")
else:
    print("❌ PyTorch 无法使用 GPU。")
    print("可能原因：未安装 CUDA 版本的 PyTorch，或无 NVIDIA GPU，或驱动问题。")