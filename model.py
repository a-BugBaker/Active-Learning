import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
# class AlexNet(nn.Module):
#     def __init__(self):
#         super(AlexNet, self).__init__()
#         self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
#         self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
#         self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
#         self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
#         self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
#         self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
#         self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)
#         self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)
#         self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
#         self.fc1 = nn.Linear(256*4*4, 512, bias=False)
#         self.fc2 = nn.Linear(512, 10, bias=False)
#         self.relu = nn.ReLU()
#         self.flat = nn.Flatten()
#
#     def forward(self, x):
#         #激活函数
#         x = x.float()
#         x = self.conv1_1(x)
#         x = self.relu(x)
#         x = self.conv1_2(x)
#         x = self.relu(x)
#         x = self.pool1(x)
#         x = self.conv2_1(x)
#         x = self.relu(x)
#         x = self.conv2_2(x)
#         x = self.relu(x)
#         x = self.pool2(x)
#         x = self.conv3_1(x)
#         x = self.relu(x)
#         x = self.conv3_2(x)
#         x = self.relu(x)
#         x = self.pool3(x)
#         x = self.flat(x)
#         x = self.fc1(x)
#         x = self.relu(x)
#         x = self.fc2(x)
#         x = F.log_softmax(x,dim=1)
#         return x
#
from torchvision.models.resnet import ResNet18_Weights

class ResNet(nn.Module):#resnet18
    def __init__(self, num_classes=10):
        super(ResNet, self).__init__()

        # 加载官方 ResNet-18 模型（不加载预训练权重）
        resnet18 = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        # 适配 CIFAR-10 的 32x32 输入（修改第一层卷积）
        resnet18.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,  # 原始为7x7，改为3x3适配小尺寸输入
            stride=1,  # 原始为2，改为1
            padding=1,  # 保持分辨率
            bias=False
        )

        # 移除原始的第一个最大池化层（避免分辨率降得太快）
        resnet18.maxpool = nn.Identity()

        # 替换最后的全连接层
        resnet18.fc = nn.Linear(
            in_features=512,  # ResNet-18最后一层特征维度为512
            out_features=num_classes
        )

        self.model = resnet18

    def forward(self, x):
        x = self.model(x)
        return F.log_softmax(x, dim=1)


# 使用示例


class BasicBlock(nn.Module):
    #基础残差块，保持与AlexNet类似的通道数增长

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet_1(nn.Module):  # 保持类名不变
    def __init__(self):
        super(ResNet_1, self).__init__()
        # 初始卷积层（保持与原始AlexNet类似的通道数）
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        # 残差块序列（替代原始AlexNet的卷积层）
        self.conv1_2 = BasicBlock(64, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2_1 = BasicBlock(64, 128, stride=2)
        self.conv2_2 = BasicBlock(128, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3_1 = BasicBlock(128, 256, stride=2)
        self.conv3_2 = BasicBlock(256, 256)
        self.pool3 = nn.AdaptiveAvgPool2d((4, 4))  # 自适应池化代替原始池化

        # 全连接层（保持原始接口名称）
        self.fc1 = nn.Linear(256 * 4 * 4, 512, bias=False)
        self.fc2 = nn.Linear(512, 10, bias=False)
        self.flat = nn.Flatten()

    def forward(self, x):
        x = x.float()  # 保持原始类型转换

        # 第一阶段
        x = F.relu(self.bn1(self.conv1_1(x)))
        x = self.conv1_2(x)
        x = self.pool1(x)

        # 第二阶段
        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.pool2(x)

        # 第三阶段
        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.pool3(x)

        # 全连接层
        x = self.flat(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)