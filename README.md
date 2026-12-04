# 实验五 CNN-卷积神经网络

## 实验目的

使用卷积神经网络（CNN）在MNIST手写数字数据集上进行分类

## 实验内容

1. 补全代码
2. 成功运行并分析结果
3. 完成实验报告

## 实验结果与总结

1. 导入必要的PyTorch库和工具


```python
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets,transforms
import matplotlib.pyplot as plt
```

torch:PyTorch深度学习框架核心  
torch.nn: 神经网络模块  
torch.nn.functional: 函数式接口  
torch.optim: 优化算法  
matplotlib.pyplot: 数据可视化  
torchvision: 计算机视觉相关工具,包含datasets(常用数据集)和transforms(数据预处理变换)  

由于本实验容易遇到Python进程里加载了多个libiomp5md.dll,导致OpenMP 运行库重复加载,所以要导入os库并在导入torch库前设置"KMP_DUPLICATE_LIB_OK"参数为True

2. 准备工作


```python
batch_size = 512 
device = torch.device('cuda' if torch.cuda.is_available()else 'cpu')
```

批处理大小即每次训练或测试时处理的样本数量=512，计算设备优先选择GPU，不支持再使用CPU计算

3. 数据加载部分


```python
trainloader = torch.utils.data.DataLoader(datasets.MNIST('data',train=True,download = True, 
        transform=transforms.Compose([transforms.ToTensor()])),batch_size=batch_size,shuffle=True) 
testloader = torch.utils.data.DataLoader(datasets.MNIST('data',train=False,download=True,
        transform=transforms.Compose([transforms.ToTensor()])),batch_size=batch_size,shuffle=True)
```

datasets.MNIST: 加载MNIST手写数字数据集  
'data': 数据集存储目录  
train=True: 加载训练集与测试集    
download=True: 如果本地没有则下载数据集  
transform=transforms.Compose([transforms.ToTensor()]): 数据转换管道  
transforms.ToTensor(): 将PIL图像或numpy数组转换为PyTorch张量，同时将像素值从[0,255]缩放到[0.0,1.0]，将图像从(H,W,C)转换为(C,H,W)格式（通道优先）  
batch_size=batch_size: 批处理大小  
shuffle=True: 每个epoch打乱数据顺序，避免模型学习到数据顺序  

4. 定义神经网络类，继承自nn.Module 


```python
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)  # 输入通道1，输出通道6，卷积核5x5
        self.conv2 = nn.Conv2d(6, 16, 5)  # 输入通道6，输出通道16，卷积核5x5
        self.fc1 = nn.Linear(16 * 4 * 4, 128)  # 全连接层，输入16*4*4=256，输出128
        self.fc2 = nn.Linear(128, 84)  # 全连接层，输入128，输出84
        self.clf = nn.Linear(84, 10)  # 分类层，输入84，输出10
    
    def forward(self, x):
        # conv1
        x = self.conv1(x)
        # 激活函数sigmoid()
        x = F.sigmoid(x)
        # 平均池化层，kernel=2x2，步长2
        x = F.avg_pool2d(x, kernel_size=2, stride=2)
        
        # conv2
        x = self.conv2(x)
        # 激活函数sigmoid()
        x = F.sigmoid(x)
        # 平均池化层，2x2，步长2
        x = F.avg_pool2d(x, kernel_size=2, stride=2)
        
        # 展开，从第1维开始展开
        x = x.view(x.size(0), -1)
        
        # 全连接层1
        x = self.fc1(x)
        # 激活函数sigmoid()
        x = F.sigmoid(x)
        
        # 全连接层2
        x = self.fc2(x)
        # 激活函数sigmoid()
        x = F.sigmoid(x)
        
        # 分类层
        x = self.clf(x)
        return x
```

5. 训练准备


```python
model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
model
```




    Net(
      (conv1): Conv2d(1, 6, kernel_size=(5, 5), stride=(1, 1))
      (conv2): Conv2d(6, 16, kernel_size=(5, 5), stride=(1, 1))
      (fc1): Linear(in_features=256, out_features=128, bias=True)
      (fc2): Linear(in_features=128, out_features=84, bias=True)
      (clf): Linear(in_features=84, out_features=10, bias=True)
    )




```python
epochs = 30
accs, losses = [], []
```

创建网络实例并移动到指定设备  
创建优化器，model.parameters(): 获取模型中所有需要训练的参数，lr=1e-2: 学习率0.01  
训练总轮数=30，一个epoch表示模型看过一次完整训练集  
初始化列表，用于存储每个epoch的准确率和损失值  

6. 循环训练与测试评估


```python
for epoch in range(epochs):
    # 训练阶段
    model.train()
    for batch_idx, (x, y) in enumerate(trainloader):# 遍历训练数据加载器
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad() # 梯度清零
        out = model(x) # 前向传播
        loss = F.cross_entropy(out, y)
        loss.backward()# 反向传播
        optimizer.step() # 参数更新
    
    # 测试阶段
    model.eval()
    correct = 0  # 正确预测的样本数
    test_loss = 0 # 累计测试损失
    with torch.no_grad():# 在测试阶段不需要计算梯度，节省内存和计算资源
        for batch_idx, (x, y) in enumerate(testloader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            test_loss += F.cross_entropy(out, y).item()
            pred = out.max(dim=1, keepdim=True)[1]
            correct += pred.eq(y.view_as(pred)).sum().item()
    
    acc = correct / len(testloader.dataset)# 计算该epoch的准确率
    test_loss = test_loss / (batch_idx + 1) # 计算平均损失
    accs.append(acc)
    losses.append(test_loss)
    print('epoch: {}, loss: {:.4f}, acc: {:.4f}'.format(epoch, test_loss, acc))
```

    epoch: 0, loss: 1.4279, acc: 0.4493
    epoch: 1, loss: 0.3262, acc: 0.9000
    epoch: 2, loss: 0.1657, acc: 0.9480
    epoch: 3, loss: 0.1019, acc: 0.9679
    epoch: 4, loss: 0.0860, acc: 0.9743
    epoch: 5, loss: 0.0576, acc: 0.9812
    epoch: 6, loss: 0.0654, acc: 0.9785
    epoch: 7, loss: 0.0506, acc: 0.9846
    epoch: 8, loss: 0.0560, acc: 0.9831
    epoch: 9, loss: 0.0454, acc: 0.9865
    epoch: 10, loss: 0.0408, acc: 0.9867
    epoch: 11, loss: 0.0463, acc: 0.9856
    epoch: 12, loss: 0.0412, acc: 0.9879
    epoch: 13, loss: 0.0443, acc: 0.9867
    epoch: 14, loss: 0.0379, acc: 0.9874
    epoch: 15, loss: 0.0381, acc: 0.9873
    epoch: 16, loss: 0.0412, acc: 0.9874
    epoch: 17, loss: 0.0407, acc: 0.9870
    epoch: 18, loss: 0.0416, acc: 0.9878
    epoch: 19, loss: 0.0455, acc: 0.9864
    epoch: 20, loss: 0.0440, acc: 0.9871
    epoch: 21, loss: 0.0377, acc: 0.9887
    epoch: 22, loss: 0.0355, acc: 0.9894
    epoch: 23, loss: 0.0441, acc: 0.9870
    epoch: 24, loss: 0.0387, acc: 0.9894
    epoch: 25, loss: 0.0421, acc: 0.9874
    epoch: 26, loss: 0.0398, acc: 0.9890
    epoch: 27, loss: 0.0385, acc: 0.9895
    epoch: 28, loss: 0.0436, acc: 0.9875
    epoch: 29, loss: 0.0379, acc: 0.9895
    

7. 可视化特征图


```python
model.eval()
with torch.no_grad():
    # 获取一批测试数据
    x, y = next(iter(testloader))
    x = x[:5].to(device)  # 只取前5个样本
    
    # 获取特征图
    feature1 = F.sigmoid(model.conv1(x))
    feature1 = F.avg_pool2d(feature1, kernel_size=2, stride=2)
    feature2 = F.sigmoid(model.conv2(feature1))
    feature2 = F.avg_pool2d(feature2, kernel_size=2, stride=2)
    
    n = 5
    img = x.detach().cpu().numpy()[:n]
    feature_map1 = feature1.detach().cpu().numpy()[:n]
    feature_map2 = feature2.detach().cpu().numpy()[:n]
    
    fig, ax = plt.subplots(3, n, figsize=(10, 6))
    for i in range(n):
        ax[0, i].imshow(img[i].squeeze(), cmap='gray')  # 原始图像
        ax[0, i].axis('off')
        ax[1, i].imshow(feature_map1[i].sum(0), cmap='gray')  # 第一层特征图
        ax[1, i].axis('off')
        ax[2, i].imshow(feature_map2[i].sum(0), cmap='gray')  # 第二层特征图
        ax[2, i].axis('off')
    
    plt.tight_layout()
    plt.show()
```


    
![png](output.png)
    


## 实验小结

  本次实验使用 PyTorch 构建并训练了卷积神经网络，实现了对 MNIST 手写数字的分类。进一步理解了卷积层提取图像特征、池化层缩小特征图尺寸以及全连接层完成分类的作用，也熟悉了数据加载、前向传播、损失计算、反向传播和参数更新的基本过程。  
  实验采用交叉熵损失函数和 Adam 优化器进行训练。经过 30 轮训练，模型的测试准确率由第一轮的 44.93% 提升至最后一轮的 98.95%，测试损失由 1.4279 降至 0.0379。训练后期的准确率和损失存在一定波动，但整体趋于稳定，表明模型能够较好地识别测试集中的手写数字。  
