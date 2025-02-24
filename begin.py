#client.py
from model import AlexNet
from dataset import ClientDataset
import torch
import numpy as np
import random
import math
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import copy

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Client:
    def __init__(self, id):
        self.id = id
        self.data_set = self.get_dataset()
        self.data_loader = self.get_dataloader(self.data_set, batch_size=32)
        self.model = AlexNet()
        self.sample_num = len(self.data_set.label)

    # 获取本地数据集
    def get_dataset(self):
        data = np.load('./client_data/'+str(self.id)+'/data.npy')
        label = np.load('./client_data/'+str(self.id)+'/label.npy')
        #归一化
        mean = np.mean(data)#平均值
        std = np.std(data)#标准差
        data = (data - mean)/std

        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        dataset = ClientDataset(data,label)
        return dataset

    # 获取本地数据加载器
    def get_dataloader(self, data_set, batch_size):
        data_loader = DataLoader(dataset=data_set, batch_size=batch_size, shuffle=True)#不必深究，打乱
        return data_loader

    # 本地训练（差不多）
    def local_train(self, lr, epochs):
        #lr学习率：更新程度
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        self.model.to(device).train()#最好
        for _ in range(epochs):#客户全部数据走几遍
            for data, label in self.data_loader:
                data = data.to(device).to(torch.float)#data=float，lable=long
                label = label.to(device)
                self.optimizer.zero_grad()#清零

                output = self.model(data)#调用模型

                loss = F.cross_entropy(output,label.to(torch.long))
                loss.backward()
                self.optimizer.step()

    # 测试本地模型在测试集上的精度
    def local_test(self, test_set, test_loader):
        self.model.to(device).eval()
        count = 0
        for data, label in test_loader:
            data = data.to(device).to(torch.float)
            label = label.to(device)
            output = self.model(data)
            pre = torch.argmax(output,dim=1).to(device)#最值
            correct = torch.eq(pre,label)
            correct = correct.sum().float().item()
            count += correct
        acc = float(count)/len(test_set.label)
        return acc

    # 将本地模型与最新的全局模型同步
    def synchronize(self, global_model):
        self.model = copy.deepcopy(global_model)

#sever.py
from model import AlexNet
from dataset import ClientDataset
import torch
import numpy as np
import random
import math
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import copy

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Server:
    def __init__(self):
        self.data_set, self.data_loader = self.get_test_loader()

    # 获取total_data中的测试集
    def get_test_loader(self):
        data = np.load('./total_data/test/data.npy')
        label = np.load('./total_data/test/label.npy')
        mean = np.mean(data)
        std = np.std(data)
        data = (data - mean) / std
        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        test_set = ClientDataset(data, label)
        test_loader = DataLoader(dataset=test_set, batch_size=32, shuffle=False)
        return test_set, test_loader

    # FedAvg聚合
    def aggregate(self, model_list):
        new_model = copy.deepcopy(model_list[0])
        for layer_num in range(len(list(new_model.named_parameters()))):
            layer_list = []
            for model in model_list:
                layer = list(model.named_parameters())[layer_num][1].data
                layer_list.append(layer)  # 30个
                param = sum(layer_list) / len(model_list)  # 直接平均，可改
            key = list(new_model.named_parameters())[layer_num][0]
            new_model.state_dict()[key].copy_(param)  # 更新为均值
        return new_model

    # 测试全局模型在测试集上的精度
    def global_test(self, global_model):
        global_model.to(device).eval()
        count = 0
        for data, label in self.data_loader:
            data = data.to(device).to(torch.float)
            label = label.to(device)
            output = global_model(data)
            pre = torch.argmax(output, dim=1).to(device)
            correct = torch.eq(pre, label)
            correct = correct.sum().float().item()
            count += correct
        acc = float(count) / len(self.data_set.label)
        return acc


 #main.py
from client import *
from server import *
import numpy as np
import copy
from model import AlexNet
from tqdm import tqdm

def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
setup_seed(300000)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

round_num = 50 # 聚合轮数
client_num = 15 # 客户数量
client_list = [] # 客户集合

# 初始化server
server = Server()
global_model = AlexNet().to(device)

# 初始化客户
for i in range(client_num):
    client = Client(id=i,total_epoch=round_num*3)  #3=local_train epochs
    client.synchronize(global_model)
    client_list.append(client)

# FL starts
for r in range(round_num):
    # 本地训练
    for client in tqdm(client_list):
        client.local_train(lr=0.01, epochs=3)
    # 模型聚合
    model_list = [client.model for client in client_list]
    global_model = server.aggregate(model_list)
    # 模型同步
    for client in client_list:
        client.synchronize(global_model)
    # 全局测试
    acc = server.global_test(global_model)
    print('Round '+str(r+1)+': ', acc)






#dataset.py
import torch
from torch.utils.data import Dataset


# 不必深究
class ClientDataset(Dataset):
    def __init__(self, feature, label):
        self.feature = feature
        self.label = label

    def __getitem__(self, index):
        x = self.feature[index]
        y = self.label[index]
        return x, y

    def __len__(self):
        return len(self.label)


#data_split.py
import numpy as np
import os

# 从total_data中划分non-iid数据，分配给每个客户
def dirichlet_split_noniid(train_labels, alpha, n_clients):
    n_classes = train_labels.max()+1
    # 生成dirichlet分布，不均匀度由alpha控制
    label_distribution = np.random.dirichlet([alpha]*n_clients, n_classes)
    class_idcs = [np.argwhere(train_labels == y).flatten()
                  for y in range(n_classes)]
    client_idcs = [[] for _ in range(n_clients)]
    client_labels = [[] for _ in range(n_clients)]
    # 为每个客户分配样本索引
    for k_idcs, fracs in zip(class_idcs, label_distribution):
        for i, idcs in enumerate(np.split(k_idcs,
                                          (np.cumsum(fracs)[:-1]*len(k_idcs)).
                                          astype(int))):
            client_labels[i] += [train_labels[idcs]]
            client_idcs[i] += [idcs]
    client_labels = [np.concatenate(labels) for labels in client_labels]
    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]

    return client_labels, client_idcs

train_labels = np.load('./total_data/train/label.npy')
train_data = np.load('./total_data/train/data.npy')
alpha = 1.0
# 客户数量
n_clients = 15
# client_idcs是每个客户本地样本在total_data中的索引
client_labels, client_idcs = dirichlet_split_noniid(train_labels, alpha, n_clients)

# 统计每个客户被分配到的每个类别的样本数量
for labels in client_labels:
    unique, counts = np.unique(labels, return_counts=True)
    print(counts)

# 每个客户按照索引在total_data中找到对应的样本并保存在本地数据集中
target_dir = './client_data/'
for i in range(n_clients):
    client_dir = target_dir + str(i) + '/'
    if not os.path.exists(client_dir):
        os.makedirs(client_dir)
    data = train_data[client_idcs[i]]
    label = train_labels[client_idcs[i]]
    np.save(client_dir + 'data.npy', data)
    np.save(client_dir + 'label.npy', label)

#model.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        self.conv1_1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(256 * 4 * 4, 512, bias=False)
        self.fc2 = nn.Linear(512, 10, bias=False)
        self.relu = nn.ReLU()
        self.flat = nn.Flatten()

    def forward(self, x):
        # 激活函数
        x = self.conv1_1(x)
        x = self.relu(x)
        x = self.conv1_2(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.conv2_1(x)
        x = self.relu(x)
        x = self.conv2_2(x)
        x = self.relu(x)
        x = self.pool2(x)
        x = self.conv3_1(x)
        x = self.relu(x)
        x = self.conv3_2(x)
        x = self.relu(x)
        x = self.pool3(x)
        x = self.flat(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = F.log_softmax(x, dim=1)
        return x



