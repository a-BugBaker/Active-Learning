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
        data = (data - mean)/std
        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        test_set = ClientDataset(data,label)
        test_loader = DataLoader(dataset=test_set, batch_size=32, shuffle=False)
        return test_set, test_loader
    
    # FedAvg聚合
    def aggregate(self, model_list):
        new_model = copy.deepcopy(model_list[0])
        for layer_num in range(len(list(new_model.named_parameters()))):
            layer_list = []
            for model in model_list:
                layer = list(model.named_parameters())[layer_num][1].data
                layer_list.append(layer) #30个
                param = sum(layer_list)/len(model_list)#直接平均，可改
            key = list(new_model.named_parameters())[layer_num][0]
            new_model.state_dict()[key].copy_(param) #更新为均值
        return new_model
    
    # 测试全局模型在测试集上的精度
    def global_test(self, global_model):
        global_model.to(device).eval()
        count = 0
        for data, label in self.data_loader:
            data = data.to(device).to(torch.float)
            label = label.to(device)
            output = global_model(data)
            pre = torch.argmax(output,dim=1).to(device)
            correct = torch.eq(pre,label)
            correct = correct.sum().float().item()
            count += correct
        acc = float(count)/len(self.data_set.label)
        return acc