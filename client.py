
from model import AlexNet
from dataset import DatasetELabels,DatasetTrain
import torch
import numpy as np
import random
import math
from torch.utils.data import DataLoader
import torch.nn.functional as F
import copy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Client:
    def __init__(self, id, total_epoch,lable_cost=1.0):
        self.id = id
        self.label_cost = lable_cost
        self.total_cost = 0
        self.data_set_e = self.get_dataset_e()
        self.data_set_t = self.get_dataset_t()
        self.data_loader = self.get_dataloader(self.data_set_t, batch_size=32)
        self.model = AlexNet()
        self.num_to_label = len(self.data_set_e) // total_epoch
        self.total_epoch_should=total_epoch
        self.total_epochs=0
        self.round=0

    def get_dataset_e(self):
        return DatasetELabels(f'./client_data/{self.id}/data.npy', f'./client_data/{self.id}/label.npy')

    def get_dataset_t(self):
        return DatasetTrain( f'./client_data/{self.id}/data.npy',
                            f'./client_data/{self.id}/label.npy', 32)

    # 只有训练集参与训练
    def get_dataloader(self, dataset, batch_size):
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)

    def simulate_label(self, data_indices):
        label_data = np.load(f'./client_data/{self.id}/label.npy')
        return label_data[data_indices]

    # 定义前后两种主动学习
    def active_learn_1(self):#hard（方差小）标注

        variances = []
        for idx, (data, _) in enumerate(self.data_set_e):
            data_tensor = data.unsqueeze(0).to(device)
            output = self.model(data_tensor)
            probs = torch.softmax(output, dim=1)
            variance = torch.var(probs, dim=1).item()
            variances.append((idx, variance))#数据集下标,方差
        variances.sort(key=lambda x: x[1])
        selected_indices = [idx for idx, _ in variances[:int(self.num_to_label)]]

        selected_data = self.data_set_e.data[selected_indices]
        #selected_label=[id for _,id,_ in variances[:int(self.num_to_label)]]
        #labels = self.simulate_label(selected_label)
        labels=self.data_set_e.labels[selected_indices]
        self.data_set_t.add_data(selected_data, labels)
        self.data_set_e.remove_indices(selected_indices)
        self.total_cost += len(selected_indices) * self.label_cost

    def active_learn_2(self, threshold):  # 概率阈值标注
        labels = []
        indices = []
        for idx, (data, _) in enumerate(self.data_set_e):
            data_tensor = data.unsqueeze(0).to(device)
            output = self.model(data_tensor)
            probs = torch.softmax(output, dim=1)
            # variance = torch.var(probs, dim=1)
            max_value, new_label = torch.max(probs, dim=1)
            if max_value > threshold:
                labels.append(new_label.squeeze().cpu().numpy())
                indices.append(idx)

        # 挑选大于阈值的数据
        datas = self.data_set_e.data[indices]
        self.data_set_t.add_data(datas, labels)
        self.data_set_e.remove_indices(indices)

    def active_learn_3(self):#最大值最大自动标注

        max_logits = []

        for idx, (data, _,id) in enumerate(self.data_set_e):
            data_tensor = data.unsqueeze(0).to(device)
            output = self.model(data_tensor)
            probs = torch.softmax(output, dim=1)
            max_value,new_label=torch.max(probs,dim=1)
            max_logits.append((idx, max_value,new_label))
        max_logits.sort(key=lambda x: x[1],reverse=True)
        selected_indices = [idx for idx, _,_ in max_logits[:int(self.num_to_label*1.5)]]

        selected_labels = [new_lable.squeeze().cpu().numpy() for _,_,new_lable in max_logits[:int(self.num_to_label*1.5)]]
        selected_data = self.data_set_e.data[selected_indices]


        self.data_set_t.add_data(selected_data, selected_labels)
        self.data_set_e.remove_indices(selected_indices)



    def active_learn_4(self):#随机标注一半，一次性
        num=list(range(self.data_set_e.total_len))
        num_to_select = self.data_set_e.total_len// 2
        selected_indices = random.sample(num, num_to_select)
        data = self.data_set_e.data[selected_indices]
        labels = self.simulate_label(selected_indices)
        #上面的可以直接使用评估集里的下标是因为这是一次性标注，不涉及删减问题，所以评估集下标和文件下标一致
        self.total_cost += len(selected_indices) * self.label_cost
        self.data_set_t.add_data(data, labels)
        self.data_set_e.remove_indices(selected_indices)


    def active_learn_5(self):#随即标注一半，步进
        num=list(range(len(self.data_set_e.data)))
        selected_indices=random.sample(num,self.num_to_label)
        data=self.data_set_e.data[selected_indices]
        #selected_labels=[self.data_set_e[i][2] for i in selected_indices]
        labels = self.data_set_e.labels[selected_indices]
        self.total_cost += len(selected_indices) * self.label_cost

        self.data_set_t.add_data(data, labels)
        self.data_set_e.remove_indices(selected_indices)




    def local_train(self, lr, epochs, threshold=0.05):
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        self.model.to(device).train()
        #if self.round<1:
         #   self.active_learn_4()
        self.round+=1
        for epoch in range(epochs):
            for data, label in self.data_loader:
                data = data.to(device).float()
                label = label.to(device).long()
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = F.cross_entropy(output, label)
                loss.backward()
                self.optimizer.step()

            if self.total_epochs <self.total_epoch_should/7:
                self.active_learn_5()
            elif self.total_epochs< self.total_epoch_should/2:
                self.active_learn_1()
            #if (self.total_epochs>self.total_epoch_should/2) and (self.total_epochs<self.total_epoch_should/6*5):
                #self.active_learn_3()
            #else:
                #self.active_learn_2(0.9)
            self.total_epochs+=1

    def synchronize(self, global_model):
        self.model = copy.deepcopy(global_model)

    def t_data_rate(self):
        return len(self.data_set_t.data)/self.data_set_e.total_len*100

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




# 假设 label_data 是从文件中加载的标签数据

















