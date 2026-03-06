import torch.nn as nn
from model import ResNet
from dataset import DatasetELabels,DatasetTrain
import torch
import numpy as np
import random
from torch.utils.data import DataLoader
import torch.nn.functional as F
import copy
from sklearn.cluster import KMeans
from torch.optim.lr_scheduler import CosineAnnealingLR
from model_ViT import ViT
import torch.optim as optim
from tqdm import tqdm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = {
    "batch_size": 256,
    "num_epochs": 100,
    "lr": 3e-4,
    "weight_decay": 0.3,
    "warmup_epochs": 10,
    "num_workers": 4,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

class Client:
    def __init__(self, id, total_round,per_round,lable_cost=1.0):
        self.id = id
        self.label_cost = lable_cost
        self.total_cost = 0
        self.data_set_e = self.get_dataset_e()
        self.data_set_t = self.get_dataset_t()
        self.data_loader = self.get_dataloader(self.data_set_t, batch_size=32)
        self.model = ViT()
        self.num_to_label = len(self.data_set_e) // (total_round*per_round)
        self.num_to_label_round=len(self.data_set_e)//total_round
        self.total_epochs=0
        self.round=0
        self.tdata_rate=[]
        #训练相关
        self.optimizer=optim.AdamW(self.model.parameters(),lr=config["lr"],
                                   weight_decay=config["weight_decay"])
        self.criterion=nn.CrossEntropyLoss().to(config["device"])
        self.train_loss=0.00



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
            data_tensor = data.unsqueeze(0).to(device).float()
            output = self.model(data_tensor)
            probs = torch.softmax(output, dim=1)
            variance = torch.var(probs, dim=1).item()
            variances.append((idx, variance))#数据集下标,方差
        variances.sort(key=lambda x: x[1])
        selected_indices = [idx for idx, _ in variances[:int(self.num_to_label_round)]]

        selected_data = self.data_set_e.data[selected_indices]
        labels=self.data_set_e.labels[selected_indices]
        self.data_set_t.add_data(selected_data, labels)
        self.data_set_e.remove_indices(selected_indices)
        self.total_cost += len(selected_indices) * self.label_cost




    def active_learn_1_1(self):#方差加聚类
        # Step 1: 计算所有样本的方差，筛选不确定性高的候选集
        variances = []
        for idx, (data, _) in enumerate(self.data_set_e):
            data_tensor = data.unsqueeze(0).to(device).float()
            output = self.model(data_tensor)
            probs = torch.softmax(output, dim=1)
            variance = torch.var(probs, dim=1).item()
            variances.append((idx, variance))

        # 按方差排序（从小到大，方差小表示不确定性高）
        variances.sort(key=lambda x: x[1])
        num_candidates = int(self.num_to_label_round * 2)  # 保留原始的候选集大小（self.num_to_label_round*2.7
        candidate_indices = [idx for idx, _ in variances[:num_candidates]]
        candidate_variances = [var for _, var in variances[:num_candidates]]

        # Step 2: 提取候选集的特征
        # 展平 4 维数据为 2 维 (n_samples, n_features)
        candidate_data = self.data_set_e.data[candidate_indices].float().cpu().numpy().reshape(-1,3 * 32 * 32)  # 假设 CIFAR-10 是 3x32x32

        # Step 3: 使用 K-means 聚类增加多样性
        num_clusters = min(10, len(candidate_indices))  # 簇数可调，建议根据数据规模设置
        if num_clusters > 1:  # 确保有足够的样本进行聚类
            kmeans = KMeans(n_clusters=num_clusters, random_state=42)
            #簇标签
            cluster_labels = kmeans.fit_predict(candidate_data)

            # Step 4: 从每个簇中选择样本
            selected_indices = []
            samples_per_cluster = max(1, int(self.num_to_label_round / num_clusters))  # 每个簇至少选1个样本
            for cluster_id in range(num_clusters):
                cluster_indices = [candidate_indices[i] for i in range(len(candidate_indices))
                                   if cluster_labels[i] == cluster_id]
                cluster_variances = [candidate_variances[i] for i in range(len(candidate_indices))
                                     if cluster_labels[i] == cluster_id]

                # 在每个簇中按方差排序，选最不确定的样本
                cluster_pairs = list(zip(cluster_indices, cluster_variances))
                cluster_pairs.sort(key=lambda x: x[1])  # 方差从小到大排序
                selected_cluster_indices = [idx for idx, _ in cluster_pairs[:samples_per_cluster]]
                selected_indices.extend(selected_cluster_indices[:samples_per_cluster])  # 限制每个簇的样本数

            # 如果选择的样本不足 num_to_label_epoch，从剩余候选集中补充
            if len(selected_indices) < self.num_to_label_round:
                remaining_indices = [idx for idx in candidate_indices if idx not in selected_indices]
                remaining_variances = [var for idx, var in variances if idx in remaining_indices]
                remaining_pairs = list(zip(remaining_indices, remaining_variances))
                remaining_pairs.sort(key=lambda x: x[1])
                extra_indices = [idx for idx, _ in remaining_pairs[:int(self.num_to_label_round - len(selected_indices))]]
                selected_indices.extend(extra_indices)
        else:
            # 如果样本不足以聚类，直接使用原始逻辑
            selected_indices = candidate_indices[:self.num_to_label_round]

        # Step 5: 更新数据集
        selected_data = self.data_set_e.data[selected_indices]
        selected_data=selected_data.float()
        labels = self.data_set_e.labels[selected_indices]
        self.data_set_t.add_data(selected_data, labels)
        self.data_set_e.remove_indices(selected_indices)
        self.total_cost += len(selected_indices) * self.label_cost


    def active_learn_1_2(self):#依据熵值标注
        entropies = []
        for idx, (data, _) in enumerate(self.data_set_e):
            data_tensor = data.unsqueeze(0).to(device)
            output = self.model(data_tensor)
            probs = torch.softmax(output, dim=1)
            entropy=-torch.sum(probs * torch.log(probs + 1e-10), dim=1).item()
            entropies.append((idx, entropy))#数据集下标,方差
        entropies.sort(key=lambda x: x[1],reverse=True)
        selected_indices = [idx for idx, _ in entropies[:int(self.num_to_label_round)]]

        selected_data = self.data_set_e.data[selected_indices]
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
        selected_indices=random.sample(num,self.num_to_label_round)
        data=self.data_set_e.data[selected_indices]
        #selected_labels=[self.data_set_e[i][2] for i in selected_indices]
        labels = self.data_set_e.labels[selected_indices]
        self.total_cost += len(selected_indices) * self.label_cost

        self.data_set_t.add_data(data, labels)
        self.data_set_e.remove_indices(selected_indices)

    def local_train_1(self, lr, epochs, threshold=0.95, weight_decay=1e-4, max_grad_norm=1.0):
        """
        本地训练函数优化版
        Args:
            lr (float): 初始学习率
            epochs (int): 训练轮数
            threshold (float): 半监督训练置信度阈值（预留）
            weight_decay (float): L2 正则化系数
            max_grad_norm (float): 梯度裁剪的最大范数
        Returns:
            float: 平均训练损失
        """
        # 优化器：切换为 AdamW，支持 L2 正则化
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        self.model.to(device).train()
        self.round += 1

        for epoch in range(epochs):
            epoch_loss = 0.0
            for data, label in self.data_loader:
                data = data.to(device).float()
                label = label.to(device).long()

                self.optimizer.zero_grad()
                output = self.model(data)
                loss = F.cross_entropy(output, label)
                loss.backward()
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                # 参数更新
                self.optimizer.step()

        if self.round<10:
            self.active_learn_5()
        elif self.round<70:
            self.active_learn_1_1()

        if self.id == 10:
            print(self.t_data_rate())
            self.tdata_rate.append(self.t_data_rate())
        if self.round == 99 and self.id == 10:
            print(self.tdata_rate)

            # # 打印每轮损失（可选）
            # avg_loss = epoch_loss / len(self.data_loader)
            # print(f"Round {self.round}, Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
            #
            # total_loss += epoch_loss

    def local_train_2(self, lr, epochs, threshold=0.05):
        # 初始化优化器和混合精度工具
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scaler = torch.cuda.amp.GradScaler()
        self.model.to(device).train()
        self.round += 1
        # 学习率调度器（余弦退火）
        scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)

        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            total = 0

            for data, label in self.data_loader:
                data = data.to(device, non_blocking=True).float()
                label = label.to(device, non_blocking=True).long()
                self.optimizer.zero_grad()
                # 混合精度前向传播
                with torch.cuda.amp.autocast():
                    output = self.model(data)
                    loss = F.cross_entropy(output, label)
                    pred = output.argmax(dim=1)

                # 反向传播与梯度裁剪
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                # 参数更新
                scaler.step(self.optimizer)
                scaler.update()
                # 统计指标
                total_loss += loss.item()
                correct += (pred == label).sum().item()
                total += label.size(0)

            # 更新学习率
            scheduler.step()
        if self.round < 10:
            self.active_learn_5()
        elif self.round>40 and self.round<70:
            self.active_learn_1()
        if self.id == 10:
            print(self.t_data_rate())
            self.tdata_rate.append(self.t_data_rate())
        if self.round == 99 and self.id == 10:
            print(self.tdata_rate)
        # 计算本轮平均损失和准确率
        avg_loss = total_loss / len(self.data_loader)
        accuracy = correct / total
    #         print(
    #             f"Round {self.round}, Epoch {epoch}: Loss={avg_loss:.4f}, Acc={accuracy:.2%}, LR={scheduler.get_last_lr()[0]:.6f}")
    def local_train(self, lr, epochs, threshold=0.05):
        self.optimizer = (torch.optim.Adam(self.model.parameters(), lr=lr))
        self.model.to(device).train()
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
        if self.round < 70:
            self.active_learn_5()
        #elif self.round<70:
            #self.active_learn_1()
        if self.id == 10:
            print(self.t_data_rate())
            self.tdata_rate.append(self.t_data_rate())
        if self.round == 99 and self.id == 10:
            print(self.tdata_rate)

    def local_train_ViT(self,epochs):
        #model = ViT(32, 4, 3, 512, 6, 8, 2048, 10).to(config["device"])

        # 定义损失函数和优化器
        #criterion = nn.CrossEntropyLoss().to(config["device"])
        #optimizer = optim.AdamW(model.parameters(), lr=config["lr"],weight_decay=config["weight_decay"])

        # 学习率 warmup 调度器
        def lr_lambda(current_step: int):
            if current_step < config["warmup_epochs"] * len(self.data_loader):
                return float(current_step) / (config["warmup_epochs"] * len(self.data_loader))
            else:
                return 1.0

        scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        # 训练循环
        best_acc = 0.0
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            #train_loss = 0.0
            progress_bar = tqdm(self.data_loader, desc=f"Epoch {epoch + 1} [Train]")
            for images, labels in progress_bar:
                images = images.to(config["device"])
                labels = labels.to(config["device"])

                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                scheduler.step()

                # 记录损失
                self.train_loss += loss.item() * images.size(0)
                progress_bar.set_postfix({"Loss": loss.item()})
        #
        #     # 验证阶段
        #     model.eval()
        #     val_loss = 0.0
        #     correct = 0
        #     total = 0
        #     with torch.no_grad():
        #         progress_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1} [Val]")
        #         for images, labels in progress_bar:
        #             images = images.to(config["device"])
        #             labels = labels.to(config["device"])
        #
        #             outputs = model(images)
        #             loss = criterion(outputs, labels)
        #
        #             val_loss += loss.item() * images.size(0)
        #             _, predicted = outputs.max(1)
        #             total += labels.size(0)
        #             correct += predicted.eq(labels).sum().item()
        #
        #             progress_bar.set_postfix({"Acc": f"{100 * correct / total:.2f}%"})
        #
        #     # 计算指标
        #     train_loss = train_loss / len(train_dataset)
        #     val_loss = val_loss / len(val_dataset)
        #     val_acc = 100 * correct / total
        #
        #     # 保存最佳模型
        #     if val_acc > best_acc:
        #         best_acc = val_acc
        #         torch.save(model.state_dict(), "ViT_4_cifar10_best.pth")
        #
        #     print(f"Epoch {epoch + 1} Summary:")
        #     print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        #
        # print(f"Training Complete. Best Val Acc: {best_acc:.2f}%")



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

















