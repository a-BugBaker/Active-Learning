from torch.utils.data import  Dataset
import numpy as np
import torch


class DatasetELabels(Dataset):
    """
    带有空标签的数据集
    """

    def __init__(self, data_file, label_file):
        # 加载数据和标签
        full_data = np.load(data_file)
        full_labels = np.load(label_file)
        mean = np.mean(full_data)#平均值
        std = np.std(full_data)#标准差
        data = (full_data - mean)/std

        self.data = torch.from_numpy(data)
        self.total_len = len(self.data)
        #self.id=list(range(self.total_len))#创建id
        #labels = np.full_like(full_labels, fill_value=np.nan)  # 创建空标签
        self.labels=torch.from_numpy(full_labels)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # 返回数据和对应的空标签
        x = self.data[index]
        y = self.labels[index]
        #z = self.id[index]
        return x, y#,z
    def remove_indices(self, indices):
        """
        根据索引移除数据和空标签
        """
        #self.id = np.array(self.id)
        mask = np.ones(len(self.data), dtype=bool)
        mask[indices] = False
        self.data = self.data[mask]
        self.labels = self.labels[mask]
        #self.id=self.id[mask]


class DatasetTrain(Dataset):
    """
    带有训练数据的数据集
    """

    def __init__(self, data_file, label_file, initial_size):
        """
        初始化训练数据集。
        参数：
        - input_shape: 数据的形状（不包括batch维度）。
        - data_file: 数据文件路径。
        - label_file: 标签文件路径。
        - initial_size: 用于初始化的样本数量（默认32）。
        """

        # 从文件中读取前 initial_size 个数据和标签
        full_data = np.load(data_file)
        full_labels = np.load(label_file)
        mean = np.mean(full_data)#平均值
        std = np.std(full_data)#标准差
        data = (full_data - mean)/std
        data = torch.from_numpy(data)
        full_labels = torch.from_numpy(full_labels)

        if len(full_data) >= initial_size:
            self.data = data[:initial_size]
            self.labels = full_labels[:initial_size]
        else:
            raise ValueError(f"数据文件中的样本不足 {initial_size} 个！")



    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # 返回数据和标签
        x = self.data[index]
        y = self.labels[index]

        return x,y

    def add_data(self, new_data, new_labels):
        """
        添加新的数据和标签
        """
        # 如果 new_labels 是张量，确保它在 CPU 上并转换为 NumPy 数组
        if isinstance(new_labels, torch.Tensor):
            new_labels = new_labels.cpu().numpy()

        # 如果 self.labels 是张量，确保它在 CPU 上并转换为 NumPy 数组
        if isinstance(self.labels, torch.Tensor):
            self.labels = self.labels.cpu().numpy()

        # 确保 self.data 和 new_data 是 NumPy 数组
        if isinstance(new_data, torch.Tensor):
            new_data = new_data.cpu().numpy()

        # 现在 self.labels 和 new_labels 都是 NumPy 数组，可以安全地进行操作
        data=np.vstack([self.data, new_data])
        label=np.concatenate([self.labels, new_labels])
        self.data = torch.from_numpy(data)
        self.labels = torch.from_numpy(label)

    def remove_indices(self, indices):
        """
        根据索引移除数据和空标签
        """
        mask = np.ones(len(self.data), dtype=bool)
        mask[indices] = False
        self.data = self.data[mask]
        self.labels = self.labels[mask]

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