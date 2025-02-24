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
