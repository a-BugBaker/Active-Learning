from client import *
from server import *
import numpy as np
import copy
from model import ResNet
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt

def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
setup_seed(300000)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

round_num = 100 # 聚合轮数
client_num = 15 # 客户数量
client_list = [] # 客户集合

# 初始化server
server = Server()
global_model = ResNet().to(device)

# 初始化客户
for i in range(client_num):
    client = Client(id=i,total_round=100,per_round=3)  #3=local_train epochs
    client.synchronize(global_model)
    client_list.append(client)

# FL starts
accuracies=[]
for r in range(round_num):
    # 本地训练
    for client in tqdm(client_list):
        client.local_train(lr=0.01,epochs=3)
    # 模型聚合
    model_list = [client.model for client in client_list]
    global_model = server.aggregate(model_list)
    # 模型同步
    for client in client_list:
        client.synchronize(global_model)
    # 全局测试
    acc = server.global_test(global_model)
    accuracies.append(acc)
    print('Round '+str(r+1)+': ', acc)


print(accuracies)






