import torch
from torch import nn
from torchaudio.models import ConvTasNet
import os
import json
from torch.utils.data import DataLoader
from convtas_dataloader import SpeechNoiseDataset
import matplotlib.pyplot as plt
import torch


noise_dataset = 'DEMAND16'
speech_dataset = 'AISHELL16'
METAMETA_PATH = './data/even-algorithm/'

# --------------------加载数据--------------------
metameta_path = os.path.join(METAMETA_PATH, 'metameta.json')
if os.path.exists(metameta_path):
    with open(metameta_path, 'r', encoding='utf-8') as f:
        metameta = json.load(f)
    print("metameta加载成功")
    # print(json.dumps(metameta, ensure_ascii=False, indent=2))
else:
    print(f"metameta文件不存在: {metameta_path}")

noise_metadata_path = metameta[noise_dataset].get('metadata_path')
speech_metadata_path = metameta[speech_dataset].get('metadata_path')
noise_metadata = json.load(open(noise_metadata_path, 'r', encoding='utf-8'))
speech_metadata = json.load(open(speech_metadata_path, 'r', encoding='utf-8'))
speech_metadata_train = [v for v in speech_metadata.values() if v.get('split') == 'train']
speech_metadata_test = [v for v in speech_metadata.values() if v.get('split') == 'test']

# 创建训练集和测试集
train_dataset = SpeechNoiseDataset(speech_metadata_train, noise_metadata, METAMETA_PATH, target_sr=16000, duration=3, snr_range=(0, 10))
test_dataset = SpeechNoiseDataset(speech_metadata_test, noise_metadata, METAMETA_PATH, target_sr=16000, duration=3, snr_range=(0, 10))

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=True)

# --------------------构建模型--------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 获取一个默认参数的模型（可根据需求设置参数）
# 1) 构建模型
model = ConvTasNet(
    num_sources=2,
    enc_kernel_size=16,
    enc_num_feats=512,
    msk_kernel_size=3,
    msk_num_feats=128,
    msk_num_hidden_feats=512,
    msk_num_layers=8,
    msk_num_stacks=3,
    ).to(device)

# --------------------训练模型--------------------
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

for epoch in range(10):
    for batch in train_loader:
        mixture = batch['mixture']
        speech = batch['speech']
        noise = batch['noise']

        mixture = mixture.to(device)
        speech = speech.to(device)
        noise = noise.to(device)

        output = model(mixture)
        loss = criterion(output, speech)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}, Loss: {loss.item()}")







# # 制作一个随机输入测试
# # 假设输入是(batch, num_channels, num_samples), num_channels一般是1
# batch_size = 2
# num_channels = 1
# num_samples = 32000  # 2秒音频，假设16k采样率

# input_tensor = torch.randn(batch_size, num_channels, num_samples)

# # 模型输出
# with torch.no_grad():
#     output = model(input_tensor.to(device))

# print("模型输出形状:", output)
