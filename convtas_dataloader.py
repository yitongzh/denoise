import os
import json
import random
import torch
import numpy as np
import torchaudio
import soundfile as sf
import matplotlib.pyplot as plt
import tqdm
from torch.utils.data import Dataset, DataLoader

class SpeechNoiseDataset(torch.utils.data.Dataset):
    def __init__(self, speech_metadata, noise_metadata, metameta_path, target_sr=16000, duration=3, snr_range=(-5, 20)):
        super().__init__()
        self.speech_metadata = speech_metadata
        self.noise_metadata = list(noise_metadata.values())
        self.metameta_path = metameta_path
        self.target_sr = target_sr
        self.duration = duration
        self.target_samples = target_sr * duration
        self.snr_range = snr_range

    # 计算信噪比加权
    def add_noise_with_snr(self, clean, noise, snr_db):
        clean_power = torch.mean(clean ** 2)
        noise_power = torch.mean(noise ** 2)
        snr_ratio = 10 ** (snr_db / 10)
        # 重新缩放噪声能量
        scale = torch.sqrt(clean_power / (noise_power * snr_ratio + 1e-8))
        noise_scaled = noise * scale
        return clean + noise_scaled, noise_scaled

    def __len__(self):
        return len(self.speech_metadata)

    def __getitem__(self, idx):
        import torchaudio
        import soundfile as sf
        import torch
        # 选取语音样本
        speech_sample = self.speech_metadata[idx]
        # 随机选取噪声样本
        noise_sample = random.choice(self.noise_metadata)

        # 读取
        speech_wav_path = os.path.join(self.metameta_path, speech_sample['wav_path'])
        noise_wav_path = os.path.join(self.metameta_path, noise_sample['wav_path'])

        speech_audio, speech_sr = sf.read(speech_wav_path)
        noise_audio, noise_sr = sf.read(noise_wav_path)

        speech_tensor = torch.from_numpy(speech_audio).float().squeeze()
        noise_tensor = torch.from_numpy(noise_audio).float().squeeze()

        # resample
        if speech_sr != self.target_sr:
            speech_tensor = torchaudio.functional.resample(speech_tensor, orig_freq=speech_sr, new_freq=self.target_sr)
        if noise_sr != self.target_sr:
            noise_tensor = torchaudio.functional.resample(noise_tensor, orig_freq=noise_sr, new_freq=self.target_sr)

        # normalize
        speech_tensor = speech_tensor / (torch.abs(speech_tensor).max() + 1e-7)
        noise_tensor = noise_tensor / (torch.abs(noise_tensor).max() + 1e-7)

        # 随机裁剪3秒音频
        def random_crop(tensor, crop_len):
            if tensor.shape[0] < crop_len:
                repeat = (crop_len + tensor.shape[0] - 1) // tensor.shape[0]
                tensor = tensor.repeat(repeat)[:crop_len]
            else:
                start = random.randint(0, tensor.shape[0] - crop_len) if tensor.shape[0] > crop_len else 0
                tensor = tensor[start: start + crop_len]
            return tensor

        speech_clip = random_crop(speech_tensor, self.target_samples)
        noise_clip = random_crop(noise_tensor, self.target_samples)


        # 随机选择一个SNR
        snr_db = random.uniform(self.snr_range[0], self.snr_range[1])
        mixture, noise_scaled = self.add_noise_with_snr(speech_clip, noise_clip, snr_db)
        mixture = mixture.unsqueeze(0)
        speech_clip = speech_clip.unsqueeze(0)
        noise_scaled = noise_scaled.unsqueeze(0)
        
        return {
            'mixture': mixture,
            'speech': speech_clip,
            'noise': noise_scaled,
            'snr': snr_db,
            'speech_path': speech_wav_path,
            'noise_path': noise_wav_path
        }


if __name__ == '__main__':
    noise_dataset = 'DEMAND16'
    speech_dataset = 'AISHELL16'
    METAMETA_PATH = './data/even-algorithm/'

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

    for batch in train_loader:
        mixture = batch['mixture']
        speech = batch['speech']
        noise = batch['noise']
        snr = batch['snr']
        speech_path = batch['speech_path']
        noise_path = batch['noise_path']
        # 可视化speech，noise和mixture（图的size小一点）

        idx = 0
        s = speech[idx].detach().cpu().numpy()
        n = noise[idx].detach().cpu().numpy()
        m = mixture[idx].detach().cpu().numpy()

        plt.figure(figsize=(7, 4))
        plt.subplot(3, 1, 1)
        plt.plot(s, color='b')
        plt.title('Speech')
        plt.tight_layout()

        plt.subplot(3, 1, 2)
        plt.plot(n, color='r')
        plt.title('Noise')
        plt.tight_layout()

        plt.subplot(3, 1, 3)
        plt.plot(m, color='g')
        plt.title('Mixture')
        plt.tight_layout()
        plt.savefig('speech_noise_mixture.png')
        plt.show()
        break

















