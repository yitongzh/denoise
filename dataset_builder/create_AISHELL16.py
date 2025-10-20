import os
import json
import soundfile as sf
import shutil
from tqdm import tqdm

import torch
import torchaudio

speech_dataset = 'AISHELL-3'
METAMETA_PATH = './data/even-algorithm/'
metameta_path = os.path.join(METAMETA_PATH, 'metameta.json')
if os.path.exists(metameta_path):
    with open(metameta_path, 'r', encoding='utf-8') as f:
        metameta = json.load(f)
    print("metameta加载成功：")
    print(json.dumps(metameta, ensure_ascii=False, indent=2))
else:
    print(f"metameta文件不存在: {metameta_path}")

speech_metadata_path = metameta[speech_dataset].get('metadata_path')
speech_metadata = json.load(open(speech_metadata_path, 'r', encoding='utf-8'))

# 1. 为AISHELL16创建新的wav16k存储目录（train/wav16k, test/wav16k）
dataset_name_16k = 'AISHELL16'
category = 'Audio'
subcategory = 'Speech'
dataset_root_16k = f'./data/even-algorithm/{category}/{subcategory}/AISHELL-3/AISHELL-3'
os.makedirs(dataset_root_16k, exist_ok=True)
subsets = ['train', 'test']
subset_wav_dirs = {}

for subset in subsets:
    wav16k_dir = os.path.join(dataset_root_16k, subset, 'wav16k')
    os.makedirs(wav16k_dir, exist_ok=True)
    subset_wav_dirs[subset] = wav16k_dir

# 2. 遍历speech_metadata，将每个wav文件下采样到16k，并且放到新的目录下
metadata_16k = {}

# 操作统计信息
total_num = len(speech_metadata)
success_num = 0
stereo_num = 0

resampler = None  # 用于缓存Resample对象，加速

for i, meta in tqdm(list(speech_metadata.items()), desc="处理音频", ncols=80):
    wav_path = os.path.join(METAMETA_PATH, meta['wav_path'])
    split = meta.get('split', None)  # train/test
    if split not in subset_wav_dirs:
        continue  # 跳过未知子集
    try:
        # 使用torchaudio读取，返回tensor和sr
        audio, sr = torchaudio.load(wav_path)
    except Exception as e:
        print(f"读取失败: {wav_path}, 错误: {e}")
        continue

    # 检查通道
    if audio.shape[0] > 1:
        stereo_num += 1
        audio = torch.mean(audio, dim=0, keepdim=True)  # 转单通道

    # 下采样到16k（使用torchaudio）
    target_sr = 16000

    if sr != target_sr:
        # 按需新建Resample对象
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        audio_16k = resampler(audio)
    else:
        audio_16k = audio

    # audio_16k shape: (1, n_samples)
    audio_16k_np = audio_16k.squeeze(0).numpy()

    # 准备保存新路径
    file_id = meta['file-id']
    spk_id = meta['spk-id']
    spk_dir = os.path.join(subset_wav_dirs[split], spk_id)
    os.makedirs(spk_dir, exist_ok=True)
    new_wav_path = os.path.join(spk_dir, file_id + ".wav")

    try:
        sf.write(new_wav_path, audio_16k_np, target_sr)
        #构建16k的meta，严格参考 prep_dataset_AISHELL-3.py 的做法
        wav_metadata = {}
        idx = len(metadata_16k)
        wav_metadata['idx'] = idx
        wav_metadata['wav_path'] = new_wav_path
        wav_metadata['spk-id'] = spk_id
        wav_metadata['file-id'] = file_id
        wav_metadata['split'] = split
        wav_metadata['sample_rate'] = 16000
        metadata_16k[idx] = wav_metadata
        success_num += 1
        # print(f"已保存: {new_wav_path}")
    except Exception as e:
        print(f"保存失败: {new_wav_path}, 错误: {e}")

print("\n处理统计：")
print(f"总音频数量: {total_num}")
print(f"成功处理音频: {success_num}")
print(f"检测到双声道(多通道)音频数量: {stereo_num}")
print(f"处理失败或跳过: {total_num - success_num}")

# 3. 保存metadata到AISHELL16目录下
metadata_path_16k = os.path.join(dataset_root_16k, f"metadata_{dataset_name_16k}.json")
with open(metadata_path_16k, "w", encoding="utf-8") as f:
    json.dump(metadata_16k, f, ensure_ascii=False, indent=2)
print(f"已保存AISHELL16元数据到 {metadata_path_16k}")

# 4. 将AISHELL16存入metameta文件
new_entry_16k = {
    'metadata_path': metadata_path_16k,
    'dataset_path': dataset_root_16k,
    'Category': category,
    'SubCategory': subcategory,
}
metameta[dataset_name_16k] = new_entry_16k
with open(metameta_path, 'w', encoding='utf-8') as f:
    json.dump(metameta, f, ensure_ascii=False, indent=2)
print(f"已将AISHELL16条目写入metameta")
