import os
import fnmatch
import os
import json

def get_directory_structure(rootdir):
    """
    递归获取指定目录下的所有文件及文件夹结构
    :param rootdir: 根目录
    :return: 以嵌套字典体现的目录结构
    """
    structure = {}
    for item in os.listdir(rootdir):
        path = os.path.join(rootdir, item)
        if os.path.isdir(path):
            structure[item] = get_directory_structure(path)
        else:
            structure[item] = None
    return structure


def search_dataset_root(tree, current_path, dataset_name):
    """
    递归遍历目录树，查找包含dataset_name的路径
    :param tree: 当前目录结构的字典
    :param current_path: 当前路径
    :param dataset_name: 要匹配的数据集名称
    :return: 匹配到的第一个路径（字符串），找不到则返回None
    """
    for key, subtree in tree.items():
        new_path = os.path.join(current_path, key)
        if dataset_name in new_path:
            return new_path
        elif subtree is not None:
            found = search_dataset_root(subtree, new_path, dataset_name)
            if found:
                return found
    return None


if __name__ == "__main__":
    METAMETA_PATH = './data/even-algorithm/'
    DATASET_NAME = 'AISHELL-3'
    CATEGORY = 'Audio'
    SUBCATEGORY = 'Speech'
    DATASET_ROOT = f'./data/even-algorithm/{CATEGORY}/{SUBCATEGORY}/{DATASET_NAME}/{DATASET_NAME}'

# ========================================================
    # 读取DATASET_ROOT下['train','test']路径下的wav文件
    subsets = ['train', 'test']
    all_wav_paths = []

    for subset in subsets:
        wav16k_dir = os.path.join(DATASET_ROOT, subset, 'wav')
        if os.path.exists(wav16k_dir):
            print(f"正在遍历: {wav16k_dir}")
            for root, dirs, files in os.walk(wav16k_dir):
                for filename in files:
                    if fnmatch.fnmatch(filename.lower(), "*.wav"):
                        wav_path = os.path.join(root, filename)
                        all_wav_paths.append(wav_path)
        else:
            print(f"未找到路径: {wav16k_dir}")

    print(f"找到的wav文件数量：{len(all_wav_paths)}")



    metadata = {}
    for i, wav_path in enumerate(all_wav_paths):
        print(wav_path.split("/")[-2])
        wav_metadata = {}
        wav_metadata['idx'] = i
        # Make wav_path relative to METAMETA_PATH
        rel_wav_path = os.path.relpath(wav_path, METAMETA_PATH)
        wav_metadata['wav_path'] = rel_wav_path
        wav_metadata['spk-id'] = wav_path.split("/")[-2]
        wav_metadata['file-id'] = wav_path.split("/")[-1].split(".")[0]
        wav_metadata['split'] = wav_path.split("/")[-4]
        wav_metadata['sample_rate'] = 44100
        metadata[i] = wav_metadata
    

# ========================================================
    # 保存metadata到demand_path中
    metadata_path = os.path.join(DATASET_ROOT, f"metadata_{DATASET_NAME}.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"已保存metadata到 {metadata_path}")


    metameta_save_path = os.path.join(METAMETA_PATH, 'metameta.json')
    new_entry = {
        'metadata_path': metadata_path,
        'dataset_path': DATASET_ROOT,
        'Category':CATEGORY,
        'SubCategory':SUBCATEGORY
    }

    # 尝试打开 metameta_save_path，如果不存在则新建
    if os.path.exists(metameta_save_path):
        with open(metameta_save_path, "r", encoding="utf-8") as f:
            try:
                metameta = json.load(f)
            except Exception:
                metameta = {}
    else:
        metameta = {}

    metameta.update({DATASET_NAME: new_entry})

    with open(metameta_save_path, "w", encoding="utf-8") as f:
        json.dump(metameta, f, ensure_ascii=False, indent=2)

    print(f"已添加条目到 {metameta_save_path}")

        