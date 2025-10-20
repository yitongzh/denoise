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
    DATASET_NAME = 'DEMAND48'
    CATEGORY = 'Audio'
    SUBCATEGORY = 'Noise'
    DATASET_ROOT = './data/even-algorithm/Audio/Noise/DEMAND/DEMAND'

    if os.path.exists(DATASET_ROOT):
        print(f"\n{DATASET_ROOT} 下一级目录中所有包含 '48k' 的文件和文件夹路径：")
        entries = os.listdir(DATASET_ROOT)
        paths_with_16k = []
        for entry in entries:
            full_path = os.path.join(DATASET_ROOT, entry)
            if "48k" in full_path:
                paths_with_16k.append(full_path)
        for path in paths_with_16k:
            print(path)
    else:
        print(f"路径不存在: {DATASET_ROOT}")


    all_wav_paths = []
    for path in paths_with_16k:
        for root, dirs, files in os.walk(path):
            for filename in files:
                if fnmatch.fnmatch(filename.lower(), "*.wav"):
                    wav_path = os.path.join(root, filename)
                    all_wav_paths.append(wav_path)

    print(f"找到的wav文件数量：{all_wav_paths}")


    metadata = {}
    for i, wav_path in enumerate(all_wav_paths):
        print(wav_path.split("/")[-2])
        wav_metadata = {}
        wav_metadata['idx'] = i
        wav_metadata['wav_path'] = os.path.relpath(wav_path, METAMETA_PATH)
        wav_metadata['noise_type'] = wav_path.split("/")[-2]
        wav_metadata['sample_rate'] = 48000
        metadata[i] = wav_metadata
    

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
        'SubCategory':SUBCATEGORY,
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

        