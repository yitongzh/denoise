#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载 GCS 压缩包 -> 本地解压 -> 回传解压结果到 GCS
支持 .zip, .tar.gz/.tgz, .tar, .gz(单文件), .rar
- 顶层/递归多层压缩均可（默认最多 2 层，可调）
- RAR 统一用 `unar`，未安装会给出明确提示
- 默认处理完自动清理工作目录；加 --keep-work 可保留
"""

import argparse
import os
import sys
import shutil
import subprocess
import tarfile
import zipfile
import gzip
from pathlib import Path
from typing import Iterable, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from google.cloud import storage
from tqdm import tqdm


# -------------------------------
# 参数解析
# -------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Download archives from GCS, extract on VM, and upload extracted files back to GCS."
    )
    p.add_argument("--bucket", required=True, help="GCS bucket name")
    p.add_argument(
        "--src",
        required=True,
        help="GCS object path or prefix. Example: path/to/data.zip 或 path/to/ (以 / 结尾表示前缀批处理)",
    )
    p.add_argument(
        "--dst-prefix",
        required=False,
        default=None,
        help="解压后上传到 GCS 的前缀。如省略则默认传回到压缩包所在目录下的 <压缩名>/",
    )
    p.add_argument(
        "--workdir",
        default="/tmp/gcs_unzip_work",
        help="VM本地工作目录（会创建临时子目录）",
    )
    p.add_argument(
        "--keep-work",
        action="store_true",
        help="保留本地工作目录（默认解压和上传后清理）",
    )
    p.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="并行上传线程数（默认8）",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只列出将要处理/上传的内容，不真正下载/上传/解压",
    )
    p.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="递归解压的最大层数（默认2层）",
    )
    return p.parse_args()


# -------------------------------
# 工具函数
# -------------------------------
def is_prefix(path: str) -> bool:
    return path.endswith("/")


def is_archive_name(name: str) -> bool:
    """更稳的后缀判断，支持多后缀。"""
    n = name.lower()
    return n.endswith((".tar.gz", ".tgz", ".zip", ".rar", ".tar", ".gz"))


def stem_for_archive(filename: str) -> str:
    """获取压缩包的基名（去掉扩展名），对多后缀做特殊处理。"""
    n = filename.lower()
    if n.endswith(".tar.gz"):
        return filename[:-7]
    if n.endswith(".tgz"):
        return filename[:-4]
    for ext in (".zip", ".rar", ".tar", ".gz"):
        if n.endswith(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def list_archives(client: storage.Client, bucket_name: str, prefix: str) -> List[storage.Blob]:
    bucket = client.bucket(bucket_name)
    blobs = list(client.list_blobs(bucket, prefix=prefix))
    out = [b for b in blobs if is_archive_name(b.name)]
    return out


def download_blob(blob: storage.Blob, local_path: Path, dry_run=False):
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        return
    blob.download_to_filename(str(local_path))


def iter_local_files(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if p.is_file():
            yield p


def upload_file(bucket: storage.Bucket, local_file: Path, gcs_key: str, dry_run=False):
    if dry_run:
        return
    blob = bucket.blob(gcs_key)
    blob.upload_from_filename(str(local_file))


# -------------------------------
# 解压实现
# -------------------------------
def extract_zip(archive_path: Path, extract_dir: Path):
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in tqdm(zf.infolist(), desc=f"[unzip] {archive_path.name}", unit="file"):
            zf.extract(member, path=extract_dir)


def extract_tar_like(archive_path: Path, extract_dir: Path):
    name = archive_path.name.lower()
    mode = "r:gz" if name.endswith((".tar.gz", ".tgz")) else "r:"
    with tarfile.open(archive_path, mode) as tf:
        members = tf.getmembers()
        for m in tqdm(members, desc=f"[untar] {archive_path.name}", unit="file"):
            tf.extract(m, path=extract_dir)


def extract_gz_single(archive_path: Path, extract_dir: Path):
    # 仅单文件 .gz，解出同名去 .gz 的文件
    out_file = extract_dir / archive_path.stem
    with gzip.open(archive_path, "rb") as fin, open(out_file, "wb") as fout:
        shutil.copyfileobj(fin, fout)


def ensure_unar() -> str:
    """确保系统存在 `unar`，返回其路径，否则报错。"""
    path = shutil.which("unar")
    if not path:
        raise RuntimeError("未检测到 `unar`，请先在 VM 上安装：sudo apt update && sudo apt install -y unar")
    return path


def extract_rar_with_unar(archive_path: Path, extract_dir: Path):
    unar = ensure_unar()
    # -o <dir> 指定输出目录；自动覆盖由 unar 处理
    cmd = [unar, "-o", str(extract_dir), str(archive_path)]
    subprocess.run(cmd, check=True)


def extract_archive_recursive(archive_path: Path, extract_dir: Path, depth: int, max_depth: int):
    """
    递归解压：支持 .zip/.tar(.gz)/.tgz/.gz/.rar
    depth 控制当前层级；max_depth 为最大递归层
    """
    if depth > max_depth:
        print(f"⚠️ 超过最大递归层数({max_depth})，跳过 {archive_path}")
        return

    extract_dir.mkdir(parents=True, exist_ok=True)
    n = archive_path.name.lower()

    # 一层解压
    if n.endswith(".zip"):
        extract_zip(archive_path, extract_dir)
    elif n.endswith((".tar.gz", ".tgz", ".tar")):
        extract_tar_like(archive_path, extract_dir)
    elif n.endswith(".gz"):
        extract_gz_single(archive_path, extract_dir)
    elif n.endswith(".rar"):
        extract_rar_with_unar(archive_path, extract_dir)
    else:
        print(f"⚠️ 不支持的文件类型: {archive_path}")
        return

    # 向下递归：扫描刚解出的内容里是否还有压缩包
    for p in extract_dir.rglob("*"):
        if not p.is_file():
            continue
        if is_archive_name(p.name):
            sub_dir = p.parent / (stem_for_archive(p.name) + "_extracted")
            extract_archive_recursive(p, sub_dir, depth + 1, max_depth)


# -------------------------------
# 主流程
# -------------------------------
def main():
    args = parse_args()

    # 规范化
    work_root = Path(args.workdir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    client = storage.Client()
    bucket = client.bucket(args.bucket)

    # 1) 目标集合
    if is_prefix(args.src):
        targets = list_archives(client, args.bucket, args.src)
        if not targets:
            print(f"未在前缀 gs://{args.bucket}/{args.src} 下发现压缩包。", file=sys.stderr)
            return 1
        print(f"将处理 {len(targets)} 个压缩包：")
        for b in targets:
            print("  -", b.name)
    else:
        blob = bucket.blob(args.src)
        if not blob.exists(client):
            print(f"对象不存在：gs://{args.bucket}/{args.src}", file=sys.stderr)
            return 1
        targets = [blob]
        print(f"将处理 1 个压缩包：{blob.name}")

    if args.dry_run:
        print("（dry-run）不执行下载/解压/上传。")
        return 0

    # 2) 逐个处理
    for blob in targets:
        # 本地工作目录：按 GCS 上的父路径划分
        gcs_parent = os.path.dirname(blob.name).lstrip("/")     # foo/bar/file.zip -> foo/bar
        archive_base = Path(blob.name).name                      # file.zip
        archive_stem = stem_for_archive(archive_base)            # file

        job_dir = work_root / gcs_parent.replace("/", "_")
        dl_dir = job_dir / "dl"
        ex_dir = dl_dir / gcs_parent / archive_stem
        dl_dir.mkdir(parents=True, exist_ok=True)
        ex_dir.mkdir(parents=True, exist_ok=True)

        # 下载
        local_archive = dl_dir / blob.name
        local_archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n==> 下载: gs://{args.bucket}/{blob.name} -> {local_archive}")
        download_blob(blob, local_archive)

        # 解压
        print(f"==> 解压到: {ex_dir}")
        try:
            extract_archive_recursive(local_archive, ex_dir, depth=0, max_depth=args.max_depth)
        except subprocess.CalledProcessError as e:
            print(f"❌ 外部解压工具失败（code={e.returncode}）：{e}")
            return 2
        except Exception as e:
            print(f"❌ 解压异常：{e}")
            return 2

        # 待上传文件
        files = list(iter_local_files(ex_dir))
        print(f"==> 待上传文件数: {len(files)}（并行 {args.max_workers}）")

        # 目标前缀：优先使用用户传入；否则回传到压缩包所在目录下的 <压缩名>/
        if args.dst_prefix is None:
            gcs_dirkey = f"{gcs_parent}/{archive_stem}".strip("/")
        else:
            dst_prefix = args.dst_prefix.lstrip("/")
            gcs_dirkey = dst_prefix

        # 上传
        futures = []
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool, tqdm(
            total=len(files), desc="[upload]", unit="file"
        ) as pbar:
            for f in files:
                rel = f.relative_to(ex_dir).as_posix()
                gcs_key = f"{gcs_dirkey}/{rel}"
                futures.append(pool.submit(upload_file, bucket, f, gcs_key))
            for fut in as_completed(futures):
                _ = fut.result()
                pbar.update(1)

        print(f"✅ 完成：{blob.name} -> gs://{args.bucket}/{gcs_dirkey}/*")

        # 清理
        if not args.keep_work:
            shutil.rmtree(job_dir, ignore_errors=True)

    # 根目录清理
    if not args.keep_work:
        try:
            if not any(Path(args.workdir).iterdir()):
                Path(args.workdir).rmdir()
        except Exception:
            pass

    print("\n🎉 全部压缩包处理完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())