#!/usr/bin/env python3
"""
图片人物移除工具
使用 LaMa (Large Mask Inpainting) 模型，本地运行，完全免费

用法:
  1. 自动检测红框标注: python remove_person.py --input ori.jpg --marked marked.jpg
  2. 手动指定坐标:     python remove_person.py --input ori.jpg --regions "x1,y1,x2,y2;x1,y1,x2,y2"

依赖安装 (Python 3.12 推荐，3.14 不兼容):
  python3.12 -m venv .venv
  source .venv/bin/activate
  pip install rembg iopaint Pillow numpy scipy onnxruntime -i https://mirrors.aliyun.com/pypi/simple/
"""

import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import subprocess, sys, os, shutil, json


def detect_red_regions(marked_path, orig_path):
    """从标注图中检测红框区域，返回矩形坐标列表"""
    from scipy import ndimage

    marked = ImageOps.exif_transpose(Image.open(marked_path)).convert("RGB")
    orig = ImageOps.exif_transpose(Image.open(orig_path)).convert("RGB")

    if marked.size != orig.size:
        marked = marked.resize(orig.size, Image.LANCZOS)

    arr = np.array(marked).astype(float)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red_mask = (r > 180) & (g < 100) & (b < 100)

    if red_mask.sum() == 0:
        # 退而求其次：找和原图的差异区域
        orig_arr = np.array(orig).astype(float)
        diff = np.abs(arr - orig_arr).sum(axis=2)
        red_mask = diff > 100

    labeled, num = ndimage.label(red_mask)
    regions = []
    for i in range(1, num + 1):
        region = labeled == i
        if region.sum() < 50:
            continue
        ys = np.where(region.any(axis=1))[0]
        xs = np.where(region.any(axis=0))[0]
        regions.append((xs.min(), ys.min(), xs.max(), ys.max()))

    return regions


def parse_regions(regions_str):
    """解析手动指定的坐标字符串 'x1,y1,x2,y2;x1,y1,x2,y2'"""
    regions = []
    for part in regions_str.split(";"):
        coords = [int(x.strip()) for x in part.split(",")]
        regions.append(tuple(coords))
    return regions


def inpaint(input_path, regions, output_path="output/result.jpg", max_size=1536, margin=15, device="mps"):
    """
    核心修复函数
    - 只替换遮罩区域像素，其他保持原图不变（避免色彩/亮度偏移）
    - 自动处理 EXIF 旋转
    """
    print("📷 读取图片...")
    orig = ImageOps.exif_transpose(Image.open(input_path)).convert("RGB")
    ow, oh = orig.size
    print(f"   尺寸: {ow}x{oh}")

    # 创建遮罩
    mask = Image.new("L", (ow, oh), 0)
    draw = ImageDraw.Draw(mask)
    for x1, y1, x2, y2 in regions:
        draw.rectangle((x1 - margin, y1 - margin, x2 + margin, y2 + margin), fill=255)
        print(f"   遮罩区域: ({x1},{y1}) -> ({x2},{y2})")

    mask = mask.filter(ImageFilter.GaussianBlur(6))
    m = np.array(mask); m[m > 10] = 255; m[m <= 10] = 0
    mask = Image.fromarray(m, "L")

    # 缩小处理
    scale = max_size / max(ow, oh)
    pw, ph = int(ow * scale), int(oh * scale)
    print(f"   处理尺寸: {pw}x{ph}")

    for d in ["_tmp_img", "_tmp_mask", "_tmp_out"]:
        shutil.rmtree(d, True); os.makedirs(d)

    orig.resize((pw, ph), Image.LANCZOS).save("_tmp_img/image.png")
    pm = mask.resize((pw, ph), Image.LANCZOS)
    a = np.array(pm); a[a > 10] = 255; a[a <= 10] = 0
    Image.fromarray(a, "L").save("_tmp_mask/image.png")

    config = {"hd_strategy": "Resize", "hd_strategy_resize_limit": max_size}
    json.dump(config, open("_tmp_cfg.json", "w"))

    print("🎨 LaMa 修复中...")
    subprocess.run([
        sys.executable, "-m", "iopaint", "run",
        "--model", "lama", "--device", device,
        "--image", "_tmp_img/image.png",
        "--mask", "_tmp_mask/image.png",
        "--output", "_tmp_out",
        "--config", "_tmp_cfg.json",
    ], check=True)

    # 关键：只替换遮罩区域，其他保持原图
    print("🔀 混合（只替换遮罩区域）...")
    inp = Image.open("_tmp_out/image.png").resize((ow, oh), Image.LANCZOS)
    blend = mask.filter(ImageFilter.GaussianBlur(12))
    bm = np.array(blend, dtype=np.float32) / 255.0
    o = np.array(orig, dtype=np.float32)
    i = np.array(inp, dtype=np.float32)
    result = o * (1 - bm[:, :, None]) + i * bm[:, :, None]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    Image.fromarray(result.astype(np.uint8)).save(
        output_path, "JPEG", quality=95, subsampling=0
    )

    # 清理
    for d in ["_tmp_img", "_tmp_mask", "_tmp_out"]:
        shutil.rmtree(d, True)
    os.remove("_tmp_cfg.json")

    sz = os.path.getsize(output_path) / 1024 / 1024
    print(f"🎉 完成！{output_path} ({sz:.1f}MB)")


def main():
    parser = argparse.ArgumentParser(description="图片人物移除工具 (LaMa)")
    parser.add_argument("--input", "-i", required=True, help="原图路径")
    parser.add_argument("--marked", "-m", help="带红框标注的图片路径（自动检测红框位置）")
    parser.add_argument("--regions", "-r", help="手动指定坐标: 'x1,y1,x2,y2;x1,y1,x2,y2'")
    parser.add_argument("--output", "-o", default="output/result.jpg", help="输出路径")
    parser.add_argument("--max-size", type=int, default=1536, help="处理时最大边长")
    parser.add_argument("--margin", type=int, default=15, help="遮罩边缘余量")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"], help="计算设备")
    args = parser.parse_args()

    if args.marked:
        print(f"🔍 从 {args.marked} 检测红框标注...")
        regions = detect_red_regions(args.marked, args.input)
        print(f"   找到 {len(regions)} 个区域")
    elif args.regions:
        regions = parse_regions(args.regions)
    else:
        parser.error("需要 --marked 或 --regions 参数")

    if not regions:
        print("❌ 未检测到需要移除的区域")
        return

    inpaint(args.input, regions, args.output, args.max_size, args.margin, args.device)


if __name__ == "__main__":
    main()
