# AI Image Toolkit

本地运行的 AI 图像处理工具集，完全免费、无需注册任何服务。

---

## 当前功能

### 1. 图片物体/人物移除 (`remove_person.py`)

使用 inpainting 技术擦除图片中的指定区域（人物、物体、水中倒影等），并自然填充背景。

---

## 技术栈

| 组件 | 说明 |
|------|------|
| **修复模型** | [LaMa (Large Mask Inpainting)](https://github.com/advimman/lama) — Samsung AI Center 开源，擅长大面积区域修复，效果优于传统 cv2 inpaint |
| **模型文件** | `big-lama.pt` (~196MB)，首次运行自动下载到 `~/.cache/torch/hub/checkpoints/` |
| **推理框架** | [IOPaint](https://github.com/Sanster/IOPaint) (原 lama-cleaner) — LaMa 的 Python 封装，提供 CLI 批处理接口 |
| **人物检测(可选)** | [rembg](https://github.com/danielgatis/rembg) + U2Net — 用于自动检测前景人物，但对小目标效果差，推荐手动标注 |
| **运行时** | Python 3.12 + PyTorch (MPS/CUDA/CPU) |
| **计算设备** | macOS 用 `mps` (Apple Silicon GPU)，Linux/Windows 用 `cuda` 或 `cpu` |

## 环境要求

- **Python**: 3.12（必须！3.14 不兼容 iopaint/Pillow 等依赖）
- **macOS**: Apple Silicon (M1/M2/M3/M4) 推荐，支持 MPS 加速
- **磁盘**: 首次运行需下载约 400MB 模型文件
- **内存**: 建议 8GB+，大图会缩小到 1536px 处理以避免 OOM

## 安装

```bash
# 1. 用 Python 3.12 创建虚拟环境
python3.12 -m venv .venv
source .venv/bin/activate

# 2. 安装依赖（阿里云镜像加速，国外环境去掉 -i 参数）
pip install rembg iopaint Pillow numpy scipy onnxruntime \
  -i https://mirrors.aliyun.com/pypi/simple/ \
  --trusted-host mirrors.aliyun.com
```

## 使用方法

### 方式一：红框标注（推荐）

最可靠的方式。复制原图，用任意工具（macOS 预览、PS、手机标注等）画红框盖住要移除的区域，脚本自动检测红色像素位置。

```bash
python remove_person.py -i output/原图.jpg -m output/标注图.jpg -o output/result.jpg
```

### 方式二：手动指定像素坐标

坐标是 EXIF 旋转后正确方向的像素值，多个区域用分号分隔。

```bash
python remove_person.py -i output/原图.jpg \
  -r "2515,2207,2653,2473;2454,3024,2571,3249" \
  -o output/result.jpg
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input, -i` | 原图路径 | 必填 |
| `--marked, -m` | 红框标注图路径 | - |
| `--regions, -r` | 手动坐标 `x1,y1,x2,y2;...` | - |
| `--output, -o` | 输出路径 | output/result.jpg |
| `--max-size` | 处理最大边长 | 1536 |
| `--margin` | 遮罩边缘余量(px) | 15 |
| `--device` | 计算设备 mps/cpu/cuda | mps |

---

## 踩坑记录（重要！给 AI 和开发者看的）

### 1. Python 版本兼容性
- **必须用 3.12**，3.14 会导致 iopaint、Pillow 等包编译失败（setuptools/wheel 不兼容）
- macOS Homebrew 默认可能是 3.14，需要显式用 `/opt/homebrew/bin/python3.12`
- macOS Homebrew Python 不允许直接 `pip install`（externally-managed-environment），必须用 venv

### 2. EXIF 旋转（最大的坑）
- 手机拍的照片文件像素可能是横向存储（如 5712x4284），但 EXIF Orientation=6 表示需要顺时针旋转 90°
- `PIL.Image.open()` 不会自动应用旋转，读出来的尺寸和显示方向不一致
- **必须用 `PIL.ImageOps.exif_transpose()` 处理**，否则遮罩坐标会完全错位
- 输出时不带 EXIF 旋转信息，图片方向就是正确的

### 3. 遮罩定位
- `rembg` (U2Net) 自动检测对远处小人物基本无效，不要依赖
- 最可靠方案：用户在原图上画红框 → 脚本检测红色像素 (R>180, G<100, B<100) → 用 scipy.ndimage.label 分离多个区域
- 红框检测逻辑：找红色像素的连通区域，过滤掉小于 50 像素的噪点

### 4. 色彩保真
- 如果整图缩小→修复→放大，非遮罩区域也会有色彩/亮度偏移（变暗变淡）
- **解决方案**：只替换遮罩区域的像素，其他保持原图不变
- 用高斯模糊的遮罩做 alpha 混合，边缘过渡自然：`result = orig * (1-mask) + inpainted * mask`

### 5. IOPaint 配置
- CLI 参数不支持 `--hd-strategy`，需要通过 `--config` JSON 文件传入
- 默认 HD 策略是 `Crop`（trigger_size=800），对大遮罩区域可能处理不完整
- **推荐用 `Resize` 策略**：`{"hd_strategy": "Resize", "hd_strategy_resize_limit": 1536}`
- macOS Apple Silicon 用 `--device mps` 加速

### 6. 内存与性能
- 5000+ 像素的大图直接处理会被系统 SIGKILL（OOM）
- 缩小到 max 1536px 处理，修复后放大回原始尺寸
- LaMa 模型在 M 系列 Mac 上处理 1536px 图片约 3-5 秒

### 7. 输出格式
- PNG 无损但体积巨大（20MB+）
- JPEG quality=95 + subsampling=0 只有 5-7MB，肉眼无差别
- 始终用 JPEG 输出，除非需要透明通道

---

## 项目结构

```
.
├── README.md              # 本文件
├── remove_person.py       # 物体/人物移除脚本
├── .gitignore
├── output/                # 图片文件（git ignored）
│   ├── ori.jpg            # 原图示例
│   ├── ori_副本.jpg        # 红框标注示例
│   └── *.jpg/png          # 处理结果
└── .venv/                 # Python 虚拟环境（git ignored）
```

## 后续可扩展方向

- 图片超分辨率放大 (Real-ESRGAN)
- 背景替换 (Stable Diffusion Inpainting)
- 批量处理多张图片
- 自动人脸/人体检测 + 移除 (YOLO/MediaPipe)
- 图片风格迁移
- 水印移除
