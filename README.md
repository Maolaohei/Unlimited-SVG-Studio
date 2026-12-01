# Unlimited-SVG Studio

位图 → 矢量 SVG 工作台，三引擎一体化：

| 引擎 | 后端 | 特点 |
| --- | --- | --- |
| vtracer | 纯 CPU 描摹 | 秒级出图，4 预设（photo / art / flat / detail） |
| llama.cpp | GGUF + Vulkan（Intel Arc / NVIDIA / CPU） | Q8_0 主模型 + F16 mmproj，DRY 防循环，可选 ngram-map-k4v 推测解码 |
| pytorch | 原生权重 + CUDA / Intel XPU / CPU | 2048px 全分辨率视觉，SDPA + SAM 行分块 + MoE 单 token 快路径，流式实时预览 |

## 快速开始

\`\`\`powershell
# Windows
powershell -File scripts/install.ps1           # 基础依赖
powershell -File scripts/install.ps1 -WithPyTorch -TorchVariant xpu   # 需要原生引擎时
copy .env.example .env                          # 按需修改模型路径
powershell -File start.ps1                      # 启动工作台 http://127.0.0.1:7861
\`\`\`

\`\`\`bash
# Linux / macOS
bash scripts/install.sh
bash start.sh
\`\`\`

## 模型获取

见 [tools/gguf/model_setup.md](tools/gguf/model_setup.md)：
- llama.cpp 路线：下载 GGUF（或用 convert_hf_to_gguf.py 自转并校验 image_size）。
- PyTorch 路线：首次启动自动从 HuggingFace 下载 baidu/Unlimited-SVG，自动打补丁（.py.orig 备份，软链接安全）。

## 目录

\`\`\`
app.py                  # Gradio 工作台
engines/                # 三引擎 + 统一流式接口（GenConfig / StreamEvent）
svg_live.py             # 实时预览 / 渐进渲染 / 熔断 / 后处理
preprocess.py           # 官方风格预处理（透明合成白、LANCZOS、127 灰 pad）
patch_remote.py         # 远程代码补丁（设备迁移 / SDPA / SAM 分块 / MoE 快路径）
kv_int8.py              # INT8 KV cache（optimum-quanto）
scripts/verify.py       # 部署自检（隐私扫描 / 软链接安全 / 引擎导入 / SVG 解析）
tools/gguf/             # GGUF 下载、自转、llama-server 启动脚本
\`\`\`

## 基准（Intel Arc B580 12GB · llama.cpp b12774 Vulkan · 2048² 输入 · max 16384 tok）

| 组 | 采样 | 停止 | 耗时 | 速度 | 输出 | 布局还原 (sim / x / y) |
| --- | --- | --- | --- | --- | --- | --- |
| G1 精确模式 | temp 0 | 16384 封顶 | 81.1s | 202 tok/s | 40.6KB / 349 path | 0.996 / 0.807 / 0.823 |
| G2 精确 + DRY | temp 0 + DRY | 16384 封顶 | 81.7s | 201 tok/s | 40.8KB / 286 path | 0.996 / 0.802 / 0.819 |
| G3 精确 + DRY + ngram 推测 | temp 0 | 13903 自然闭合 | 71.0s | 196 tok/s | 34.5KB | 0.995 / 0.803 / 0.802 |
| G4 自然模式（推荐） | temp 0.6 + DRY | 12384 自然闭合 | 55.8s | 222 tok/s | 30.1KB / 243 path | 0.996 / 0.829 / 0.822 |

结论：DRY 不掉速；ngram-map-k4v 推测解码在 Vulkan 上无收益（draft 接受率 0.54，均长 3.97，验证开销抵消）；自然模式（temp 0.6 + DRY）最快且自然闭合，为默认推荐。对照：PyTorch XPU 路线约 29–35 tok/s，llama.cpp Vulkan 约 6–7 倍。


## 许可

MIT