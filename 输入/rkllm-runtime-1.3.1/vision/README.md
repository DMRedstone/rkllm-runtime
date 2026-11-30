# 视觉编码器 libimgenc.so（A2/A3）

本目录是**内置官方 C++ 视觉编码器**的构建源，产物为 `libimgenc.so`，
安装到 `/usr/lib/rkllm-runtime/libimgenc.so`，由 `worker/vision.py` 通过
ctypes 调用。Python 侧不做任何像素运算（待办事项 §3.2.3/A3）。

## 文件与上游归属

| 文件 | 来源 | 改动 |
|---|---|---|
| `image_enc.h` | rknn-llm v1.3.1 `examples/multimodal_model_demo/deploy/src/image_enc.h` | 原样（仅文件头注明来源） |
| `image_enc.cc` | 同上 `image_enc.cc` | **仅 A4 两处补丁**，见文件头；成功路径逐行一致 |
| `imgenc_wrap.cc` | 新增 | 复用上游 `expand2square`；把测试 `main` 换成 C ABI 单入口 |
| `rkllm_vision_api.h` | 新增 | 对 Python 的唯一 ABI（init/encode/release/encode 单入口） |

上游来源 tarball：`输入/rknn-llm-release-v1.3.1-minimal.tar.gz`
（v1.3.1，Apache-2.0，Copyright Rockchip Electronics Co., Ltd.）。

## A4 两处上游缺陷

1. **dims 越界/猜错**：上游从 `dims[0]` 起找第一个 `>1` 的维度，再读
   `dims[i+1]`；`i==3` 时 `dims[4]` 越界。补丁取末两维
   `dims[n_dims-2]`、`dims[n_dims-1]`，并断言 `n_dims >= 2` 且两者 > 0。
2. **输出释放写死 1**：上游 `rknn_outputs_release(ctx, 1, outputs)`，
   `n_output > 1` 时其余输出泄漏。补丁传 `io_num.n_output`。

补丁等价性（A1 验收项）：同一张图分别走官方 demo 的 `imgenc`（未打补丁）
与 `libimgenc.so`（单输出路径），`img_vec.bin` 应逐字节一致
（`np.allclose(atol=1e-6)`，板上实测见 `audit/mm_vision.md`）。

## 构建

```bash
# 交叉编译（WSL / x86 CI，需 g++-aarch64-linux-gnu）
工具/编译工具链/build_imgenc.sh

# 板端原生编译（aarch64，自动用 g++）
工具/编译工具链/build_imgenc.sh
```

默认产物 `工具/prebuilt/libimgenc.so`（gitignore，二进制不入库）。
脚本会：

- 自动定位 3rdparty：`--3rdparty`/`RKLLM_3RDPARTY` → 仓库内
  `工具/build/upstream/...`（缺失时从 tarball 解包）→ 板端安装路径
  `/usr/share/rkllm-runtime/examples/multimodal_model_demo/deploy/3rdparty`；
- **静态链接** 3rdparty 的 OpenCV 3.4.5（`libopencv_core/imgproc/imgcodecs.a`
  及其 3rdparty 编解码库），零运行时 OpenCV 依赖；
- 校验 ELF 架构、`DT_NEEDED` 只含系统库、打印 SHA256。

`.so` 体积预计 10–20 MB（只链 core/imgproc/imgcodecs 三个模块）。

## 板端已知限制：LLM + 视觉塔无法在 8G RK3588 上共存（2026-12-01 实测）

本仓库的编码器与官方 demo 逐字节等价，但**同一时刻**加载 4B LLM 与视觉塔在
本板（RK3588 8G，kernel 6.1.115 vendor，rknpu 0.9.8）会失败：

```
E RKNPU: failed to allocate IOVA: -12
E RKNPU fdab0000.npu: RKNPU: rknpu_gem_get_pages: dma map 704581632 fail
```

- LLM（Qwen3.5-4B w8a8）单独加载需要 ~3.32 GiB NPU IOVA；视觉塔 .rknn 需要
  ~0.66 GiB IOVA；RKNPU IOMMU 地址空间约 4 GiB，二者之和超限。
- 实测**反序加载**（先视觉塔再 LLM）同样失败：LLM 的 3.57 GB 分配被拒；
  把 `model.context` 降到 512/1024 也不能解决；视觉塔放到独立进程仍失败
  （IOVA 是系统级资源）。
- 因此 `model.vision_encoder_path` 非空时，worker 会显式启动失败并给出上述
  诊断（不静默降级）；纯文本部署不要设置该键。
- 若要真正支持 Qwen3.5-4B 视觉：需要 40-bit IOMMU/更大地址空间的 NPU 驱动，
  或换更小的 LLM（w4a16 / 2B 级），或改"编码时卸载 LLM"的分时方案（代价是
  每张图约 20-30s 模型重载）。详见 `audit/mm_vision.md`。

## ABI

见 `rkllm_vision_api.h`：

```c
void *rkllm_vision_init(path, core_num, &n_tokens, &embed, &n_output,
                        &width, &height, &channel);
int   rkllm_vision_encode_handle(handle, image_path, out, capacity,
                                 &n_tokens, &embed, &n_output);
void  rkllm_vision_release(handle);
int   rkllm_vision_encode(model, image, out, capacity, ...);  // 一次性
int   rkllm_vision_abi_version(void);
```

总 float 数 = `n_tokens * embed_size * n_output`，布局与上游 `main.cpp`
的 `img_vec` 完全一致（`i * n_output * embed + j * embed + k`）。

## 预处理（与官方 main.cpp 逐位一致）

1. `cv::imread`（BGR）；
2. `cvtColor(BGR2RGB)`；
3. `expand2square`，背景色 127.5；
4. `resize` 到 `(model_width, model_height)`，`INTER_LINEAR`；
5. `rknn_inputs_set(NHWC, UINT8) → rknn_run → rknn_outputs_get(want_float)`。
