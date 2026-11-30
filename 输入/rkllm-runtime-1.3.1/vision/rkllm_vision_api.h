/*
 * libimgenc 对 Python 暴露的唯一 C ABI（A2/A3，待办事项 §3.2.3）。
 *
 * 上游：rknn-llm v1.3.1 examples/multimodal_model_demo/deploy/src/
 *       image_enc.{h,cc} + img_encoder.cpp（Apache-2.0, Rockchip Electronics）。
 * 本文件是新增的封装头，不属于上游。
 *
 * 设计约束：
 * - 只做「图片路径 + .rknn 模型 → float32 image embedding」这一件事；
 *   Python 侧（worker/vision.py）不做任何像素运算，只做 ctypes 调用与生命周期。
 * - 返回的 embedding 布局与上游 main.cpp 完全一致：
 *     out[i * n_output * embed_size + j * embed_size + k]
 *   = 第 i 个 image token、第 j 个输出头、第 k 维（n_output==1 时是纯拷贝）。
 *   RKLLM 的 RKLLMImageInput 要求 n_image * n_image_tokens * embed_size *
 *   n_output 个 float 连续存放，上游 demo 直接把它 malloc 成
 *   n_tokens * embed * n_output，因此 **总元素数 = n_tokens * embed * n_output**。
 * - 句柄式 API（init/encode_handle/release）供常驻进程复用同一份 rknn 上下文；
 *   单入口 rkllm_vision_encode() 为一次性调用（测试/单张图脚本用），
 *   语义等价于 init → encode → release。
 *
 * 错误码：见 RKLLM_VISION_ERR_*。调用方（Python）负责把负数映射成可读中文。
 */
#ifndef RKLLM_VISION_API_H
#define RKLLM_VISION_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RKLLM_VISION_ABI_VERSION 1

/* 成功 */
#define RKLLM_VISION_OK              0
/* 入参非法（空指针、n_dims 非法、模型尺寸非法） */
#define RKLLM_VISION_ERR_ARG        -1
/* rknn_init / rknn_query 失败（模型不是有效 .rknn、与 runtime 版本不匹配） */
#define RKLLM_VISION_ERR_INIT       -2
/* 图片读取/解码/预处理失败（文件不存在、不是图片、cv::imread 返回空） */
#define RKLLM_VISION_ERR_IMAGE      -3
/* 输出缓冲区不足：调用方需按 n_tokens*embed_size*n_output 重新分配 */
#define RKLLM_VISION_ERR_BUFFER     -4
/* rknn_run / rknn_inputs_set / rknn_outputs_get 失败（NPU 错误） */
#define RKLLM_VISION_ERR_RUN        -5
/* 句柄非法或 ABI 版本不匹配 */
#define RKLLM_VISION_ERR_HANDLE     -6

/* ABI 版本（Python 启动时校验，防止 .so 与封装代码错配）。 */
int rkllm_vision_abi_version(void);

/* 构建信息（不含换行；只是诊断用）。 */
const char *rkllm_vision_build_info(void);

/*
 * 打开一个视觉编码器句柄。
 *
 *   rknn_path   : 与 .rkllm 配对的 .rknn 模型路径（非空）
 *   core_num    : NPU core mask；上游语义 1=单核(auto) / 2=CORE_0_1 /
 *                 3=CORE_0_1_2；其他值（含 0）等价 AUTO
 *   out_n_tokens: 每次编码产出的 image token 数（可为 NULL）
 *   out_embed   : 每个 token 的 embedding 维数（可为 NULL）
 *   out_n_output: 输出头个数（可为 NULL；总 float 数要乘以它）
 *   out_width   : 模型输入宽（可为 NULL）
 *   out_height  : 模型输入高（可为 NULL）
 *   out_channel : 模型输入通道数（可为 NULL）
 *
 * 返回非 NULL 句柄；失败返回 NULL（错误信息只写 stderr，Python 用 NULL 判定）。
 */
void *rkllm_vision_init(const char *rknn_path, int core_num,
                        size_t *out_n_tokens, size_t *out_embed,
                        size_t *out_n_output, int *out_width,
                        int *out_height, int *out_channel);

/*
 * 编码一张图片到 out_buf。
 *
 *   out_buf      : 调用方分配的 float32 缓冲区
 *   out_capacity : out_buf 的容量（float 个数，不是字节数）
 *   out_*        : 可空；回填本次实际使用的尺寸（恒等于 init 时探测值）
 *
 * 成功返回 RKLLM_VISION_OK 并写 out_capacity 内的
 * n_tokens*embed_size*n_output 个 float；缓冲区不足返回
 * RKLLM_VISION_ERR_BUFFER（不写越界）。
 */
int rkllm_vision_encode_handle(void *handle, const char *image_path,
                               float *out_buf, size_t out_capacity,
                               size_t *out_n_tokens, size_t *out_embed,
                               size_t *out_n_output);

/* 释放句柄（幂等：NULL 直接返回）。 */
void rkllm_vision_release(void *handle);

/*
 * 单入口便捷函数（A2 要求的 rkllm_vision_encode）：
 * 打开模型 → 预处理 + 编码 → 释放模型，一次调用的开销约为一次模型加载。
 * 常驻 worker 应使用 init/encode_handle/release 复用上下文。
 */
int rkllm_vision_encode(const char *rknn_path, const char *image_path,
                        float *out_buf, size_t out_capacity,
                        size_t *out_n_tokens, size_t *out_embed,
                        size_t *out_n_output);

#ifdef __cplusplus
}
#endif

#endif /* RKLLM_VISION_API_H */
