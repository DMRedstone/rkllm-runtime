/*
 * libimgenc 的导出入口层（本仓库新增，不属于上游）。
 *
 * 上游素材：
 *   - image_enc.{h,cc}  : rknn 上下文初始化 / 推理 / 释放（A4 两处补丁）
 *   - img_encoder.cpp   : expand2square（26 行）+ 独立测试 main
 * 这里复用 img_encoder.cpp 的 expand2square 与预处理顺序（BGR→RGB →
 * expand2square(127.5) → INTER_LINEAR resize → rknn），把测试 main 换成
 * 供 Python ctypes 调用的 C ABI（见 rkllm_vision_api.h）。
 *
 * 预处理逐位对齐官方 main.cpp：
 *   cv::Mat img = cv::imread(image_path);            // BGR
 *   cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
 *   cv::Scalar background_color(127.5, 127.5, 127.5);
 *   cv::Mat square_img = expand2square(img, background_color);
 *   cv::resize(square_img, resized_img, cv::Size(model_width, model_height),
 *              0, 0, cv::INTER_LINEAR);
 *   run_imgenc(app_ctx, resized_img.data, out);
 */
#include "rkllm_vision_api.h"
#include "image_enc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include <opencv2/opencv.hpp>

#define VISION_BUILD_TAG "libimgenc 1.0.0 (rknn-llm v1.3.1 image_enc + A4 patches)"

namespace {

struct VisionContext {
    rknn_app_context_t app;
    size_t n_tokens;
    size_t embed_size;
    size_t n_output;
    int width;
    int height;
    int channel;
    int core_num;
    int magic;
};

const int kMagic = 0x494D4745;   /* 'IMGE' */

/* 上游 img_encoder.cpp 的 expand2square（逐行一致，仅加 static）。 */
cv::Mat expand2square(const cv::Mat& img, const cv::Scalar& background_color) {
    int width = img.cols;
    int height = img.rows;

    // If the width and height are equal, return to the original image directly
    if (width == height) {
        return img.clone();
    }

    // Calculate the new size and create a new image
    int size = std::max(width, height);
    cv::Mat result(size, size, img.type(), background_color);

    // Calculate the image paste position
    int x_offset = (size - width) / 2;
    int y_offset = (size - height) / 2;

    // Paste the original image into the center of the new image
    cv::Rect roi(x_offset, y_offset, width, height);
    img.copyTo(result(roi));

    return result;
}

bool checked_total(rknn_app_context_t *app, size_t *out_total) {
    if (app == NULL || out_total == NULL) {
        return false;
    }
    size_t tokens = (size_t)app->model_image_token;
    size_t embed = (size_t)app->model_embed_size;
    size_t n_output = (size_t)app->io_num.n_output;
    if (tokens == 0 || embed == 0 || n_output == 0) {
        return false;
    }
    /* 溢出保护：token 数 × embed × 输出头 必须能放进 size_t（板端 64 位）。 */
    if (tokens > (SIZE_MAX / embed)) {
        return false;
    }
    size_t partial = tokens * embed;
    if (partial > (SIZE_MAX / n_output)) {
        return false;
    }
    *out_total = partial * n_output;
    return true;
}

int encode_locked(VisionContext *vctx, const char *image_path,
                  float *out_buf, size_t out_capacity,
                  size_t *out_n_tokens, size_t *out_embed,
                  size_t *out_n_output) {
    size_t total = 0;
    if (vctx == NULL || image_path == NULL || image_path[0] == '\0' || out_buf == NULL) {
        return RKLLM_VISION_ERR_ARG;
    }
    if (!checked_total(&vctx->app, &total)) {
        return RKLLM_VISION_ERR_ARG;
    }
    /* 先按容量快速失败：绝不让 run_imgenc 写越界。 */
    if (out_capacity < total) {
        std::fprintf(stderr,
                     "[libimgenc] buffer too small: need %zu floats, got %zu\n",
                     total, out_capacity);
        if (out_n_tokens) *out_n_tokens = vctx->n_tokens;
        if (out_embed) *out_embed = vctx->embed_size;
        if (out_n_output) *out_n_output = vctx->n_output;
        return RKLLM_VISION_ERR_BUFFER;
    }

    /* The image is read in BGR format (与官方 main.cpp 一致)。 */
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::fprintf(stderr,
                     "[libimgenc] cannot decode image: %s (not an image or missing)\n",
                     image_path);
        return RKLLM_VISION_ERR_IMAGE;
    }
    cv::Mat rgb;
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

    /* Expand the image into a square and fill it with 127.5 grey
       (According the modeling_minicpmv.py，官方注释原文). */
    cv::Scalar background_color(127.5, 127.5, 127.5);
    cv::Mat square_img = expand2square(rgb, background_color);

    cv::Mat resized_img;
    cv::Size new_size(vctx->width, vctx->height);
    cv::resize(square_img, resized_img, new_size, 0, 0, cv::INTER_LINEAR);
    if (!resized_img.isContinuous()) {
        resized_img = resized_img.clone();
    }

    int ret = run_imgenc(&vctx->app, resized_img.data, out_buf);
    if (ret != 0) {
        std::fprintf(stderr, "[libimgenc] run_imgenc failed: ret=%d\n", ret);
        return RKLLM_VISION_ERR_RUN;
    }
    if (out_n_tokens) *out_n_tokens = vctx->n_tokens;
    if (out_embed) *out_embed = vctx->embed_size;
    if (out_n_output) *out_n_output = vctx->n_output;
    return RKLLM_VISION_OK;
}

}  // namespace

extern "C" {

int rkllm_vision_abi_version(void) {
    return RKLLM_VISION_ABI_VERSION;
}

const char *rkllm_vision_build_info(void) {
    return VISION_BUILD_TAG;
}

void *rkllm_vision_init(const char *rknn_path, int core_num,
                        size_t *out_n_tokens, size_t *out_embed,
                        size_t *out_n_output, int *out_width,
                        int *out_height, int *out_channel) {
    if (rknn_path == NULL || rknn_path[0] == '\0') {
        std::fprintf(stderr, "[libimgenc] rkllm_vision_init: empty model path\n");
        return NULL;
    }
    VisionContext *vctx = new (std::nothrow) VisionContext();
    if (vctx == NULL) {
        std::fprintf(stderr, "[libimgenc] out of memory for VisionContext\n");
        return NULL;
    }
    std::memset(vctx, 0, sizeof(*vctx));
    if (init_imgenc(rknn_path, &vctx->app, core_num) != 0) {
        std::fprintf(stderr, "[libimgenc] init_imgenc failed: %s\n", rknn_path);
        delete vctx;
        return NULL;
    }
    size_t total = 0;
    if (!checked_total(&vctx->app, &total)) {
        std::fprintf(stderr, "[libimgenc] invalid model output shape\n");
        release_imgenc(&vctx->app);
        delete vctx;
        return NULL;
    }
    vctx->n_tokens = (size_t)vctx->app.model_image_token;
    vctx->embed_size = (size_t)vctx->app.model_embed_size;
    vctx->n_output = (size_t)vctx->app.io_num.n_output;
    vctx->width = vctx->app.model_width;
    vctx->height = vctx->app.model_height;
    vctx->channel = vctx->app.model_channel;
    vctx->core_num = core_num;
    vctx->magic = kMagic;

    if (out_n_tokens) *out_n_tokens = vctx->n_tokens;
    if (out_embed) *out_embed = vctx->embed_size;
    if (out_n_output) *out_n_output = vctx->n_output;
    if (out_width) *out_width = vctx->width;
    if (out_height) *out_height = vctx->height;
    if (out_channel) *out_channel = vctx->channel;
    return static_cast<void *>(vctx);
}

int rkllm_vision_encode_handle(void *handle, const char *image_path,
                               float *out_buf, size_t out_capacity,
                               size_t *out_n_tokens, size_t *out_embed,
                               size_t *out_n_output) {
    VisionContext *vctx = static_cast<VisionContext *>(handle);
    if (vctx == NULL || vctx->magic != kMagic) {
        std::fprintf(stderr, "[libimgenc] invalid vision handle\n");
        return RKLLM_VISION_ERR_HANDLE;
    }
    return encode_locked(vctx, image_path, out_buf, out_capacity,
                         out_n_tokens, out_embed, out_n_output);
}

void rkllm_vision_release(void *handle) {
    VisionContext *vctx = static_cast<VisionContext *>(handle);
    if (vctx == NULL) {
        return;
    }
    if (vctx->magic == kMagic) {
        release_imgenc(&vctx->app);
        vctx->magic = 0;
    }
    delete vctx;
}

int rkllm_vision_encode(const char *rknn_path, const char *image_path,
                        float *out_buf, size_t out_capacity,
                        size_t *out_n_tokens, size_t *out_embed,
                        size_t *out_n_output) {
    void *handle = rkllm_vision_init(rknn_path, 1, out_n_tokens, out_embed,
                                     out_n_output, NULL, NULL, NULL);
    if (handle == NULL) {
        return RKLLM_VISION_ERR_INIT;
    }
    int ret = rkllm_vision_encode_handle(handle, image_path, out_buf,
                                         out_capacity, out_n_tokens,
                                         out_embed, out_n_output);
    rkllm_vision_release(handle);
    return ret;
}

}  // extern "C"
