/*
 * 上游文件：rknn-llm v1.3.1
 *   examples/multimodal_model_demo/deploy/src/image_enc.h（32 行，未改）
 * 来源 tarball：输入/rknn-llm-release-v1.3.1-minimal.tar.gz
 * 许可：Apache-2.0（Rockchip Electronics Co., Ltd.）
 *
 * 本仓库只保留原样内容，改动集中在 image_enc.cc（A4 两处补丁，见该文件头）。
 */
#include "rknn_api.h"

#ifndef _RKNN_IMAGE_ENC_H_
#define _RKNN_IMAGE_ENC_H_

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
    int model_channel;
    int model_width;
    int model_height;
    int model_image_token;
    int model_embed_size;
} rknn_app_context_t;

int init_imgenc(const char* model_path, rknn_app_context_t* app_ctx, const int core_num);

int release_imgenc(rknn_app_context_t* app_ctx);

int run_imgenc(rknn_app_context_t* app_ctx, void* img_data, float* out_result);

#ifdef __cplusplus
}
#endif

#endif //_RKNN_IMAGE_ENC_H_
