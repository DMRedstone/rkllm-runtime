/*
 * 上游文件：rknn-llm v1.3.1
 *   examples/multimodal_model_demo/deploy/src/image_enc.cc（183 行）
 * 来源 tarball：输入/rknn-llm-release-v1.3.1-minimal.tar.gz
 * 许可：Apache-2.0（Rockchip Electronics Co., Ltd.）
 *
 * ============================ 本仓库补丁（A4） ============================
 * 只改了待办事项 §3.2.3/A4 指出的两处上游缺陷，其余逻辑逐行保持一致：
 *
 * [A4-1] 输出 shape 推断越界 + 猜错维度。
 *   上游：for (i = 0; i < 4; i++) { if (dims[i] > 1) { token = dims[i];
 *         embed = dims[i + 1]; break; } }      // i==3 时 dims[4] 越界读；且
 *         "第一个 >1 的维度" 假设 batch 维=1，对 [1,1,N,E] 这类布局会取错。
 *   补丁：先断言 n_dims >= 2，再固定取末两维 dims[n_dims-2] / dims[n_dims-1]
 *         （vision 塔输出恒为 (..., n_tokens, embed_size)）；并校验两者 > 0。
 *
 * [A4-2] rknn_outputs_release 写死 1 个输出。
 *   上游：rknn_outputs_release(ctx, 1, outputs);  // n_output>1 时其余输出泄漏
 *   补丁：rknn_outputs_release(ctx, io_num.n_output, outputs);
 *
 * 额外的防御（不属于 A4，只影响失败路径，不改变成功路径数值）：
 *   - query/init 失败时释放已分配内存与 rknn 上下文，避免进程常驻期间的泄漏；
 *   - 输出属性/输入属性检查 n_dims、dims，异常模型直接报错而不是越界；
 *   - n_output==1 时校验 outputs[0].size 与 n_tokens*embed*sizeof(float) 的关系，
 *     不一致即失败（宁可报错也不要越界拷贝）。
 * 补丁等价性验证见 vision/README.md（同一张图对比官方 demo 的 img_vec.bin）。
 *
 * 注意：core_num 映射保持上游语义（2 / 3 / 其他=AUTO）；config 的
 * model.vision_device 取值 auto/1/2/3，其中 "1" 由封装层映射为上游的
 * "单核（AUTO）"——这与上游 demo 的 core_num=1 行为一致。
 * ==========================================================================
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "image_enc.h"

static void dump_tensor_attr(rknn_tensor_attr* attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
            "zp=%d, scale=%f\n",
            attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
            attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
            get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

/* 释放一个尚未交给调用方的 app_ctx（失败路径专用，成功路径由 release_imgenc 负责）。 */
static void cleanup_partial_imgenc(rknn_app_context_t* app_ctx)
{
    if (app_ctx->input_attrs != NULL) {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL) {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }
    if (app_ctx->rknn_ctx != 0) {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }
}

int init_imgenc(const char* model_path, rknn_app_context_t* app_ctx, const int core_num)
{
    int ret;
    rknn_context ctx = 0;

    if (model_path == NULL || app_ctx == NULL) {
        printf("init_imgenc: invalid argument (model_path=%p, ctx=%p)\n",
               (const void*)model_path, (void*)app_ctx);
        return -1;
    }
    memset(app_ctx, 0, sizeof(rknn_app_context_t));

    ret = rknn_init(&ctx, (void*)model_path, 0, 0, NULL);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    printf("===the core num is %d===\n", core_num);
    //  在此设置多核推理
    if (core_num == 2) {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1);
    } else if (core_num == 3) {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1_2);
    } else {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_AUTO);
    }
    if (ret < 0) {
        printf("rknn_set_core_mask fail! ret=%d\n", ret);
        rknn_destroy(ctx);
        return -1;
    }

    // Get Model Input Output Number
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        rknn_destroy(ctx);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);
    if (io_num.n_input < 1 || io_num.n_output < 1) {
        printf("rknn_query: unexpected io_num (input=%d, output=%d)\n",
               io_num.n_input, io_num.n_output);
        rknn_destroy(ctx);
        return -1;
    }

    // Get Model Input Info
    printf("input tensors:\n");
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            rknn_destroy(ctx);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));
    }

    // Get Model Output Info
    printf("output tensors:\n");
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            rknn_destroy(ctx);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));
    }

    // [A4-1] 输出 shape 推断：不再「找第一个 >1 的维度再读 dims[i+1]」，
    // 而是固定取末两维；n_dims < 2 或末两维非正一律拒绝（异常模型直接报错）。
    if (output_attrs[0].n_dims < 2) {
        printf("init_imgenc: output n_dims=%d < 2，无法推断 (n_image_tokens, embed_size)\n",
               output_attrs[0].n_dims);
        rknn_destroy(ctx);
        return -1;
    }
    {
        int n_dims = output_attrs[0].n_dims;
        int n_tokens = output_attrs[0].dims[n_dims - 2];
        int embed_size = output_attrs[0].dims[n_dims - 1];
        if (n_tokens <= 0 || embed_size <= 0) {
            printf("init_imgenc: 输出末两维非法 dims[%d]=%d, dims[%d]=%d\n",
                   n_dims - 2, n_tokens, n_dims - 1, embed_size);
            rknn_destroy(ctx);
            return -1;
        }
        app_ctx->model_image_token = n_tokens;
        app_ctx->model_embed_size = embed_size;
    }
    app_ctx->rknn_ctx = ctx;
    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr*)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr*)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    if (app_ctx->input_attrs == NULL || app_ctx->output_attrs == NULL) {
        printf("init_imgenc: malloc tensor attrs fail!\n");
        cleanup_partial_imgenc(app_ctx);
        return -1;
    }
    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    if (input_attrs[0].n_dims < 4) {
        printf("init_imgenc: input n_dims=%d < 4，无法推断 NCHW/NHWC\n",
               input_attrs[0].n_dims);
        cleanup_partial_imgenc(app_ctx);
        return -1;
    }
    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW) {
        // printf("model is NCHW input fmt\n");
        app_ctx->model_channel = input_attrs[0].dims[1];
        app_ctx->model_height  = input_attrs[0].dims[2];
        app_ctx->model_width   = input_attrs[0].dims[3];
    } else {
        // printf("model is NHWC input fmt\n");
        app_ctx->model_height  = input_attrs[0].dims[1];
        app_ctx->model_width   = input_attrs[0].dims[2];
        app_ctx->model_channel = input_attrs[0].dims[3];
    }
    if (app_ctx->model_width <= 0 || app_ctx->model_height <= 0
            || app_ctx->model_channel <= 0) {
        printf("init_imgenc: 输入 shape 非法 h=%d w=%d c=%d\n",
               app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);
        cleanup_partial_imgenc(app_ctx);
        return -1;
    }
    printf("model input height=%d, width=%d, channel=%d\n",
        app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);

    return 0;
}

int release_imgenc(rknn_app_context_t* app_ctx)
{
    if (app_ctx == NULL) {
        return 0;
    }
    if (app_ctx->input_attrs != NULL) {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL) {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }
    if (app_ctx->rknn_ctx != 0) {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }
    return 0;
}

int run_imgenc(rknn_app_context_t* app_ctx, void* img_data, float* out_result)
{
    int ret;
    rknn_input inputs[1];
    rknn_output outputs[app_ctx->io_num.n_output];

    memset(inputs, 0, sizeof(inputs));
    memset(outputs, 0, sizeof(outputs));

    // Set Input Data
    inputs[0].index = 0;
    inputs[0].type  = RKNN_TENSOR_UINT8;
    inputs[0].fmt   = RKNN_TENSOR_NHWC;
    inputs[0].size  = app_ctx->model_width * app_ctx->model_height * app_ctx->model_channel;
    inputs[0].buf   = img_data;

    ret = rknn_inputs_set(app_ctx->rknn_ctx, 1, inputs);
    if (ret < 0) {
        printf("rknn_input_set fail! ret=%d\n", ret);
        return -1;
    }

    // Run
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    // Get Output
    for (int j = 0; j < app_ctx->io_num.n_output; j++) {
        outputs[j].want_float = 1;
    }
    ret = rknn_outputs_get(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs, NULL);
    if (ret < 0) {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        goto out;
    }
    // Post Process
    if (app_ctx->io_num.n_output == 1) {
        size_t expect = (size_t)app_ctx->model_image_token
                        * (size_t)app_ctx->model_embed_size * sizeof(float);
        if ((size_t)outputs[0].size < expect) {
            printf("run_imgenc: 单输出 size=%d < n_tokens*embed*4=%zu\n",
                   outputs[0].size, expect);
            ret = -1;
            goto out;
        }
        memcpy(out_result, outputs[0].buf, expect);
    } else {
        // concat deepstacks and input_embed
        for (int i = 0; i < app_ctx->model_image_token; i++) {
            for (int j = 0; j < app_ctx->io_num.n_output; j++) {
                memcpy(out_result + i * app_ctx->io_num.n_output * app_ctx->model_embed_size + j * app_ctx->model_embed_size, (float*)(outputs[j].buf) + i * app_ctx->model_embed_size, sizeof(float) * app_ctx->model_embed_size);
            }
        }
    }

out:
    // [A4-2] 上游写死 1：n_output>1 时其余输出缓冲泄漏。按实际输出个数释放。
    rknn_outputs_release(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs);

    return ret;
}
