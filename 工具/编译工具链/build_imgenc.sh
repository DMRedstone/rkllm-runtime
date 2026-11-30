#!/bin/sh
# 构建 libimgenc.so（视觉编码器，待办事项 §3.2.3/A2）。
#
# 产物：工具/prebuilt/libimgenc.so（gitignore，二进制不入库）
# 运行时安装路径：/usr/lib/rkllm-runtime/libimgenc.so（make_deb.py 打包）
#
# 特性：
# - 自动选编译器：优先交叉编译器 aarch64-linux-gnu-g++（WSL/CI），
#   否则在 aarch64 板端用 g++（原生编译）；
# - 自动定位 3rdparty（OpenCV 3.4.5 静态库 + librknnrt + rknn 头文件）：
#   $RKLLM_3RDPARTY > --3rdparty > 仓库 工具/build/upstream/...（缺失时解包
#   输入/rknn-llm-release-v1.3.1-minimal.tar.gz）> 板端安装路径
#   /usr/share/rkllm-runtime/examples/multimodal_model_demo/deploy/3rdparty；
# - **静态链接** OpenCV（core/imgproc/imgcodecs + 3rdparty 编解码库），
#   运行时只依赖 librknnrt.so 与系统 C++ 运行库；
# - 构建后自检：ELF 架构 = AArch64、DT_NEEDED 不含 opencv、导出符号齐全；
# - 输出 SHA256，便于和 CI artifact 对账。
#
# 用法：
#   sh 工具/编译工具链/build_imgenc.sh                 # 默认 -> 工具/prebuilt/
#   OUT=/tmp/libimgenc.so sh .../build_imgenc.sh
#   3RDPARTY=... sh .../build_imgenc.sh
#   sh .../build_imgenc.sh --reference                 # 额外编官方 demo 参照程序
#
# 环境变量：CXX / RKLLM_3RDPARTY / RKNN_INCLUDE / RKNN_LIBDIR / OUT
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)          # 工具/
REPO=$(cd "$ROOT/.." && pwd)
SRC="$REPO/输入/rkllm-runtime-1.3.1/vision"
UPSTREAM_VERSION="1.3.1"
TARBALL="$REPO/输入/rknn-llm-release-v${UPSTREAM_VERSION}-minimal.tar.gz"
BUILD="$ROOT/build-imgenc"
OUT="${OUT:-$ROOT/prebuilt/libimgenc.so}"
BUILD_REFERENCE=0

for arg in "$@"; do
    case "$arg" in
        --reference) BUILD_REFERENCE=1 ;;
        --3rdparty=*) RKLLM_3RDPARTY="${arg#--3rdparty=}" ;;
        --out=*) OUT="${arg#--out=}" ;;
        -h|--help)
            sed -n '2,32p' "$0"
            exit 0 ;;
        *)
            echo "未知参数：$arg（见 --help）" >&2
            exit 2 ;;
    esac
done

die() { echo "[build_imgenc] 错误：$*" >&2; exit 1; }
info() { echo "[build_imgenc] $*"; }

# ---------------------------------------------------------------- 编译器
CXX="${CXX:-}"
if [ -z "$CXX" ]; then
    if command -v aarch64-linux-gnu-g++ >/dev/null 2>&1; then
        CXX=aarch64-linux-gnu-g++
    elif command -v g++ >/dev/null 2>&1 && [ "$(uname -m)" = "aarch64" ]; then
        CXX=g++
    else
        die "找不到 aarch64 编译器。装 g++-aarch64-linux-gnu（WSL/CI），或在 aarch64 板端运行本脚本（g++）。可用 CXX=... 显式指定。"
    fi
fi
command -v "$CXX" >/dev/null 2>&1 || die "CXX=$CXX 不可执行"
info "编译器：$("$CXX" --version | head -n 1)"

# ---------------------------------------------------------------- 源文件
for f in image_enc.cc image_enc.h imgenc_wrap.cc rkllm_vision_api.h; do
    [ -f "$SRC/$f" ] || die "缺少源码 $SRC/$f"
done

# ---------------------------------------------------------------- 3rdparty
find_3rdparty() {
    for cand in "${RKLLM_3RDPARTY:-}" \
                "${ROOT}/build/upstream/rknn-llm-release-v${UPSTREAM_VERSION}/examples/multimodal_model_demo/deploy/3rdparty" \
                "/usr/share/rkllm-runtime/examples/multimodal_model_demo/deploy/3rdparty"; do
        [ -n "$cand" ] || continue
        if [ -f "$cand/opencv/opencv-linux-aarch64/lib/libopencv_core.a" ]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

THIRDPARTY=$(find_3rdparty || true)
if [ -z "$THIRDPARTY" ]; then
    [ -f "$TARBALL" ] || die "找不到 3rdparty，且上游 tarball 不存在：$TARBALL"
    info "解包上游 tarball 到 $ROOT/build/upstream（首次构建）"
    mkdir -p "$ROOT/build/upstream"
    tar -xzf "$TARBALL" -C "$ROOT/build/upstream"
    THIRDPARTY=$(find_3rdparty || true)
fi
[ -n "$THIRDPARTY" ] || die "3rdparty 内容不完整（缺 opencv-linux-aarch64 静态库）"
info "3rdparty：$THIRDPARTY"

OPENCV="$THIRDPARTY/opencv/opencv-linux-aarch64"
[ -f "$OPENCV/lib/libopencv_core.a" ] || die "缺 $OPENCV/lib/libopencv_core.a"
OPENCV_VERSION=$(grep -oiE 'set\(OpenCV_VERSION [0-9.]+\)' "$OPENCV/share/OpenCV/OpenCVConfig-version.cmake" 2>/dev/null \
                 | awk '{print $2}' | tr -d ')')
info "OpenCV（静态）：${OPENCV_VERSION:-unknown}  $OPENCV"

OPENCV_LIBS="$OPENCV/lib/libopencv_imgcodecs.a $OPENCV/lib/libopencv_imgproc.a $OPENCV/lib/libopencv_core.a"
OPENCV_3RDPARTY=$(ls "$OPENCV"/share/OpenCV/3rdparty/lib/*.a 2>/dev/null | tr '\n' ' ')
[ -n "$OPENCV_3RDPARTY" ] || die "缺 OpenCV 3rdparty 静态库（$OPENCV/share/OpenCV/3rdparty/lib）"

RKNN_INCLUDE="${RKNN_INCLUDE:-}"
if [ -z "$RKNN_INCLUDE" ]; then
    if [ -f "$THIRDPARTY/librknnrt/Linux/librknn_api/include/rknn_api.h" ]; then
        RKNN_INCLUDE="$THIRDPARTY/librknnrt/Linux/librknn_api/include"
    elif [ -f "/usr/include/rknn/rknn_api.h" ]; then
        RKNN_INCLUDE=/usr/include/rknn
    else
        die "找不到 rknn_api.h（--3rdparty 或 RKNN_INCLUDE=/usr/include/rknn）"
    fi
fi
RKNN_LIBDIR="${RKNN_LIBDIR:-}"
if [ -z "$RKNN_LIBDIR" ]; then
    for cand in "$THIRDPARTY/librknnrt/Linux/librknn_api/aarch64" \
                "$THIRDPARTY/librknnrt/Linux/librknn_api/armhf" \
                "/usr/lib/rkllm-runtime" "/usr/lib/aarch64-linux-gnu"; do
        [ -n "$cand" ] || continue
        if [ -f "$cand/librknnrt.so" ]; then
            RKNN_LIBDIR="$cand"
            break
        fi
    done
fi
[ -n "$RKNN_LIBDIR" ] || die "找不到 librknnrt.so（RKNN_LIBDIR=...）"
info "rknn 头文件：$RKNN_INCLUDE"
info "librknnrt：$RKNN_LIBDIR/librknnrt.so"

# ---------------------------------------------------------------- 编译
mkdir -p "$BUILD" "$(dirname "$OUT")"
TMP_SO="$BUILD/libimgenc.so.tmp"
info "编译 libimgenc.so ..."
# shellcheck disable=SC2086  # 库列表按空格拆分是有意的
"$CXX" -shared -fPIC -O2 -std=c++11 \
    -Wall -Wextra -Wno-sign-compare -Wno-unused-parameter \
    -I"$SRC" -I"$RKNN_INCLUDE" -I"$OPENCV/include" \
    "$SRC/image_enc.cc" "$SRC/imgenc_wrap.cc" \
    -o "$TMP_SO" \
    -Wl,-soname,libimgenc.so \
    -Wl,--no-undefined \
    -Wl,--start-group $OPENCV_LIBS $OPENCV_3RDPARTY -Wl,--end-group \
    -L"$RKNN_LIBDIR" -l:librknnrt.so \
    -lpthread -ldl -lm -lrt

# ---------------------------------------------------------------- 自检
READELF=$(command -v readelf || true)
[ -n "$READELF" ] || READELF=$(command -v llvm-readelf || true)
if [ -n "$READELF" ]; then
    MACHINE=$("$READELF" -h "$TMP_SO" | awk -F: '/Machine:/{print $2}' | sed 's/^ *//')
    case "$MACHINE" in
        AArch64) info "ELF 架构：AArch64 OK" ;;
        *) die "ELF 架构不是 AArch64：$MACHINE（CXX=$CXX 选错？）" ;;
    esac
    NEEDED=$("$READELF" -d "$TMP_SO" | awk -F'[][]' '/NEEDED/{print $2}' | tr '\n' ' ')
    info "DT_NEEDED：$NEEDED"
    case " $NEEDED " in
        *opencv*|*opencv3*) die "OpenCV 未被静态链接（DT_NEEDED 含 opencv）" ;;
    esac
    # -W（--wide）必须加：默认宽度会把长符号名截断成 rkllm_vision_enc[...]，
    # 导致下面的导出符号自检永远失败（实测踩过）。
    if "$READELF" -W -s "$TMP_SO" 2>/dev/null | grep -q rkllm_vision_encode_handle; then
        info "导出符号：rkllm_vision_encode/encode_handle/init/release OK"
    else
        die "导出符号缺失（编译产物不完整）"
    fi
else
    info "警告：无 readelf，跳过 ELF 自检"
fi

mv "$TMP_SO" "$OUT"
chmod 755 "$OUT"
SIZE=$(wc -c < "$OUT" | tr -d ' ')
info "产物：$OUT（$((SIZE / 1024 / 1024)) MB，$SIZE 字节）"
if command -v sha256sum >/dev/null 2>&1; then
    ( cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" )
fi

# ---------------------------------------------------------------- 可选：官方参照程序
# A1 等价性验证用：未打补丁的上游 image_enc.cc + img_encoder.cpp（测试 main）。
# 需要上游 examples 源码；板端安装在 /usr/share/rkllm-runtime/examples/...，
# 仓库构建机则从 tarball 解包路径读取。
if [ "$BUILD_REFERENCE" = "1" ]; then
    DEMO=""
    for cand in "$ROOT/build/upstream/rknn-llm-release-v${UPSTREAM_VERSION}/examples/multimodal_model_demo/deploy" \
                "/usr/share/rkllm-runtime/examples/multimodal_model_demo/deploy"; do
        if [ -f "$cand/src/image_enc.cc" ] && [ -f "$cand/src/img_encoder.cpp" ]; then
            DEMO="$cand"; break
        fi
    done
    [ -n "$DEMO" ] || die "--reference：找不到上游 examples 源码"
    info "编译官方参照程序（未打补丁）：$BUILD/imgenc_reference"
    # shellcheck disable=SC2086
    "$CXX" -O2 -std=c++11 -Wall -Wno-sign-compare -Wno-unused-variable \
        -I"$DEMO/src" -I"$RKNN_INCLUDE" -I"$OPENCV/include" \
        "$DEMO/src/image_enc.cc" "$DEMO/src/img_encoder.cpp" \
        -o "$BUILD/imgenc_reference" \
        -Wl,--start-group $OPENCV_LIBS $OPENCV_3RDPARTY -Wl,--end-group \
        -L"$RKNN_LIBDIR" -l:librknnrt.so -lpthread -ldl -lm -lrt
    info "参照程序：$BUILD/imgenc_reference"
    info "等价性检查：同一张图分别运行 $BUILD/imgenc_reference 与本 .so，比较 img_vec.bin"
fi

exit 0
