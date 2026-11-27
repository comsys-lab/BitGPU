BIN_FILE="cudaTensorCoreGemm"
TRACE_NAME="M16_N16_K16"

export CUDA_VERSION="12.2"
export CUDA_VISIBLE_DEVICES=0
export TOOL_VERBOSE=0
export TRACE_FILE_COMPRESS=0
# export DYNAMIC_KERNEL_LIMIT_START=429
# export DYNAMIC_KERNEL_LIMIT_END=43

# Compile GEMM Code
nvcc ~/workspace/workloads/cudaTensorCoreGemm.cu -o \
	~/workspace/workloads/cudaTensorCoreGemm -I ~/workspace/workloads/Common/ -arch=sm_86

# Generate Trace
rm -rf traces
LD_PRELOAD=~/simulator-remodeled/util/tracer_nvbit/tracer_tool/tracer_tool.so \
	~/workspace/workloads/$BIN_FILE

mkdir -p my_traces/${TRACE_NAME}
rm -rf my_traces/${TRACE_NAME}/*
mv traces/* my_traces/${TRACE_NAME}/
rmdir traces