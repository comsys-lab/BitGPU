TRACE_NAME="M16_N16_K16"
GPU_NAME="SM100_B200"

# Start Simulation
DYNAMIC_TRACE_PB="/root/workspace/my_traces/${TRACE_NAME}/dynamic_trace.pb"
GPGPUSIM_CONFIG_FILE="/root/simulator-remodeled/gpu-simulator/gpgpu-sim/configs/tested-cfgs/${GPU_NAME}/gpgpusim.config"
TRACE_CONFIG_FILE="/root/simulator-remodeled/gpu-simulator/configs/tested-cfgs/${GPU_NAME}/trace.config"
RESULT_DIR="/root/workspace/results/${TRACE_NAME}/"

mkdir -p $RESULT_DIR

source /root/simulator-remodeled/gpu-simulator/setup_environment_no_git.sh
/root/simulator-remodeled/gpu-simulator/bin/release/accel-sim.out \
    -trace $DYNAMIC_TRACE_PB \
    -config $GPGPUSIM_CONFIG_FILE \
    -config $TRACE_CONFIG_FILE > ${RESULT_DIR}/${GPU_NAME}.txt