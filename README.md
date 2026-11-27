# BitGPU

**A GPU Architecture with Native Support for Arbitrary Low-Bitwidth Numeric Formats for AI Workloads**

BitGPU is the first GPU microarchitecture that natively supports *arbitrary* integer and
floating-point numeric formats, including **non-power-of-two bitwidths** (e.g., FP5, FP6, INT6), as
well as scaled formats such as MXFP6, MXFP8, MXINT8, and NVFP4. Conventional GPUs support only a
fixed set of formats, so emerging low-bitwidth formats must be emulated on the nearest supported
width, wasting both throughput and memory. BitGPU removes that limitation.

This repository contains the **architectural simulator** used to model and evaluate BitGPU, built on
a modified version of [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) /
[GPGPU-Sim 4.0](https://github.com/accel-sim/gpgpu-sim_distribution) with
[AccelWattch](https://github.com/accel-sim/accel-sim-framework/tree/release-accelwattch) for power,
extended to model modern NVIDIA architectures up to **Blackwell B200**.

> **Status:** this is the research artifact for a preprint that is **currently under review** (not
> yet accepted). Details — including authorship and citation — are listed under
> [Citation](#citation) and may change. Please do not redistribute as a published work.

## Key ideas

BitGPU encodes values in the **Bitslice Vector (BV)** representation, which groups bits at the same
position across many operands into a single register. This stores only the bits a format actually
needs (no padding), reduces register/memory pressure, and exposes bit-level parallelism. On top of
BV, BitGPU adds three hardware/software components:

- **BitGPU Tensor Core** — replaces the conventional multiplier-adder tree with **Bitslice Vector
  Multipliers (BVM)** and **Bitslice Vector Adders (BVA)** (3-bit BVU granularity). Five execution
  "cases" map bitwidth ranges to 1×–16× Tensor Core parallelism, plus **Scaling Units** for
  block-scaled formats.
- **Bit Transpose Unit (BTU) + Format Tag Array (FTA)** — performs inline standard↔BV format
  transposition in the read-operands stage, with a 1-bit-per-warp-register tag tracking each
  operand's current format at runtime.
- **BitGPU API** — `initial_transpose()` converts tensors into BV format, and `bvu_mma()` extends
  the `wmma` PTX instruction to run MMA directly on BitGPU Tensor Cores, parameterized by the
  format's exponent/mantissa bitwidths (`exp_bits`, `man_bits`).

Reported results (vs. an NVIDIA B200 baseline): up to **1.66× throughput** for formats ≤16 bits,
**up to 67% lower energy**, and **1.44× over APNN-TC** for arbitrary integer formats, with only
~6% Tensor Core area overhead.

## How BitGPU is modeled

BitGPU is evaluated by replaying real CUDA execution traces on the modified GPGPU-Sim timing model:

1. **Trace generation** — a CUDA workload runs once under an NVBit tracer, producing a Protocol
   Buffers dynamic trace (`dynamic_trace.pb`). The trace schema is in
   [`simulator-remodeled/util/traces_enhanced/dynamic_trace/`](simulator-remodeled/util/traces_enhanced/dynamic_trace/).
2. **Simulation** — `accel-sim.out` replays the trace against a target GPU config (e.g.
   `SM100_B200`) to produce performance (and, via AccelWattch, power/energy) statistics.

The baseline modeled in the paper is the **NVIDIA B200** (148 SMs, 1965 MHz, 256 KB RF/SM, 256 KB
L1/SM, 50 MB L2). FP8 is approximated with INT8 and FP4 with a reduced-width abstraction, since the
simulator does not natively implement those formats.

## Requirements

- Linux (an Accel-Sim-compatible environment; the example scripts assume a container at `/root`)
- **CUDA 12.2** (`nvcc`); the sample workload builds for `sm_86`
- **NVBit** (bundled under `simulator-remodeled/util/tracer_nvbit/`) for trace generation
- GCC / build-essential, `bison`, `flex`, `zlib1g-dev`, `libboost-all-dev`, `libxml2-dev`
- Python 3 with `pyyaml`, `plotly`, `psutil`
- An NVIDIA GPU is required only for **trace generation**; simulation runs on CPU.

## Repository layout

```
├── simulator-remodeled/            # The BitGPU simulator (Accel-Sim + GPGPU-Sim, modified)
│   ├── gpu-simulator/
│   │   ├── gpgpu-sim/
│   │   │   └── configs/tested-cfgs/  # Per-GPU configs: SM100_B200, SM120_RTX5070_TI, SM86_*, SM75_*
│   │   ├── configs/tested-cfgs/      # Matching trace.config per GPU
│   │   ├── setup_environment_no_git.sh
│   │   └── bin/release/accel-sim.out # Simulator binary (after build)
│   ├── util/
│   │   ├── tracer_nvbit/            # NVBit tracer tool (tracer_tool.so)
│   │   ├── accelwattch/             # AccelWattch power model
│   │   └── traces_enhanced/
│   │       └── dynamic_trace/       # Protobuf schema for the dynamic (BV) trace format
│   └── README.md                   # Upstream Accel-Sim / AccelWattch documentation
│
└── workspace/                      # Example trace-generation + simulation project
    ├── workloads/
    │   ├── cudaTensorCoreGemm.cu   # Sample Tensor Core GEMM microbenchmark
    │   └── Common/                 # CUDA samples helper headers
    ├── gen_trace.sh                # Build workload + record a dynamic trace via NVBit
    ├── simulate.sh                 # Replay a trace on a chosen GPU config
    ├── my_traces/<NAME>/           # Generated traces (dynamic_trace.pb, stats.csv, ...)
    └── results/<NAME>/<GPU>.txt    # Simulation output
```

## Build

```bash
cd simulator-remodeled
source gpu-simulator/setup_environment_no_git.sh
make -C gpu-simulator
```

This produces `gpu-simulator/bin/release/accel-sim.out`. Build artifacts (`build/`, `lib/`, `*.so`,
`*.a`, `*.o`) are not tracked in git and are regenerated here.

## Usage

Both example scripts live in `workspace/`. Their paths assume the Accel-Sim container layout
(`/root/...`); adjust them to your checkout if needed.

### 1. Generate a trace

[`workspace/gen_trace.sh`](workspace/gen_trace.sh) compiles the sample GEMM microbenchmark and
records a trace by preloading the NVBit tracer tool:

```bash
cd workspace
./gen_trace.sh
```

It compiles `workloads/cudaTensorCoreGemm.cu`, runs it under `LD_PRELOAD=.../tracer_tool.so`, and
moves the result into `my_traces/<TRACE_NAME>/` (default `M16_N16_K16`). Edit `BIN_FILE` /
`TRACE_NAME` to trace a different workload. Relevant environment variables:

| Variable                | Meaning                                              |
|-------------------------|------------------------------------------------------|
| `CUDA_VERSION`          | CUDA toolkit version used by the tracer (e.g. `12.2`)|
| `CUDA_VISIBLE_DEVICES`  | Which physical GPU to trace on                       |
| `TRACE_FILE_COMPRESS`   | Compress the emitted trace (`0`/`1`)                 |
| `TOOL_VERBOSE`          | NVBit tracer verbosity                               |

### 2. Simulate

[`workspace/simulate.sh`](workspace/simulate.sh) replays a trace on a target GPU:

```bash
cd workspace
./simulate.sh
```

Set `TRACE_NAME` to the trace you generated and `GPU_NAME` to a config under
`gpgpu-sim/configs/tested-cfgs/` (e.g. `SM100_B200`, `SM120_RTX5070_TI`, `SM86_RTX3090`). It runs:

```bash
accel-sim.out \
    -trace  my_traces/<TRACE_NAME>/dynamic_trace.pb \
    -config .../gpgpu-sim/configs/tested-cfgs/<GPU_NAME>/gpgpusim.config \
    -config .../gpu-simulator/configs/tested-cfgs/<GPU_NAME>/trace.config
```

and writes the simulation log to `results/<TRACE_NAME>/<GPU_NAME>.txt`.

## Results

Each trace directory carries a `stats.csv` summarizing the recorded kernels (grid/block dimensions,
instruction counts, mangled kernel name). The simulator log in `results/<TRACE_NAME>/<GPU_NAME>.txt`
contains the full GPGPU-Sim performance statistics (cycles, IPC, cache/memory behavior) for that
trace on the chosen architecture; power/energy is obtained through AccelWattch.

## Citation

<!-- TODO: add the citation once the paper is published. -->

## Acknowledgements

BitGPU is built on top of these open-source projects:

- [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) — Khairy et al., *Accel-Sim: An
  Extensible Simulation Framework for Validated GPU Modeling*, ISCA 2020.
- [GPGPU-Sim](https://github.com/accel-sim/gpgpu-sim_distribution) — Tor M. Aamodt et al., The
  University of British Columbia.
- [AccelWattch](https://github.com/accel-sim/accel-sim-framework/tree/release-accelwattch) —
  Kandiah et al., *AccelWattch: A Power Modeling Framework for Modern GPUs*, MICRO 2021.
- [NVBit](https://github.com/NVlabs/NVBit) — NVIDIA, used for dynamic trace generation.

If you use this simulator, please also cite the original Accel-Sim work. See
[`simulator-remodeled/README.md`](simulator-remodeled/README.md) for upstream documentation.

## License

This project is released under the BSD 2-Clause License (see [`LICENSE`](LICENSE)), consistent with
the upstream Accel-Sim / GPGPU-Sim / AccelWattch licenses, which are retained in their respective
subdirectories and continue to apply to those components. Third-party benchmarks under
`gpu-app-collection/` carry their own license files.

## Data availability

The data and simulation artifacts that support the findings of this study are available on request.
