# GeneWeaver – GPU-Accelerated CRISPR Alignment Engine

## 1. Project Overview

GeneWeaver is a GPU-accelerated CRISPR sequence alignment engine designed to identify matching DNA sequences within large genomic sequences. The project aims to improve the speed and efficiency of genomic alignment by combining CPU-based processing, GPU parallel computation, and distributed task scheduling.

It supports exact sequence matching as well as mismatch-tolerant alignment, allowing users to identify genomic regions that closely match a given guide sequence.

The project explores how GPU computing, memory optimization, asynchronous execution, and parallel processing can accelerate DNA alignment workloads compared with traditional CPU-based approaches.

The main objectives are:

- Implement accurate CPU-based and GPU-accelerated DNA alignment.
- Improve alignment performance through CUDA parallelization.
- Optimize GPU memory allocation and data transfers.
- Support distributed alignment using Dask.
- Evaluate performance through systematic benchmarking.
- Maintain correctness through automated testing and CPU-reference comparisons.

## 2. Technologies Used

The project uses the following technologies:

- **Python:** Main programming language for implementing the alignment engine and coordinating components.
- **NumPy:** Used for efficient DNA sequence encoding, array operations, and alignment result processing.
- **Numba CUDA:** Used to develop GPU kernels that perform parallel DNA sequence comparisons.
- **CUDA:** Provides GPU acceleration and device memory management for parallel execution.
- **Dask Distributed:** Used to divide genomic data into chunks and distribute alignment tasks across workers.
- **Pinned Memory and CUDA Streams:** Used for asynchronous memory transfers and improved GPU data movement.
- **ThreadPoolExecutor and Thread Synchronization:** Used to support and validate concurrent access to reusable GPU workspaces.
- **Unittest and Pytest:** Used to validate functionality and maintain correctness throughout development.
- **Git and GitHub:** Used for version control, collaboration, and tracking development progress.

## 3. System Architecture

GeneWeaver follows a modular architecture consisting of several main components.

### 3.1 CPU Alignment Engine

The CPU alignment engine provides a reference implementation for DNA sequence matching.

Its responsibilities include:

- Exact sequence matching.
- Mismatch-tolerant sequence matching.
- Identification of matching genomic positions.
- Calculation of mismatch counts.
- Providing reference results for GPU correctness validation.

### 3.2 GPU Alignment Engine

The GPU alignment engine uses Numba CUDA kernels to compare DNA sequences in parallel across GPU threads.

Its responsibilities include:

- Parallel DNA sequence comparison.
- GPU-based mismatch detection.
- Efficient DNA sequence encoding.
- GPU result processing.
- CUDA kernel execution and synchronization.

### 3.3 GPU Memory Optimization

The GPU memory optimization component focuses on reducing memory allocation and transfer overhead.

Implemented optimization techniques include:

- Reusable GPU device memory.
- Worker-local GPU guide caching.
- CUDA shared-memory optimization.
- Pinned host memory.
- Asynchronous CUDA memory transfers.
- CUDA stream-based execution.
- Reusable asynchronous GPU workspaces.
- Thread-safe workspace management.
- GPU workspace dimension validation.

These techniques help reduce repeated resource allocation and improve the efficiency of GPU alignment operations.

### 3.4 Distributed Scheduler

The distributed scheduler uses Dask to divide genomic sequences into overlapping chunks and distribute alignment tasks across workers.

This component supports parallel execution across multiple workers and provides a foundation for processing larger genomic datasets.

### 3.5 Benchmarking and Testing

The benchmarking and testing component evaluates:

- CPU versus GPU execution performance.
- GPU memory-transfer overhead.
- CUDA kernel execution performance.
- Shared-memory block-size configurations.
- Reusable versus fresh GPU workspace execution.
- Alignment correctness across different mismatch thresholds.
- Concurrent GPU workspace access.
- Performance across different workload densities.

## 4. Development Work Completed

Development has focused on implementing the core CPU and GPU alignment functionality and progressively improving GPU execution performance, memory management, reliability, and scalability.

### 4.1 Core CPU and GPU Alignment

- Implemented a CPU baseline for exact and mismatch-tolerant DNA alignment.
- Developed CUDA-based GPU alignment kernels.
- Implemented parallel DNA sequence comparison.
- Added GPU result processing and mismatch detection.
- Used the CPU implementation as a correctness reference for GPU results.

### 4.2 CUDA and Shared-Memory Optimization

- Explored CUDA shared-memory optimization for DNA alignment.
- Evaluated different CUDA block sizes.
- Benchmarked block-size configurations.
- Investigated GPU execution efficiency and occupancy.
- Improved GPU alignment execution through kernel-level optimization.

### 4.3 GPU Memory Management and Transfer Optimization

- Investigated pinned host memory for efficient data transfers.
- Implemented asynchronous CUDA memory transfers.
- Used CUDA streams to coordinate GPU operations.
- Explored reusable device memory and memory-buffer management.
- Improved GPU transfer and execution profiling.
- Implemented worker-local GPU guide caching to reduce repeated guide preparation.

### 4.4 Asynchronous GPU Workspace Optimization

A reusable asynchronous GPU workspace was developed to reduce repeated allocation and setup overhead.

The implementation includes:

- Reusable host and device memory buffers.
- Asynchronous host-to-device transfers.
- CUDA kernel execution using streams.
- Asynchronous device-to-host result transfers.
- Workspace dimension validation.
- Thread synchronization for safe concurrent workspace access.
- Consistent uppercase sequence output.

The `GPUAsyncWorkspace` implementation allows compatible alignment operations to reuse allocated resources rather than repeatedly creating new workspaces.

### 4.5 Distributed Processing

- Explored Dask-based distributed genomic alignment.
- Investigated genomic chunking and overlapping sequence regions.
- Integrated distributed task scheduling with GPU alignment operations.
- Explored worker-level resource reuse and guide caching.
- Evaluated distributed execution performance.

### 4.6 Benchmarking and Performance Evaluation

Several benchmarking experiments were conducted to evaluate different execution strategies and optimization techniques.

These include:

- CPU versus GPU alignment benchmarking.
- GPU-Dask execution benchmarking.
- CUDA shared-memory block-size benchmarking.
- GPU memory-transfer profiling.
- GPU result-processing optimization.
- Reusable GPU workspace benchmarking.
- Random, sparse-match, and dense-match workload evaluation.

The benchmark suite helps identify performance bottlenecks and evaluate the effectiveness of different GPU optimization strategies.

## 5. Reusable GPU Workspace

The asynchronous GPU alignment implementation supports reusable workspaces through `GPUAsyncWorkspace`.

### Example Usage

```python
from src.alignment.gpu_async import (
    GPUAsyncWorkspace,
    gpu_alignment_async
)

guide = "ATGCGATCGATCGATCGATC"
genome = "ATGCGATCGATCGATCGATC" * 100

workspace = GPUAsyncWorkspace(
    len(guide),
    len(genome)
)

try:
    results = gpu_alignment_async(
        guide,
        genome,
        max_mismatches=2,
        workspace=workspace
    )

    print(results)

finally:
    workspace.stream.synchronize()
    del workspace
```

The workspace is reusable for alignment operations with compatible guide and genome dimensions.

It also includes synchronization to protect shared workspace operations and validation to reject invalid dimensions before GPU allocation.

## 6. GPU Workspace Benchmarking

A dedicated benchmark evaluates the performance of fresh GPU workspace allocation against reusable GPU workspace execution.

### Benchmark File

```text
benchmarks/benchmark_gpu_workspace_workloads.py
```

### Running the Benchmark

```bash
python benchmarks/benchmark_gpu_workspace_workloads.py
```

### Benchmark Configuration

| Parameter | Configuration |
|---|---|
| Genome length | 100,000 bases |
| Guide length | 20 bases |
| Workload types | Random, sparse matches, dense matches |
| Mismatch thresholds | 0, 1, 2, 4 |
| Timing repetitions | 7 |
| Workspace comparison | Fresh versus reused |

### Observed Benchmark Results

In the tested environment, reusable workspace execution was faster than fresh workspace execution in all 12 workload and mismatch-threshold comparisons.

- **Observed speedup range:** 1.47x–2.96x.
- **Correctness:** All GPU results matched the CPU baseline.
- **Lowercase handling:** Verification passed.
- **Workload coverage:** Random, sparse-match, and dense-match sequences.

The measurements are environment-dependent and should not be interpreted as guaranteed speedups across all GPU hardware or workloads.

## 7. Testing and Validation

Automated tests are used throughout development to verify alignment correctness, GPU execution, memory management, concurrency, and input validation.

### Run the Complete Test Suite

```bash
python -m pytest -q
```

### Run GPU Asynchronous Workspace Tests

```bash
python -m pytest tests/test_gpu_async.py -q
```

### Latest Recorded Validation Results

| Validation | Result |
|---|---:|
| Full test suite | 67 passed |
| Subtests | 6 passed |
| GPU async workspace tests | 18 passed |
| Lowercase regression test | Passed |
| Workspace thread-safety test | Passed |
| Workspace dimension validation | Passed |
| Git diff check | Clean |

Numba may generate performance warnings when CUDA grid sizes are small and GPU occupancy is low. These warnings do not necessarily indicate functional failures.

The CPU baseline is used to verify GPU alignment results and maintain consistency between implementations.

## 8. Important Project Directories

The following files are particularly relevant to the CPU and GPU alignment implementation:

| File or Directory | Responsibility |
|---|---|
| `src/alignment/cpu_baseline.py` | CPU reference alignment implementation |
| `src/alignment/gpu_engine.py` | GPU alignment engine |
| `src/alignment/gpu_async.py` | Asynchronous GPU execution and reusable workspace |
| `tests/test_gpu_async.py` | GPU async workspace and regression tests |
| `benchmarks/benchmark_gpu_async.py` | Asynchronous GPU benchmarking |
| `benchmarks/benchmark_gpu_workspace_workloads.py` | Fresh versus reused workspace benchmarking |
| `benchmarks/benchmark_gpu_genome_reuse.py` | GPU-resident genome reuse benchmarking |
| `benchmarks/benchmark_gpu_shared_memory.py` | CUDA shared-memory benchmarking, if present |

## 9. Future Work

Further development will focus on improving performance, scalability, and reliability.

Planned improvements include:

- Further optimizing CUDA kernels to reduce unnecessary computations and improve GPU utilization.
- Investigating more effective memory-transfer strategies.
- Improving overlap between data transfers and GPU computation.
- Evaluating GPU result compaction under different match densities.
- Improving Dask scheduling and worker coordination for larger genomic datasets.
- Exploring better chunk-size selection and workload balancing.
- Conducting more extensive benchmarks across different genome sizes and GPU configurations.
- Expanding automated tests for edge cases and integrated GPU-distributed execution.
- Integrating and validating the complete alignment pipeline with the other project components.

## 10. Project Goal

The long-term goal of GeneWeaver is to provide an efficient and scalable CRISPR alignment solution that combines CPU processing, GPU acceleration, and distributed computing to handle increasingly large genomic datasets while maintaining alignment accuracy and reliability.


By combining parallel sequence comparison, CUDA memory optimization, asynchronous execution, reusable GPU resources, and distributed task scheduling, GeneWeaver aims to demonstrate how modern parallel computing techniques can improve the performance of genomic sequence alignment workloads.

## 11. Team Responsibilities

**Teammate 1 - HPC, CPU/GPU Alignment and Performance**
- CPU alignment baseline and correctness validation.
- Numba CUDA alignment engine and GPU memory transfers.
- Dask distributed scheduling and workload coordination.
- CUDA shared-memory optimization.
- Benchmarking and CPU/GPU performance evaluation.

**Teammate 2 - Bioinformatics Pipeline and Dashboard**
- FASTA parsing and sequence validation using Biopython.
- Sequence chunking and genomic coordinate handling.
- Candidate scoring, including PAM-proximity logic.
- Textual terminal dashboard and result presentation.

**Shared responsibilities:** Interface integration, code review, unit and integration testing, and final project validation.

## 12. Hardware and Runtime Requirements

- Python virtual environment with dependencies installed from `requirements.txt`.
- Compatible NVIDIA GPU and CUDA environment for GPU execution.
- Numba CUDA support compatible with the installed GPU and driver.
- CPU execution remains available for systems without compatible GPU hardware.
- GPU availability should be checked before running GPU workloads.
- The application must distinguish actual GPU execution from CPU fallback.

## 13. Performance Evaluation

Performance comparisons should use identical input sequences and alignment rules.

Measurements may include:
- CPU baseline execution time.
- GPU execution and kernel time.
- Host-to-device and device-to-host transfer time.
- End-to-end execution time.
- Dataset size, chunk size, and hardware configuration.

Use repeated trials and report representative measurements such as median execution time. State clearly whether transfer and result-processing overheads are included. Performance targets must not be presented as achieved results unless supported by measurements.

## 14. Limitations

- GPU execution depends on compatible NVIDIA hardware and CUDA configuration.
- Performance depends on workload size, hardware, memory transfers, and scheduling overhead.
- Distributed execution depends on available workers and their configuration.
- Candidate identification is a computational demonstration, not proof of biological or clinical validity.
- Biological scoring rules and candidate results require appropriate expert review.
