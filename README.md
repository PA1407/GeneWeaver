# GeneWeaver – GPU-Accelerated CRISPR Alignment Engine

## 1. Project Overview

GeneWeaver is a GPU-accelerated CRISPR sequence alignment engine designed to identify matching DNA sequences within large genomic sequences. The project aims to improve the speed and efficiency of genomic alignment by combining CPU-based processing, GPU parallel computation, and distributed task scheduling. It supports exact sequence matching as well as mismatch-tolerant alignment, allowing users to identify genomic regions that closely match a given guide sequence. The main objective is to explore how GPU computing and parallel processing can accelerate DNA alignment workloads compared with traditional CPU-based approaches.

## 2. Technologies Used

The project uses the following technologies:

- **Python:** Main programming language for implementing the alignment engine and coordinating the different components.
- **NumPy:** Used for efficient DNA sequence encoding, array operations, and alignment result processing.
- **Numba CUDA:** Used to develop GPU kernels that perform parallel DNA sequence comparisons.
- **CUDA:** Provides GPU acceleration and device memory management for parallel execution.
- **Dask Distributed:** Used to divide genomic data into chunks and distribute alignment tasks across workers.
- **Pinned Memory and CUDA Streams:** Used to investigate asynchronous memory transfers and improve GPU data movement.
- **Unittest:** Used to validate functionality and maintain correctness throughout development.
- **Git and GitHub:** Used for version control, collaboration, and tracking development progress.

## 3. System Architecture

GeneWeaver follows a modular architecture consisting of several main components:

1. **CPU Alignment Engine:** Provides a baseline implementation for DNA sequence matching and mismatch detection.
2. **GPU Alignment Engine:** Uses Numba CUDA kernels to compare DNA sequences in parallel across GPU threads.
3. **GPU Memory Optimization:** Uses reusable device memory, guide caching, shared memory, pinned host memory, and asynchronous CUDA transfers to investigate performance improvements.
4. **Distributed Scheduler:** Uses Dask to divide genomic sequences into overlapping chunks and schedule alignment tasks.
5. **Benchmarking and Testing:** Evaluates execution time, memory-transfer overhead, correctness, and performance across different workloads.

The modular design allows individual components to be optimized and tested independently while supporting integration into the complete alignment pipeline.

## 4. Development Work Completed – First Two Weeks

During the first two weeks, the core CPU and GPU alignment functionality was developed and integrated. A CPU baseline was established for exact and mismatch-tolerant DNA matching, followed by a CUDA-based implementation that performs parallel sequence comparisons on the GPU. Shared-memory optimization and Dask-based distributed processing were explored to improve data handling and scalability. The GPU scheduler was integrated with the alignment engine, including reusable guide caching to reduce repeated transfers. Further optimization work investigated asynchronous CUDA transfers, reusable memory buffers, vectorized DNA encoding, and efficient processing of GPU alignment results. Benchmarking experiments compared CPU, direct GPU, and GPU-Dask execution, while additional experiments evaluated double buffering, GPU result compaction, and early-exit kernel execution. These experiments helped identify performance bottlenecks and determine which optimizations were beneficial for different workloads. The implementation was continuously validated, with the existing automated test suite reaching 56 passing tests.

## 5. Future Work

The next stages of GeneWeaver development will focus on improving performance, scalability, and reliability. Planned work includes:

- Further optimizing CUDA kernels to reduce unnecessary computations and improve GPU utilization.
- Investigating more effective memory-transfer strategies and overlapping data transfers with GPU computation.
- Evaluating GPU result compaction and other result-processing techniques under different match densities.
- Improving Dask scheduling and worker coordination for larger genomic datasets and distributed environments.
- Exploring better chunk-size selection and workload balancing.
- Conducting more extensive performance benchmarks across different genome sizes and mismatch thresholds.
- Expanding automated tests to cover larger datasets, edge cases, and integrated GPU-distributed execution.
- Integrating and validating the complete alignment pipeline with the other project components.

## 6. Project Goal

The long-term goal of GeneWeaver is to provide an efficient and scalable CRISPR alignment solution that combines CPU processing, GPU acceleration, and distributed computing to handle increasingly large genomic datasets while maintaining alignment accuracy and reliability.