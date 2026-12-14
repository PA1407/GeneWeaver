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
# GeneWeaver
GPU-Accelerated CRISPR Alignment Engine

 1. ABSTRACT

GeneWeaver is a GPU-Accelerated CRISPR Alignment Engine designed to identify potential CRISPR off-target locations by processing and comparing genomic DNA sequences.

CRISPR-Cas systems are widely used for targeted genome editing. However, guide RNA may interact with unintended DNA regions that have similar sequences to the intended target. Identifying these potential off-target locations requires comparing DNA sequences across large genomic datasets. Searching a human genome containing approximately 3.2 billion base pairs can involve substantial computational work.

GeneWeaver addresses this computational challenge by combining genomic sequence processing, CPU-based alignment, GPU acceleration and distributed task scheduling. The system uses BioPython to parse FASTA files and prepare genomic sequences for processing. Large sequences are divided into manageable chunks, which are processed using CPU or GPU alignment approaches. Numba and CUDA are used to accelerate suitable alignment calculations, while Dask coordinates chunk-level workloads.

The candidate results are evaluated using scoring logic that includes PAM sequence proximity. A Textual-based Terminal User Interface (TUI) provides processing progress, alignment findings, performance information and candidate results.

The primary goal is to develop an efficient and scalable computational prototype that demonstrates accelerated genomic sequence alignment and potential off-target candidate identification.

 2. INTRODUCTION

CRISPR (Clustered Regularly Interspaced Short Palindromic Repeats) is a gene-editing technology that enables targeted modifications in DNA sequences.

In CRISPR-Cas9 systems, guide RNA directs the Cas protein towards a specific DNA target sequence. However, the guide RNA may also recognize similar sequences at unintended genomic locations. These unintended locations are referred to as off-target sites.

Identifying potential off-target sites is important because unintended interactions may affect the accuracy of genome editing.

Traditional sequence comparison methods that rely on ordinary Python loops, string matching or regular expressions may become computationally expensive when processing very large genomic datasets.

GeneWeaver explores the use of GPU computing and distributed processing to improve the efficiency of genomic sequence alignment.

The system combines FASTA parsing, sequence chunking, CPU/GPU alignment, candidate scoring and a terminal dashboard into a modular application.

 3. PROBLEM STATEMENT

Searching large genomic datasets for potential CRISPR off-target locations requires comparing a target DNA sequence against numerous genomic regions.

A human genome contains approximately 3.2 billion base pairs. Processing such a large amount of sequence data using straightforward Python string matching, regular expressions or simple loops can require considerable execution time and computational resources.

The major challenges include:

- Processing large genomic DNA sequence datasets efficiently.
- Dividing large sequences into manageable processing units.
- Performing repeated sequence alignment calculations.
- Reducing computation time through GPU acceleration.
- Coordinating multiple genomic chunks using distributed scheduling.
- Identifying and ranking potential off-target candidate regions.
- Displaying alignment results and processing progress clearly.

Therefore, there is a need for an efficient computational system that combines CPU-based alignment, GPU acceleration and distributed processing to handle large genomic sequence datasets.

4. OBJECTIVES

The main objectives of GeneWeaver are:

1. To develop a genomic parser using BioPython for reading FASTA files.
2. To validate and normalize DNA sequence data.
3. To divide large genomic sequences into manageable chunks.
4. To implement a CPU-based alignment approach as a reference baseline.
5. To accelerate sequence alignment calculations using Numba and CUDA.
6. To manage CPU/GPU memory transfers efficiently.
7. To coordinate genomic chunk processing using Dask.
8. To identify potential CRISPR off-target candidate regions.
9. To rank candidate regions using scoring logic that includes PAM sequence proximity.
10. To develop an interactive terminal dashboard using Textual.
11. To compare CPU and GPU execution performance.
12. To develop and demonstrate a working computational prototype.

5. EXISTING SYSTEM

In conventional sequence-processing approaches, genomic sequences are compared using CPU-based computation, such as ordinary Python loops, string matching or other sequence comparison methods.

When the dataset becomes very large, processing every genomic region sequentially can require substantial execution time.

Limitations of straightforward approaches include:

- High computational cost for large datasets.
- Sequential processing of many comparison operations.
- Limited utilization of parallel processing capabilities.
- Difficulty managing large genomic workloads.
- Limited visibility into processing progress and performance.

6. PROPOSED SYSTEM

GeneWeaver proposes a modular genomic sequence alignment system that combines CPU processing, GPU acceleration and distributed scheduling.

The system accepts genomic DNA sequences in FASTA format and processes them through multiple stages.

First, BioPython reads the FASTA records and prepares the sequence data. The parser validates and normalizes the sequences before dividing them into manageable chunks.

The CPU baseline provides a reference implementation for alignment calculations. The GPU alignment engine uses Numba CUDA kernels to execute suitable calculations on supported NVIDIA GPUs.

Dask coordinates the processing of genomic chunks across available workers or GPUs. The resulting candidate information is collected and passed to the scoring module.

The scoring module evaluates potential off-target candidates using documented biological ranking logic, including PAM sequence proximity.

Finally, the Textual dashboard displays processing progress, alignment results, highlighted mismatches and available performance information.

 7. TECHNOLOGIES USED
| Technology | Purpose in GeneWeaver |
| Python | Primary programming language for application development |
| BioPython | Reading and processing FASTA genomic sequence files |
| Numba | Compiling Python functions for accelerated execution |
| CUDA | GPU programming platform for parallel computation |
| Dask | Distributed scheduling and coordination of genomic chunks |
| Textual | Developing the terminal user interface |
| CuPy | Additional GPU-array technology mentioned in the project summary |
| Pytest | Testing application modules and validating functionality |
| Git | Source code version control |
| GitHub | Repository hosting and team collaboration |



# 8. SYSTEM ARCHITECTURE

GeneWeaver follows a modular architecture in which each component performs a specific responsibility.

## 8.1 Architecture flow

FASTA Input  
↓  
BioPython Genomic Parser  
↓  
DNA Sequence Validation and Normalization  
↓  
Sequence Chunking  
↓  
CPU Baseline / CUDA GPU Alignment Engine  
↓  
Dask Distributed Scheduler  
↓  
Candidate Result Aggregation  
↓  
PAM-Proximity Scoring  
↓  
Textual Terminal Dashboard  
↓  
Ranked Candidate Results and Performance Summary

## 8.2 Explanation of architecture components

**1. FASTA Input**

The user provides a FASTA file containing genomic DNA sequence data and the target sequence required for alignment.

**2. Genomic Parser**

The parser reads FASTA records using BioPython. It extracts sequence identifiers, descriptions and sequence content.

**3. DNA Sequence Validation**

The input sequences are checked for supported DNA characters and normalized into a consistent representation.

**4. Sequence Chunking**

Large genomic sequences are divided into smaller chunks. Chunk identifiers and genomic coordinates are retained so that results can be traced back to their original locations.

**5. CPU Baseline**

A pure-Python alignment implementation provides reference results and baseline execution timings.

**6. CUDA GPU Alignment Engine**

The alignment calculation is adapted to a Numba CUDA kernel using @cuda.jit. Input arrays are transferred from host memory (CPU RAM) to device memory (GPU VRAM), processed by GPU threads and returned to host memory.

**7. Distributed Scheduler**

Dask coordinates chunk-level processing across available workers or GPUs. It collects completed results and tracks task status.

**8. Candidate Result Aggregation**

The results from the alignment process are collected and organized for further evaluation.

**9. PAM-Proximity Scoring**

Potential off-target candidates are evaluated using the agreed biological ranking logic, including PAM sequence proximity.

**10. Textual Dashboard**

The dashboard displays job status, progress, alignment findings, highlighted mismatches and performance information where available.

# 9. MAIN MODULES AND THEIR RESPONSIBILITIES

## 9.1 Genomic Parser

**Technology:** Python and BioPython

Responsibilities:
- Read FASTA records.
- Extract record identifiers and DNA sequences.
- Validate and clean DNA strings.
- Handle empty or unsupported input.
- Divide sequences into manageable chunks.
- Prepare sequence data and metadata for alignment.

**Expected Output:** Parsed records and chunked sequence data.

## 9.2 CPU Baseline

**Technology:** Pure Python

Responsibilities:
- Implement the initial sequence alignment approach.
- Establish a reference implementation.
- Verify correctness using known test cases.
- Measure elapsed execution time.
- Provide a baseline for CPU/GPU comparison.

**Expected Output:** Reference alignment results and baseline timing.

## 9.3 CUDA Kernel Engine

**Technology:** Numba and CUDA

Responsibilities:
- Implement the GPU alignment kernel using @cuda.jit.
- Manage host-to-device and device-to-host memory transfers.
- Allocate GPU memory.
- Execute alignment calculations using GPU threads.
- Compare GPU output against CPU reference results.

**Expected Output:** GPU alignment results and execution timing.

## 9.4 Distributed Scheduler

**Technology:** Dask

Responsibilities:
- Submit genomic chunks as processing tasks.
- Coordinate worker execution.
- Manage chunk-level workloads.
- Collect results from completed tasks.
- Track task status and failures.

**Expected Output:** Combined results and task status.

## 9.5 Scoring Logic

**Technology:** Python

Responsibilities:
- Evaluate potential off-target candidate regions.
- Calculate sequence comparison metrics.
- Apply the documented biological ranking logic.
- Include PAM sequence proximity in candidate ranking.
- Produce ranked candidate results.

**Expected Output:** Ranked candidate results.

## 9.6 TUI Dashboard

**Technology:** Textual

Responsibilities:
- Display processing status.
- Show progress indicators.
- Display alignment findings.
- Highlight mismatched base pairs in red.
- Present GPU memory and utilization information when available.
- Display final candidate results.

**Expected Output:** Interactive terminal dashboard.

# 10. TWO-MEMBER TASK ALLOCATION

The project is divided between two teammates according to their primary responsibilities.

## 10.1 Teammate 1 – HPC, CPU/GPU Alignment and Performance

Responsibilities:

- Implement the pure-Python CPU alignment baseline.
- Define repeatable benchmark inputs.
- Record baseline execution time.
- Develop the Numba CUDA kernel.
- Implement GPU memory allocation and data transfers.
- Compare GPU results against CPU reference results.
- Integrate Dask for chunk-level workload coordination.
- Investigate CUDA shared-memory optimization.
- Develop performance tests and benchmark scripts.

## 10.2 Teammate 2 – Bioinformatics Pipeline, Scoring and Dashboard

Responsibilities:

- Implement FASTA ingestion and parsing using BioPython.
- Validate DNA sequence characters.
- Handle empty, malformed and unsupported input.
- Divide large genomic sequences into manageable chunks.
- Prepare the data format passed to the alignment module.
- Implement and document candidate-ranking logic, including PAM proximity.
- Develop the Textual terminal interface.
- Display alignment results and highlight mismatches.
- Display GPU memory and utilization information when available.
- Prepare sample FASTA inputs, user instructions and dashboard screenshots.

## 10.3 Shared Responsibilities

Both teammates are responsible for:

- Agreeing on the alignment input/output contract.
- Defining the chunk format and result schema.
- Reviewing each other's code.
- Writing unit and integration tests.
- Integrating the parser, alignment engine, scheduler, scoring module and dashboard.
- Performing end-to-end testing.
- Measuring CPU/GPU performance.
- Preparing project documentation, presentation and final demonstration.

# 11. FOUR-WEEK DEVELOPMENT PLAN

## Week 1 – Initial Development

**Teammate 1:**
- Build the pure-Python alignment baseline.
- Define the benchmark method.
- Record CPU execution timings.

**Teammate 2:**
- Use BioPython to parse FASTA files.
- Validate genomic records.
- Implement sequence chunking.

**Joint Checkpoint:**
Agree on sequence, chunk and result formats. Run a small end-to-end CPU test.

## Week 2 – GPU and Dashboard Development

**Teammate 1:**
- Port the selected alignment calculation to Numba CUDA.
- Implement GPU memory transfers.
- Test the GPU execution path.

**Teammate 2:**
- Build the Textual TUI skeleton.
- Implement progress indicators.
- Connect the dashboard to parser and job status.

**Joint Checkpoint:**
Run the GPU path where compatible hardware is available and compare sample results with CPU output.

## Mid-Project Review

- Demonstrate processing of a large test dataset.
- Present CPU/GPU performance measurements.
- Explain hardware details.
- Demonstrate the parser and dashboard.
- Present correctness checks and known limitations.

## Week 3 – Distributed Processing and Scoring

**Teammate 1:**
- Integrate Dask.
- Coordinate chunk workloads across available workers or GPUs.

**Teammate 2:**
- Implement biological scoring, including PAM proximity.
- Display ranked results in the dashboard.

**Joint Checkpoint:**
Verify chunk aggregation and ensure scoring receives the correct alignment output.

## Week 4 – Optimization and Final Integration

**Teammate 1:**
- Investigate CUDA shared-memory optimization.
- Measure performance improvements.

**Teammate 2:**
- Refine the dashboard.
- Highlight mismatched base pairs in red.
- Improve progress and result views.

**Joint Checkpoint:**
Complete regression, performance and end-to-end testing. Prepare the project report, presentation and demonstration.

# 12. TESTING AND VALIDATION

Testing is required to verify that each module performs its expected function.

The project testing checklist includes:

1. Verify that valid FASTA files are parsed correctly.
2. Verify that malformed or empty input produces useful error messages.
3. Confirm that sequence chunking preserves sequence content.
4. Check that chunk boundaries do not cause missing or duplicated sequence bases.
5. Verify that the CPU baseline produces repeatable results.
6. Compare GPU output against CPU reference output.
7. Verify that CPU and GPU execution timings use the same input and documented measurement method.
8. Confirm that GPU unavailability is reported clearly.
9. Verify that Dask tasks complete and all submitted chunks are accounted for.
10. Test PAM-proximity scoring.
11. Verify that the Textual dashboard displays progress and final results.
12. Perform a complete end-to-end run from FASTA input to displayed results.

# 13. PERFORMANCE MEASUREMENT

The project document specifies a mid-project target of at least **100x speedup** for alignment calculations.

This is a performance target to evaluate, not an achieved result.

Performance evaluation should include:

- CPU baseline execution time.
- GPU execution time.
- GPU kernel execution time.
- Host-to-device transfer time.
- Device-to-host transfer time.
- End-to-end processing time.
- Dataset size and chunk size.
- CPU, GPU and RAM specifications.
- CUDA and software versions.

Multiple trials should be performed, and a representative statistic such as the median should be reported.

The speedup can be calculated using:

Speedup = CPU Execution Time / GPU Execution Time

The comparison must use the same input data and alignment rules. The report must state whether memory-transfer time is included.

If the 100x target is not achieved, the actual measured result and performance bottlenecks should be reported honestly.

# 14. HARDWARE AND ENVIRONMENT REQUIREMENTS

The CUDA implementation requires a compatible NVIDIA GPU and a working CUDA environment supported by the selected Numba version.

The project should verify GPU availability before execution.

If compatible GPU hardware is unavailable, parser development, CPU alignment, testing and dashboard development can continue locally. GPU execution can be performed on an approved GPU-enabled machine or cloud environment if permitted.

The application must report the actual execution mode. CPU execution must never be presented as GPU execution.

A Python virtual environment and compatible dependency versions should be maintained using requirements.txt.

Small sample FASTA files should be provided for reproducible testing. Large or private genomic datasets should not be committed to the public repository.

# 15. EXPECTED OUTCOMES

The expected outcomes of GeneWeaver are:

- A functional FASTA genomic parser.
- Validated and normalized genomic sequence data.
- A sequence chunking mechanism.
- A CPU-based reference alignment implementation.
- A GPU-accelerated alignment implementation where supported.
- Distributed chunk processing using Dask.
- Candidate scoring that includes PAM sequence proximity.
- A Textual-based terminal dashboard.
- CPU/GPU correctness and performance comparisons.
- A working computational prototype demonstrating the complete processing workflow.

# 16. LIMITATIONS

- GPU execution depends on compatible NVIDIA hardware and CUDA configuration.
- Performance improvements depend on dataset size, alignment algorithm, hardware and memory-transfer overhead.
- Distributed execution depends on available workers and configuration.
- The exact alignment algorithm and biological scoring rules must be documented and reviewed by the team and mentor.
- Candidate identification is a computational demonstration and does not establish biological or clinical validity.

GeneWeaver must not be presented as clinically validated CRISPR safety guidance or as a replacement for expert biological review.

# 17. FUTURE ENHANCEMENTS

Potential improvements include:

1. Further optimization of CUDA kernels.
2. Investigation of CUDA shared-memory techniques.
3. Improved distributed processing across available GPU workers.
4. Refinement of candidate-ranking logic.
5. Improved visualization of alignment results.
6. Support for larger genomic datasets.
7. More extensive correctness and performance evaluation.



# 19. CONCLUSION

GeneWeaver aims to develop a GPU-accelerated genomic sequence alignment engine for identifying potential CRISPR off-target locations.

The project combines BioPython-based FASTA parsing, sequence chunking, CPU-based alignment, Numba CUDA acceleration, Dask distributed scheduling, biological candidate scoring and a Textual terminal dashboard.

By separating the application into independent modules, the system supports modular development, testing and integration.

The project focuses on demonstrating how parallel and distributed computing techniques can improve the processing of large genomic sequence datasets.

The final outcome is intended to be a computational prototype that demonstrates genomic sequence processing, candidate ranking and performance evaluation.

---



**Project:** GeneWeaver – GPU-Accelerated CRISPR Alignment Engine  
**Organization:** Infotact Solutions  
**Domain:** Python Development, Bioinformatics and High-Performance Computing
