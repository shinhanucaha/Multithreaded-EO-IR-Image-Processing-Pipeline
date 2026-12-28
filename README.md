# Multithreaded EO/IR Image Processing Pipeline

A C++17 application for processing recorded infrared and visible-light videos using OpenCV. The project explores basic image-processing techniques, multithreaded frame processing and performance benchmarking on Linux.

## Architecture

```text
         Recorded Video
       (OpenCV VideoCapture)
                 |
                 v
        Producer / Main Thread
                 |
          Numbered Frames
                 |
                 v
           Bounded Queue
       (mutex + condition_variable)
                 |
          Blocking Backpressure
                 |
                 v
          Worker Thread Pool
              (1–4)
                 |
                 v
          Frame Processing
          ├── Gaussian Blur
          ├── Sobel Edge Detection
          └── Colour Mapping
                 |
                 v
          Processed Frames
                 |
                 v
          Performance Metrics
             FPS / p50 / p95
```

The producer reads frames and places them in a bounded queue. Worker threads retrieve frames and process them independently. When the queue reaches its capacity, the producer waits until space becomes available.

Each frame passes through the following operations:

1. **Denoising:** Applies a 5×5 Gaussian blur to reduce image noise.
2. **Edge detection:** Uses Sobel X and Y gradients to produce an edge-magnitude image, with optional blending.
3. **Colour mapping:** Supports Grayscale, White-Hot, Black-Hot and Inferno palettes.

The Inferno palette uses OpenCV's built-in colour map and is not an exact FLIR Ironbow implementation.

## Implementation

The project is divided into three main components:

| Component | Responsibility |
|---|---|
| `BoundedQueue` | Thread-safe FIFO queue with fixed capacity, blocking operations and shutdown handling. |
| `FrameProcessor` | Gaussian filtering, Sobel edge enhancement and colour mapping. |
| `WorkerPool` | Creates and manages worker threads, distributes frames and joins threads during shutdown. |

`main.cpp` handles video input, execution modes and benchmark reporting.

Unit tests are implemented using GoogleTest.

## Project Structure

```text
mvp/
├── data/
│   ├── ordinary/
│   └── thermal/
├── results/
│   └── benchmark_results.csv
├── include/
│   ├── BoundedQueue.hpp
│   ├── FrameProcessor.hpp
│   └── WorkerPool.hpp
├── src/
│   ├── BoundedQueue.cpp
│   ├── FrameProcessor.cpp
│   ├── WorkerPool.cpp
│   └── main.cpp
├── tests/
│   └── test_pipeline.cpp
├── CMakeLists.txt
├── README.md
└── LEARNING_GUIDE.md
```

Video files are kept outside version control. See the dataset notes below for the input sources.

## Build and Run

### Dependencies

- C++17 compiler
- CMake
- Ninja
- OpenCV
- GoogleTest

### Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Run Tests

```bash
ctest --test-dir build --output-on-failure
```

### Generate a Sample Video

```bash
./build/eoir_pipeline --generate sample_720p.avi
```

### Benchmark Real Videos

The benchmark compares sequential processing with parallel execution using different worker counts.

Example commands (confirm the command-line flags using `--help` before committing this section):

```bash
./build/eoir_pipeline --input data/thermal/irval_seq01.avi \
  --mode bench --max-frames 150 \
  --queue-size 8 --warmup 10 --runs 3 \
  --csv results/benchmark_results.csv
```

```bash
./build/eoir_pipeline --input data/ordinary/nature_1080p.mp4 \
  --mode bench --max-frames 150 \
  --queue-size 8 --warmup 10 --runs 3 \
  --csv results/benchmark_results.csv
```

### Optional Sanitizer Build

AddressSanitizer and UndefinedBehaviorSanitizer can be enabled with:

```bash
cmake -S . -B build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"

cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

Passing unit tests does not, by itself, prove that a concurrent program is free of data races.

## Benchmark Methodology

The benchmarks use two recorded videos:

| Input | Resolution | Frames measured |
|---|---:|---:|
| IRVAL infrared video | 1280×1024 | 150 |
| Nature video | 1920×1080 | First 150 of 939 |

Each configuration is run three times, with 10 warm-up frames before measurement.

The compared configurations are:

- Sequential processing.
- Parallel processing with one worker.
- Parallel processing with two workers.
- Parallel processing with four workers.

The benchmark uses a queue capacity of eight frames and applies the same image-processing operations in every configuration.

OpenCV's internal thread count is set to one using `cv::setNumThreads(1)` to reduce interference from OpenCV's own parallel processing.

### What is measured?

- **FPS:** Processed frames divided by total elapsed benchmark time.
- **Processing latency:** Time between a worker starting and finishing a frame.
- **End-to-end latency:** Time from frame enqueue to processing completion, including queue waiting time.
- **p50 / p95:** Median and 95th-percentile latency.
- **Queue occupancy:** Maximum number of frames waiting in the queue.
- **Dropped frames:** Number of frames discarded during processing.

The FPS and speedup figures below use pooled results across the three repetitions:

\[
\text{Pooled FPS} =
\frac{\text{Total processed frames}}
{\text{Total elapsed time}}
\]

\[
\text{Speedup} =
\frac{\text{Parallel pooled FPS}}
{\text{Sequential pooled FPS}}
\]

### Benchmark Environment

| Parameter | Configuration |
|---|---|
| OS | Manjaro Linux 27.1 |
| CPU | 11th Gen Intel Core i5-11320H |
| CPU configuration | 4 cores / 8 logical threads |
| Compiler | GCC 16.2.1 |
| Build | Release (`-O3`) |
| OpenCV | 5.1.0 |
| OpenCV internal threads | 1 |
| Queue capacity | 8 |
| Warm-up frames | 10 |
| Repetitions | 3 |

### Benchmark Results

**1. Infrared Video — 1280×1024**

| Mode | Workers | Frames | FPS | Proc. p50 (ms) | Proc. p95 (ms) | E2E p50 (ms) | E2E p95 (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 1 | 450 | 125.64 | 7.52 | 10.44 | 7.52 | 10.44 | 1.00× |
| Parallel | 1 | 450 | 115.14 | 8.40 | 9.97 | 77.97 | 80.28 | 0.92× |
| Parallel | 2 | 450 | 170.54 | 11.23 | 14.45 | 57.19 | 70.13 | 1.36× |
| Parallel | 4 | 450 | 193.43 | 20.46 | 23.30 | 61.39 | 66.01 | 1.54× |

**2. Ordinary Video — 1920×1080**

| Mode | Workers | Frames | FPS | Proc. p50 (ms) | Proc. p95 (ms) | E2E p50 (ms) | E2E p95 (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 1 | 450 | 64.51 | 15.35 | 17.18 | 15.35 | 17.18 | 1.00× |
| Parallel | 1 | 450 | 59.75 | 16.77 | 17.64 | 151.11 | 155.38 | 0.93× |
| Parallel | 2 | 450 | 88.34 | 22.52 | 24.34 | 112.88 | 119.06 | 1.37× |
| Parallel | 4 | 450 | 100.30 | 37.13 | 54.25 | 111.82 | 153.14 | 1.55× |

The complete per-run measurements are stored in `results/benchmark_results.csv`.

### Observations

- Parallel processing with two and four workers achieved higher throughput than sequential processing on both videos.
- The one-worker configuration was slower than sequential execution. Queue operations and thread coordination introduce overhead without providing additional processing concurrency.
- Four workers delivered the highest measured throughput, reaching approximately 1.54–1.55× the sequential baseline.
- Higher worker counts did not reduce individual-frame latency. Processing and queue-inclusive latency increased, illustrating the difference between throughput and latency.
- The bounded queue reached its configured capacity during the benchmarks. Blocking backpressure prevented additional frames from accumulating, and no frames were dropped.

The measured speedup is below the number of workers. Scheduling overhead, synchronisation and memory traffic are possible contributors; the benchmark does not isolate their individual effects.

## Dataset Sources

**Infrared video:** [IRVAL Dataset](https://huggingface.co/datasets/zytlhy/IRVAL)

**Ordinary video:** [Pixabay Nature Video](https://pixabay.com/videos/nature-water-flower-blue-lake-38678/)

The benchmark uses recorded inputs rather than live camera feeds. Thermal-style colour mapping is applied to image intensities; the project does not recover calibrated temperature measurements.

## Limitations

- Uses pre-recorded video through OpenCV `VideoCapture`.
- Frames are loaded into memory before timed processing begins.
- Video decoding and display rendering are excluded from the reported FPS.
- Does not implement V4L2 camera capture, `mmap()` buffer sharing, GPU processing or deep-learning inference.
- Does not include a Qt operator interface.

The project focuses on understanding image-processing operations, thread coordination and performance measurement in a Linux C++ application.
