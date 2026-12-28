#pragma once

#include "BoundedQueue.hpp"
#include "FrameProcessor.hpp"

#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

/**
 * Result produced by a worker thread after processing one frame.
 */
struct ProcessedFrame {
    std::size_t sequence = 0;
    cv::Mat image;
    double process_ms = 0.0;     // Processing time only (worker start -> worker finish)
    double end_to_end_ms = 0.0;  // Queue enqueue -> worker finish (includes queue wait)
};

/**
 * A simple, readable worker pool backed by std::thread.
 */
class WorkerPool {
public:
    using ResultCallback = std::function<void(ProcessedFrame)>;

    WorkerPool(std::size_t num_threads,
               std::size_t queue_capacity,
               const FrameProcessor& processor,
               ResultCallback callback);

    ~WorkerPool();

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    void start();
    bool submit(FrameItem item);
    void stop();

    std::size_t thread_count() const { return num_threads_; }
    std::size_t queue_capacity() const { return input_queue_.capacity(); }
    std::size_t max_queue_occupancy() const { return input_queue_.max_occupancy(); }

private:
    void worker_loop();

    std::size_t num_threads_;
    BoundedQueue input_queue_;
    const FrameProcessor& processor_;
    ResultCallback callback_;
    std::vector<std::thread> workers_;
    bool running_ = false;
};
