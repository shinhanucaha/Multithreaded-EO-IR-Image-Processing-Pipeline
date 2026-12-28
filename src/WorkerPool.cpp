#include "WorkerPool.hpp"

#include <algorithm>
#include <chrono>

WorkerPool::WorkerPool(std::size_t num_threads,
                       std::size_t queue_capacity,
                       const FrameProcessor& processor,
                       ResultCallback callback)
    : num_threads_(std::clamp<std::size_t>(num_threads, 1, 4)),
      input_queue_(queue_capacity),
      processor_(processor),
      callback_(std::move(callback)) {}

WorkerPool::~WorkerPool() {
    stop();
}

void WorkerPool::start() {
    if (running_) {
        return;
    }
    running_ = true;
    workers_.reserve(num_threads_);
    for (std::size_t i = 0; i < num_threads_; ++i) {
        workers_.emplace_back(&WorkerPool::worker_loop, this);
    }
}

bool WorkerPool::submit(FrameItem item) {
    if (!running_) {
        return false;
    }
    return input_queue_.push(std::move(item));
}

void WorkerPool::stop() {
    if (!running_) {
        return;
    }
    running_ = false;
    input_queue_.close();
    for (std::thread& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
}

void WorkerPool::worker_loop() {
    FrameItem item;
    while (input_queue_.pop(item)) {
        const auto t0 = std::chrono::steady_clock::now();
        cv::Mat processed = processor_.process(item.image);
        const auto t1 = std::chrono::steady_clock::now();

        const double proc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double e2e_ms = std::chrono::duration<double, std::milli>(t1 - item.enqueue_time).count();

        if (callback_) {
            ProcessedFrame out;
            out.sequence = item.sequence;
            out.image = std::move(processed);
            out.process_ms = proc_ms;
            out.end_to_end_ms = e2e_ms;
            callback_(std::move(out));
        }
    }
}
