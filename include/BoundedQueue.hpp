#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <queue>
#include <opencv2/core.hpp>

/**
 * Represents one video frame moving through the pipeline.
 * Each frame carries a sequence number and the timestamp when it was enqueued
 * so we can measure end-to-end latency (queue wait + processing time).
 */
struct FrameItem {
    std::size_t sequence = 0;
    cv::Mat image;
    std::chrono::steady_clock::time_point enqueue_time{};
};

/**
 * A bounded, thread-safe producer-consumer queue.
 *
 * When the queue reaches `capacity`, push() BLOCKS the producer until a worker
 * pops a frame and frees space. This prevents unbounded memory growth and is
 * known as "backpressure".
 */
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity);

    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    // Adds an item to the queue. Blocks if full.
    // Returns false if the queue has been closed.
    bool push(FrameItem item);

    // Removes an item from the queue. Blocks if empty.
    // Returns false only when the queue is both closed AND empty.
    bool pop(FrameItem& out);

    // Marks the queue as closed and wakes all waiting producers/consumers.
    void close();

    std::size_t size() const;
    std::size_t capacity() const { return capacity_; }
    std::size_t max_occupancy() const;
    bool is_closed() const;

private:
    std::size_t capacity_;
    std::queue<FrameItem> queue_;
    std::size_t max_occupancy_ = 0;
    bool closed_ = false;

    mutable std::mutex mutex_;
    std::condition_variable not_full_;
    std::condition_variable not_empty_;
};
