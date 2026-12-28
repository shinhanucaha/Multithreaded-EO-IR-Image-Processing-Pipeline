#include "BoundedQueue.hpp"

#include <algorithm>

BoundedQueue::BoundedQueue(std::size_t capacity)
    : capacity_(std::max<std::size_t>(1, capacity)) {}

bool BoundedQueue::push(FrameItem item) {
    std::unique_lock<std::mutex> lock(mutex_);

    not_full_.wait(lock, [this]() {
        return closed_ || queue_.size() < capacity_;
    });

    if (closed_) {
        return false;
    }

    item.enqueue_time = std::chrono::steady_clock::now();
    queue_.push(std::move(item));
    if (queue_.size() > max_occupancy_) {
        max_occupancy_ = queue_.size();
    }

    lock.unlock();
    not_empty_.notify_one();
    return true;
}

bool BoundedQueue::pop(FrameItem& out) {
    std::unique_lock<std::mutex> lock(mutex_);

    not_empty_.wait(lock, [this]() {
        return closed_ || !queue_.empty();
    });

    if (queue_.empty()) {
        return false;
    }

    out = std::move(queue_.front());
    queue_.pop();

    lock.unlock();
    not_full_.notify_one();
    return true;
}

void BoundedQueue::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
}

std::size_t BoundedQueue::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
}

std::size_t BoundedQueue::max_occupancy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_occupancy_;
}

bool BoundedQueue::is_closed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_;
}
