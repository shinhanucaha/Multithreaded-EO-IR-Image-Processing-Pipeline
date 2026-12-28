#include <gtest/gtest.h>

#include "BoundedQueue.hpp"
#include "FrameProcessor.hpp"
#include "WorkerPool.hpp"

#include <atomic>
#include <thread>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace {

cv::Mat make_sample_image(int width, int height, int channels = 3) {
    int type = (channels == 1) ? CV_8UC1 : CV_8UC3;
    cv::Mat img(height, width, type, cv::Scalar::all(40));
    cv::rectangle(img, cv::Rect(width / 4, height / 4, width / 2, height / 2),
                  cv::Scalar::all(220), -1);
    return img;
}

}  // namespace

TEST(FrameProcessorTest, GaussianPreservesDimensions) {
    FrameProcessor proc(ColorMode::Grayscale, false);
    cv::Mat input = make_sample_image(320, 240, 3);
    cv::Mat out = proc.apply_gaussian_denoise(input);

    EXPECT_EQ(out.rows, input.rows);
    EXPECT_EQ(out.cols, input.cols);
    EXPECT_EQ(out.channels(), 1);
    EXPECT_EQ(out.type(), CV_8UC1);
}

TEST(FrameProcessorTest, SobelProducesValidEdgeOutput) {
    FrameProcessor proc(ColorMode::Grayscale, true);
    cv::Mat gray = make_sample_image(160, 120, 1);
    cv::Mat edges = proc.apply_sobel_edges(gray);

    EXPECT_EQ(edges.rows, gray.rows);
    EXPECT_EQ(edges.cols, gray.cols);
    EXPECT_EQ(edges.type(), CV_8UC1);
    // Rectangle boundary must produce non-zero edges
    EXPECT_GT(cv::countNonZero(edges), 0);
}

TEST(FrameProcessorTest, ColorMappingProducesExpectedDimensionsAndChannels) {
    cv::Mat gray = make_sample_image(160, 120, 1);

    for (ColorMode mode : {ColorMode::Grayscale, ColorMode::WhiteHot, ColorMode::BlackHot}) {
        FrameProcessor proc(mode, true);
        cv::Mat out = proc.apply_color_map(gray);
        EXPECT_EQ(out.rows, gray.rows);
        EXPECT_EQ(out.cols, gray.cols);
        EXPECT_EQ(out.channels(), 1);
    }

    FrameProcessor inferno(ColorMode::Inferno, true);
    cv::Mat colored = inferno.apply_color_map(gray);
    EXPECT_EQ(colored.rows, gray.rows);
    EXPECT_EQ(colored.cols, gray.cols);
    EXPECT_EQ(colored.channels(), 3);
    EXPECT_EQ(colored.type(), CV_8UC3);
}

TEST(BoundedQueueTest, RespectsCapacityAndProducerConsumerWorks) {
    BoundedQueue queue(2);
    constexpr int total_items = 20;
    std::atomic<int> max_observed_size{0};
    std::atomic<int> consumed{0};

    std::thread consumer([&]() {
        FrameItem item;
        while (queue.pop(item)) {
            ++consumed;
        }
    });

    for (int i = 0; i < total_items; ++i) {
        ASSERT_TRUE(queue.push({static_cast<std::size_t>(i), make_sample_image(16, 16, 1), {}}));
        int current = static_cast<int>(queue.size());
        int prev = max_observed_size.load();
        while (current > prev && !max_observed_size.compare_exchange_weak(prev, current)) {}
    }
    queue.close();
    consumer.join();

    EXPECT_LE(max_observed_size.load(), 2);
    EXPECT_EQ(consumed.load(), total_items);
}

TEST(WorkerPoolTest, ShutsDownCleanlyWithoutHanging) {
    FrameProcessor proc(ColorMode::Inferno, true);
    std::atomic<int> count{0};

    WorkerPool pool(4, 4, proc, [&](ProcessedFrame pf) {
        EXPECT_EQ(pf.image.channels(), 3);
        ++count;
    });

    pool.start();
    for (int i = 0; i < 12; ++i) {
        ASSERT_TRUE(pool.submit({static_cast<std::size_t>(i), make_sample_image(64, 48, 3), {}}));
    }
    pool.stop();

    EXPECT_EQ(count.load(), 12);
}
