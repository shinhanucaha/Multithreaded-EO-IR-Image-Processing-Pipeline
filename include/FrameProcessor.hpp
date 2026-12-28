#pragma once

#include <string>
#include <opencv2/core.hpp>

/**
 * Available thermal-style display palettes.
 * Note: Inferno is OpenCV's built-in perceptually uniform colormap; it is NOT
 * claimed to be an exact proprietary FLIR Ironbow palette.
 */
enum class ColorMode {
    Grayscale,
    WhiteHot,
    BlackHot,
    Inferno
};

/**
 * Performs the three core image-processing stages on a single frame:
 *   A. Denoising: 5x5 Gaussian blur on grayscale input
 *   B. Edge detection (optional): Sobel X/Y gradient magnitude
 *   C. Thermal colour mapping: Grayscale, White-Hot, Black-Hot, or Inferno
 */
class FrameProcessor {
public:
    explicit FrameProcessor(ColorMode mode = ColorMode::Inferno,
                            bool enable_edges = true);

    // Runs the full pipeline on `input` and returns the processed image.
    // Grayscale/WhiteHot/BlackHot return 1-channel CV_8UC1; Inferno returns 3-channel CV_8UC3 (BGR).
    cv::Mat process(const cv::Mat& input) const;

    // Individual stages are public so unit tests can verify each one directly.
    cv::Mat apply_gaussian_denoise(const cv::Mat& input) const;
    cv::Mat apply_sobel_edges(const cv::Mat& gray) const;
    cv::Mat apply_color_map(const cv::Mat& gray) const;

    void set_color_mode(ColorMode mode) { color_mode_ = mode; }
    ColorMode color_mode() const { return color_mode_; }

    void set_enable_edges(bool enable) { enable_edges_ = enable; }
    bool enable_edges() const { return enable_edges_; }

    static std::string color_mode_name(ColorMode mode);
    static ColorMode parse_color_mode(const std::string& name);

private:
    ColorMode color_mode_;
    bool enable_edges_;
};
