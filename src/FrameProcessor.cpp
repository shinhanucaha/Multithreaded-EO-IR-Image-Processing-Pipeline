#include "FrameProcessor.hpp"

#include <algorithm>
#include <cctype>
#include <opencv2/imgproc.hpp>

FrameProcessor::FrameProcessor(ColorMode mode, bool enable_edges)
    : color_mode_(mode), enable_edges_(enable_edges) {}

cv::Mat FrameProcessor::apply_gaussian_denoise(const cv::Mat& input) const {
    cv::Mat gray;
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else if (input.channels() == 4) {
        cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = input.clone();
    }

    // 5x5 Gaussian blur: replaces each pixel with a weighted average of its
    // 5x5 neighborhood. Center pixels get higher weight than outer pixels,
    // which reduces high-frequency sensor noise while preserving broad shapes.
    cv::Mat denoised;
    cv::GaussianBlur(gray, denoised, cv::Size(5, 5), 0.0);
    return denoised;
}

cv::Mat FrameProcessor::apply_sobel_edges(const cv::Mat& gray) const {
    // Sobel operators approximate horizontal (Gx) and vertical (Gy) intensity
    // derivatives. Strong changes in brightness correspond to object edges.
    cv::Mat grad_x, grad_y;
    cv::Sobel(gray, grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(gray, grad_y, CV_32F, 0, 1, 3);

    // Compute gradient magnitude sqrt(Gx^2 + Gy^2) and convert back to 8-bit.
    cv::Mat mag_f, mag_u8;
    cv::magnitude(grad_x, grad_y, mag_f);
    cv::convertScaleAbs(mag_f, mag_u8);
    return mag_u8;
}

cv::Mat FrameProcessor::apply_color_map(const cv::Mat& gray) const {
    switch (color_mode_) {
        case ColorMode::Grayscale:
        case ColorMode::WhiteHot:
            // Higher intensity values appear brighter (white = hot).
            return gray.clone();

        case ColorMode::BlackHot: {
            // Invert intensity so higher values appear darker (black = hot).
            cv::Mat inverted;
            cv::bitwise_not(gray, inverted);
            return inverted;
        }

        case ColorMode::Inferno: {
            // OpenCV's built-in Inferno colormap (dark purple -> orange -> yellow).
            // Not claimed to be an exact Ironbow palette.
            cv::Mat colored;
            cv::applyColorMap(gray, colored, cv::COLORMAP_INFERNO);
            return colored;
        }
    }
    return gray.clone();
}

cv::Mat FrameProcessor::process(const cv::Mat& input) const {
    // Stage A: Denoise
    cv::Mat denoised = apply_gaussian_denoise(input);

    // Stage B: Optional edge enhancement (blend edges back onto denoised frame)
    cv::Mat combined = denoised;
    if (enable_edges_) {
        cv::Mat edges = apply_sobel_edges(denoised);
        cv::addWeighted(denoised, 0.85, edges, 0.35, 0.0, combined);
    }

    // Stage C: Thermal-style colour mapping
    return apply_color_map(combined);
}

std::string FrameProcessor::color_mode_name(ColorMode mode) {
    switch (mode) {
        case ColorMode::Grayscale: return "grayscale";
        case ColorMode::WhiteHot:  return "white-hot";
        case ColorMode::BlackHot:  return "black-hot";
        case ColorMode::Inferno:   return "inferno";
    }
    return "inferno";
}

ColorMode FrameProcessor::parse_color_mode(const std::string& name) {
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "grayscale" || lower == "gray") return ColorMode::Grayscale;
    if (lower == "white-hot" || lower == "whitehot") return ColorMode::WhiteHot;
    if (lower == "black-hot" || lower == "blackhot") return ColorMode::BlackHot;
    return ColorMode::Inferno;
}
