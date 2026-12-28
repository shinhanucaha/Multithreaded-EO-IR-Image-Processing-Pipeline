#include "FrameProcessor.hpp"
#include "WorkerPool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace {

namespace fs = std::filesystem;

struct Options {
    std::string video_path;
    std::string mode = "bench";        // sequential|seq|parallel|par|bench
    std::size_t workers = 4;           // 1..4
    std::size_t queue_size = 8;
    ColorMode palette = ColorMode::Inferno;
    bool edges = true;
    bool display = false;
    int warmup_frames = 10;
    int runs = 3;
    int max_frames = 0;                // 0 = all decoded frames
    std::string csv_path = "results/benchmark_results.csv";
};

struct RunMetrics {
    std::string video_name;
    std::string resolution;
    std::string mode;
    std::size_t workers = 1;
    int run_index = 1;
    std::size_t frames = 0;
    std::size_t dropped = 0;
    std::size_t queue_capacity = 0;
    std::size_t max_queue_occupancy = 0;
    double elapsed_ms = 0.0;
    double fps = 0.0;
    double proc_p50_ms = 0.0;
    double proc_p95_ms = 0.0;
    double e2e_p50_ms = 0.0;
    double e2e_p95_ms = 0.0;
};

double percentile(std::vector<double> values, double q) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    double pos = q * static_cast<double>(values.size() - 1);
    std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    std::size_t hi = std::min(lo + 1, values.size() - 1);
    double frac = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

void print_usage(const char* prog) {
    std::cout << "Usage:\n"
              << "  " << prog << " --input <video.mp4|video.avi> [options]\n\n"
              << "Options:\n"
              << "  --input, --video <path>       Input video file (MP4/AVI)\n"
              << "  --mode sequential|parallel|bench  (aliases: seq, par; default: bench)\n"
              << "  --workers, --threads 1..4     Worker threads for parallel mode (default: 4)\n"
              << "  --queue-size <N>              Bounded queue capacity (default: 8)\n"
              << "  --max-frames <N>              Optional cap on frames to benchmark (0 = all)\n"
              << "  --palette grayscale|white-hot|black-hot|inferno  (default: inferno)\n"
              << "  --no-edges                    Disable Sobel edge enhancement\n"
              << "  --display                     Show original & processed frames in OpenCV window\n"
              << "  --warmup <N>                  Warm-up frames before benchmark (default: 10)\n"
              << "  --runs <R>                    Repetitions per config in bench mode (default: 3)\n"
              << "  --csv <path>                  Output CSV path (default: results/benchmark_results.csv)\n";
}

bool parse_args(int argc, char* argv[], Options& opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? argv[++i] : "";
        };

        if (arg == "--input" || arg == "--video") {
            opts.video_path = next();
        } else if (arg == "--mode") {
            opts.mode = next();
        } else if (arg == "--workers" || arg == "--threads") {
            opts.workers = std::clamp<std::size_t>(static_cast<std::size_t>(std::stoul(next())), 1, 4);
        } else if (arg == "--queue-size") {
            opts.queue_size = std::max<std::size_t>(1, static_cast<std::size_t>(std::stoul(next())));
        } else if (arg == "--max-frames") {
            opts.max_frames = std::max(0, std::stoi(next()));
        } else if (arg == "--palette") {
            opts.palette = FrameProcessor::parse_color_mode(next());
        } else if (arg == "--no-edges") {
            opts.edges = false;
        } else if (arg == "--display") {
            opts.display = true;
        } else if (arg == "--warmup") {
            opts.warmup_frames = std::max(0, std::stoi(next()));
        } else if (arg == "--runs") {
            opts.runs = std::max(1, std::stoi(next()));
        } else if (arg == "--csv") {
            opts.csv_path = next();
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

std::vector<cv::Mat> load_video_frames(const std::string& path, int max_frames) {
    cv::VideoCapture cap(path);
    if (!cap.isOpened()) {
        std::cerr << "Error: could not open video file: " << path << "\n";
        return {};
    }

    const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double src_fps = cap.get(cv::CAP_PROP_FPS);
    const double reported_frames = cap.get(cv::CAP_PROP_FRAME_COUNT);

    std::vector<cv::Mat> frames;
    cv::Mat frame;
    while (cap.read(frame)) {
        frames.push_back(frame.clone());
        if (max_frames > 0 && static_cast<int>(frames.size()) >= max_frames) {
            break;
        }
    }

    if (frames.empty()) {
        std::cerr << "Error: video opened but no frames could be decoded: " << path << "\n";
        return {};
    }

    std::cout << "Video: " << path << "\n"
              << "  Resolution:      " << width << "x" << height << "\n"
              << "  Source FPS:      " << std::fixed << std::setprecision(2) << src_fps << "\n"
              << "  Reported frames: " << static_cast<long long>(reported_frames) << "\n"
              << "  Decoded frames:  " << frames.size() << "\n"
              << "  Channels/type:   " << frames.front().channels() << " (cv type " << frames.front().type() << ")\n";
    return frames;
}

RunMetrics run_sequential(const std::string& video_name,
                          const std::string& resolution,
                          const std::vector<cv::Mat>& frames,
                          const FrameProcessor& processor,
                          int warmup_frames,
                          int run_index) {
    for (int i = 0; i < warmup_frames && i < static_cast<int>(frames.size()); ++i) {
        cv::Mat tmp = processor.process(frames[static_cast<std::size_t>(i)]);
        (void)tmp;
    }

    std::vector<double> proc_lat;
    proc_lat.reserve(frames.size());

    const auto start = std::chrono::steady_clock::now();
    for (const cv::Mat& f : frames) {
        const auto t0 = std::chrono::steady_clock::now();
        cv::Mat out = processor.process(f);
        const auto t1 = std::chrono::steady_clock::now();
        (void)out;
        proc_lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    const auto end = std::chrono::steady_clock::now();

    RunMetrics m;
    m.video_name = video_name;
    m.resolution = resolution;
    m.mode = "sequential";
    m.workers = 1;
    m.run_index = run_index;
    m.frames = frames.size();
    m.dropped = 0;
    m.queue_capacity = 0;
    m.max_queue_occupancy = 0;
    m.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    m.fps = m.elapsed_ms > 0.0 ? (static_cast<double>(m.frames) / (m.elapsed_ms / 1000.0)) : 0.0;
    m.proc_p50_ms = percentile(proc_lat, 0.50);
    m.proc_p95_ms = percentile(proc_lat, 0.95);
    m.e2e_p50_ms = m.proc_p50_ms;
    m.e2e_p95_ms = m.proc_p95_ms;
    return m;
}

RunMetrics run_parallel(const std::string& video_name,
                        const std::string& resolution,
                        const std::vector<cv::Mat>& frames,
                        const FrameProcessor& processor,
                        std::size_t workers,
                        std::size_t queue_size,
                        int warmup_frames,
                        int run_index) {
    if (warmup_frames > 0 && !frames.empty()) {
        WorkerPool warmup_pool(workers, queue_size, processor, nullptr);
        warmup_pool.start();
        for (int i = 0; i < warmup_frames && i < static_cast<int>(frames.size()); ++i) {
            warmup_pool.submit({static_cast<std::size_t>(i), frames[static_cast<std::size_t>(i)], {}});
        }
        warmup_pool.stop();
    }

    std::mutex lat_mutex;
    std::vector<double> proc_lat;
    std::vector<double> e2e_lat;
    proc_lat.reserve(frames.size());
    e2e_lat.reserve(frames.size());

    WorkerPool pool(workers, queue_size, processor, [&](ProcessedFrame pf) {
        std::lock_guard<std::mutex> lock(lat_mutex);
        proc_lat.push_back(pf.process_ms);
        e2e_lat.push_back(pf.end_to_end_ms);
    });

    std::size_t submitted = 0;
    const auto start = std::chrono::steady_clock::now();
    pool.start();
    for (std::size_t i = 0; i < frames.size(); ++i) {
        if (pool.submit({i, frames[i], {}})) {
            ++submitted;
        }
    }
    pool.stop();
    const auto end = std::chrono::steady_clock::now();

    RunMetrics m;
    m.video_name = video_name;
    m.resolution = resolution;
    m.mode = "parallel";
    m.workers = pool.thread_count();
    m.run_index = run_index;
    m.frames = proc_lat.size();
    m.dropped = (submitted > m.frames) ? (submitted - m.frames) : 0;
    m.queue_capacity = pool.queue_capacity();
    m.max_queue_occupancy = pool.max_queue_occupancy();
    m.elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    m.fps = m.elapsed_ms > 0.0 ? (static_cast<double>(m.frames) / (m.elapsed_ms / 1000.0)) : 0.0;
    m.proc_p50_ms = percentile(proc_lat, 0.50);
    m.proc_p95_ms = percentile(proc_lat, 0.95);
    m.e2e_p50_ms = percentile(e2e_lat, 0.50);
    m.e2e_p95_ms = percentile(e2e_lat, 0.95);
    return m;
}

RunMetrics average_runs(const std::vector<RunMetrics>& runs) {
    RunMetrics avg = runs.front();
    avg.run_index = 0;
    avg.elapsed_ms = 0.0;
    avg.fps = 0.0;
    avg.proc_p50_ms = 0.0;
    avg.proc_p95_ms = 0.0;
    avg.e2e_p50_ms = 0.0;
    avg.e2e_p95_ms = 0.0;
    avg.max_queue_occupancy = 0;
    avg.dropped = 0;

    for (const auto& r : runs) {
        avg.elapsed_ms += r.elapsed_ms;
        avg.fps += r.fps;
        avg.proc_p50_ms += r.proc_p50_ms;
        avg.proc_p95_ms += r.proc_p95_ms;
        avg.e2e_p50_ms += r.e2e_p50_ms;
        avg.e2e_p95_ms += r.e2e_p95_ms;
        avg.max_queue_occupancy = std::max(avg.max_queue_occupancy, r.max_queue_occupancy);
        avg.dropped += r.dropped;
    }
    const double n = static_cast<double>(runs.size());
    avg.elapsed_ms /= n;
    avg.fps /= n;
    avg.proc_p50_ms /= n;
    avg.proc_p95_ms /= n;
    avg.e2e_p50_ms /= n;
    avg.e2e_p95_ms /= n;
    return avg;
}

void append_csv(const std::string& csv_path, const std::vector<RunMetrics>& rows) {
    fs::path p(csv_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    const bool write_header = !fs::exists(p) || fs::file_size(p) == 0;
    std::ofstream out(csv_path, std::ios::app);
    if (!out.is_open()) {
        std::cerr << "Warning: could not open CSV for writing: " << csv_path << "\n";
        return;
    }
    if (write_header) {
        out << "video,resolution,mode,workers,run,frames,dropped,queue_cap,max_queue_occ,"
               "elapsed_ms,fps,proc_p50_ms,proc_p95_ms,e2e_p50_ms,e2e_p95_ms\n";
    }
    out << std::fixed << std::setprecision(3);
    for (const auto& r : rows) {
        out << r.video_name << "," << r.resolution << "," << r.mode << "," << r.workers << ","
            << r.run_index << "," << r.frames << "," << r.dropped << "," << r.queue_capacity << ","
            << r.max_queue_occupancy << "," << r.elapsed_ms << "," << r.fps << ","
            << r.proc_p50_ms << "," << r.proc_p95_ms << "," << r.e2e_p50_ms << "," << r.e2e_p95_ms << "\n";
    }
}

void print_header() {
    std::cout << "| Mode       | Workers | Frames | Dropped | Q Max/Cap | Total (ms) |   FPS   | Proc p50 | Proc p95 | E2E p50  | E2E p95  | Speedup |\n";
    std::cout << "|------------|--------:|-------:|--------:|----------:|-----------:|--------:|---------:|---------:|---------:|---------:|--------:|\n";
}

void print_row(const RunMetrics& m, double speedup) {
    std::string q_info = m.queue_capacity > 0
                             ? (std::to_string(m.max_queue_occupancy) + "/" + std::to_string(m.queue_capacity))
                             : "N/A";
    std::cout << "| " << std::setw(10) << std::left << m.mode
              << " | " << std::setw(7) << std::right << m.workers
              << " | " << std::setw(6) << m.frames
              << " | " << std::setw(7) << m.dropped
              << " | " << std::setw(9) << q_info
              << " | " << std::setw(10) << std::fixed << std::setprecision(2) << m.elapsed_ms
              << " | " << std::setw(7) << m.fps
              << " | " << std::setw(8) << m.proc_p50_ms
              << " | " << std::setw(8) << m.proc_p95_ms
              << " | " << std::setw(8) << m.e2e_p50_ms
              << " | " << std::setw(8) << m.e2e_p95_ms
              << " | " << std::setw(6) << speedup << "x |\n";
}

void run_interactive_display(const std::string& path, FrameProcessor& processor) {
    cv::VideoCapture cap(path);
    if (!cap.isOpened()) {
        std::cerr << "Error: could not open video file: " << path << "\n";
        return;
    }

    std::cout << "Controls: [1] Grayscale  [2] White-Hot  [3] Black-Hot  [4] Inferno  "
                 "[e] Toggle Edges  [q/ESC] Quit\n";

    cv::Mat frame;
    while (cap.read(frame)) {
        cv::Mat processed = processor.process(frame);
        cv::Mat processed_bgr;
        if (processed.channels() == 1) {
            cv::cvtColor(processed, processed_bgr, cv::COLOR_GRAY2BGR);
        } else {
            processed_bgr = processed;
        }
        cv::Mat side_by_side;
        cv::hconcat(frame, processed_bgr, side_by_side);
        cv::imshow("EO/IR Pipeline (Original | Processed)", side_by_side);
        int key = cv::waitKey(16) & 0xFF;
        if (key == 'q' || key == 27) break;
        else if (key == '1') processor.set_color_mode(ColorMode::Grayscale);
        else if (key == '2') processor.set_color_mode(ColorMode::WhiteHot);
        else if (key == '3') processor.set_color_mode(ColorMode::BlackHot);
        else if (key == '4') processor.set_color_mode(ColorMode::Inferno);
        else if (key == 'e') processor.set_enable_edges(!processor.enable_edges());
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Options opts;
    if (!parse_args(argc, argv, opts)) {
        return 0;
    }
    if (opts.video_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    FrameProcessor processor(opts.palette, opts.edges);

    if (opts.display) {
        run_interactive_display(opts.video_path, processor);
        return 0;
    }

    std::vector<cv::Mat> frames = load_video_frames(opts.video_path, opts.max_frames);
    if (frames.empty()) {
        return 1;
    }

    const std::string video_name = fs::path(opts.video_path).filename().string();
    const std::string resolution =
        std::to_string(frames.front().cols) + "x" + std::to_string(frames.front().rows);

    // Disable OpenCV's internal thread pool so our benchmark isolates our WorkerPool cleanly.
    cv::setNumThreads(1);

    std::cout << "  Config:          palette=" << FrameProcessor::color_mode_name(opts.palette)
              << ", edges=" << (opts.edges ? "on" : "off")
              << ", queue_cap=" << opts.queue_size
              << ", warmup=" << opts.warmup_frames
              << ", runs=" << opts.runs
              << ", cv_threads=1\n\n";

    std::vector<RunMetrics> all_rows;
    print_header();

    if (opts.mode == "seq" || opts.mode == "sequential") {
        RunMetrics m = run_sequential(video_name, resolution, frames, processor, opts.warmup_frames, 1);
        print_row(m, 1.0);
        all_rows.push_back(m);
    } else if (opts.mode == "par" || opts.mode == "parallel") {
        RunMetrics m = run_parallel(video_name, resolution, frames, processor,
                                    opts.workers, opts.queue_size, opts.warmup_frames, 1);
        print_row(m, 1.0);
        all_rows.push_back(m);
    } else {
        std::vector<RunMetrics> seq_runs;
        for (int r = 1; r <= opts.runs; ++r) {
            RunMetrics m = run_sequential(video_name, resolution, frames, processor, opts.warmup_frames, r);
            seq_runs.push_back(m);
            all_rows.push_back(m);
        }
        RunMetrics base = average_runs(seq_runs);
        print_row(base, 1.0);

        for (std::size_t tc : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
            std::vector<RunMetrics> par_runs;
            for (int r = 1; r <= opts.runs; ++r) {
                RunMetrics m = run_parallel(video_name, resolution, frames, processor,
                                            tc, opts.queue_size, opts.warmup_frames, r);
                par_runs.push_back(m);
                all_rows.push_back(m);
            }
            RunMetrics avg = average_runs(par_runs);
            double speedup = avg.elapsed_ms > 0.0 ? (base.elapsed_ms / avg.elapsed_ms) : 0.0;
            print_row(avg, speedup);
        }
    }

    append_csv(opts.csv_path, all_rows);
    std::cout << "\nSaved per-run results to: " << opts.csv_path << "\n";
    return 0;
}
