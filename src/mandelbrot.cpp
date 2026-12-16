#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int width = 1600;
constexpr int height = 1200;
constexpr int iterations = 256;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct Bounds {
    float left;
    float right;
    float bottom;
    float top;
};

int escape_time(float real, float imaginary) {
    float x = real;
    float y = imaginary;
    for (int step = 0; step < iterations; ++step) {
        const float xx = x * x;
        const float yy = y * y;
        if (xx + yy > 4.0f) return step;
        y = imaginary + (2.0f * x) * y;
        x = real + (xx - yy);
    }
    return iterations;
}

void render_rows(const Bounds& bounds, int first, int end, int stride,
                 std::vector<std::uint16_t>& pixels) {
    const float dx = (bounds.right - bounds.left) / width;
    const float dy = (bounds.top - bounds.bottom) / height;
    for (int row = first; row < end; row += stride) {
        const float imaginary = bounds.bottom + row * dy;
        for (int column = 0; column < width; ++column) {
            const float real = bounds.left + column * dx;
            pixels[row * width + column] = escape_time(real, imaginary);
        }
    }
}

double render(const Bounds& bounds, int threads, bool cyclic,
              std::vector<std::uint16_t>& pixels, std::vector<double>& worker_ms) {
    auto worker = [&](int id) {
        const auto start = Clock::now();
        const int first = cyclic ? id : id * height / threads;
        const int end = cyclic ? height : (id + 1) * height / threads;
        const int stride = cyclic ? threads : 1;
        render_rows(bounds, first, end, stride, pixels);
        worker_ms[id] = Milliseconds(Clock::now() - start).count();
    };

    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    const auto start = Clock::now();
    try {
        for (int id = 1; id < threads; ++id) {
            workers.emplace_back(worker, id);
        }
    } catch (...) {
        for (auto& thread : workers) thread.join();
        throw;
    }
    worker(0);
    for (auto& thread : workers) thread.join();
    return Milliseconds(Clock::now() - start).count();
}

void write_pgm(const std::string& path, const std::vector<std::uint16_t>& pixels) {
    std::ofstream output(path, std::ios::binary);
    output << "P5\n" << width << ' ' << height << '\n' << iterations << '\n';
    std::vector<unsigned char> bytes;
    bytes.reserve(pixels.size() * 2);
    for (const auto pixel : pixels) {
        bytes.push_back(static_cast<unsigned char>(pixel >> 8));
        bytes.push_back(static_cast<unsigned char>(pixel & 255));
    }
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    output.close();
    if (!output) throw std::runtime_error("Не удалось записать изображение");
}

int parse_int(const char* text) {
    std::size_t count = 0;
    const int value = std::stoi(text, &count);
    if (text[count] != '\0') throw std::invalid_argument("Ожидалось целое число");
    return value;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "mandelbrot VIEW serial|blocks|cyclic THREADS REPEATS IMAGE.pgm\n";
        return 1;
    }
    try {
        const int view = parse_int(argv[1]);
        const std::string mode = argv[2];
        const int threads = parse_int(argv[3]);
        const int repeats = parse_int(argv[4]);
        if ((view != 1 && view != 2) || threads < 1 || threads > height || repeats < 1
            || (mode != "serial" && mode != "blocks" && mode != "cyclic")
            || (mode == "serial" && threads != 1)) {
            throw std::invalid_argument("Некорректная конфигурация");
        }
        Bounds bounds{-2.0f, 1.0f, -1.0f, 1.0f};
        if (view == 2) {
            constexpr float scale = 0.015f;
            bounds = {bounds.left * scale - 0.986f, bounds.right * scale - 0.986f,
                      bounds.bottom * scale + 0.30f, bounds.top * scale + 0.30f};
        }

        std::vector<std::uint16_t> pixels(width * height);
        std::vector<double> worker_ms(threads);
        render(bounds, threads, mode == "cyclic", pixels, worker_ms);
        std::cout << std::setprecision(9) << "repeat,total_ms,worker,worker_ms\n";
        for (int repeat = 1; repeat <= repeats; ++repeat) {
            const auto time = render(bounds, threads, mode == "cyclic", pixels, worker_ms);
            for (int id = 0; id < threads; ++id) {
                std::cout << repeat << ',' << time << ',' << id << ',' << worker_ms[id] << '\n';
            }
        }
        write_pgm(argv[5], pixels);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
