#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

double renderMandelbrot(int threads, float x0, float y0, float x1, float y1, int width,
                        int height, int limit, bool cyclic, bool use_simd, int* pixels,
                        double* worker_ms);

#ifdef MANDELBROT_STANFORD_REFERENCE
void mandelbrotSerial(float x0, float y0, float x1, float y1, int width, int height,
                      int first, int rows, int limit, int* output);
#endif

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

double render(const Bounds& bounds, int threads, const std::string& mode,
              std::vector<int>& pixels, std::vector<double>& worker_ms) {
#ifdef MANDELBROT_STANFORD_REFERENCE
    if (mode == "serial") {
        const auto start = Clock::now();
        mandelbrotSerial(bounds.left, bounds.bottom, bounds.right, bounds.top, width, height,
                         0, height, iterations, pixels.data());
        worker_ms[0] = Milliseconds(Clock::now() - start).count();
        return worker_ms[0];
    }
#endif
    return renderMandelbrot(threads, bounds.left, bounds.bottom, bounds.right, bounds.top, width,
                            height, iterations, mode == "cyclic" || mode == "simd", mode == "simd",
                            pixels.data(), worker_ms.data());
}

void write_pgm(const std::string& path, const std::vector<int>& pixels) {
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
        std::cerr << "mandelbrot VIEW serial|blocks|cyclic|simd THREADS REPEATS IMAGE.pgm\n";
        return 1;
    }
    try {
        const int view = parse_int(argv[1]);
        const std::string mode = argv[2];
        const int threads = parse_int(argv[3]);
        const int repeats = parse_int(argv[4]);
        if ((view != 1 && view != 2) || threads < 1 || threads > height || repeats < 1
            || (mode != "serial" && mode != "blocks" && mode != "cyclic" && mode != "simd")
            || (mode == "serial" && threads != 1)) {
            throw std::invalid_argument("Некорректная конфигурация");
        }
        Bounds bounds{-2.0f, 1.0f, -1.0f, 1.0f};
        if (view == 2) {
            constexpr float scale = 0.015f;
            bounds = {bounds.left * scale - 0.986f, bounds.right * scale - 0.986f,
                      bounds.bottom * scale + 0.30f, bounds.top * scale + 0.30f};
        }

        std::vector<int> pixels(width * height);
        std::vector<double> worker_ms(threads);
        render(bounds, threads, mode, pixels, worker_ms);
        std::cout << std::setprecision(9) << "repeat,total_ms,worker,worker_ms\n";
        for (int repeat = 1; repeat <= repeats; ++repeat) {
            const auto time = render(bounds, threads, mode, pixels, worker_ms);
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
