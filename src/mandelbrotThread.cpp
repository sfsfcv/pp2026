#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

int escape_time(float real, float imaginary, int limit) {
    float x = real;
    float y = imaginary;
    for (int step = 0; step < limit; ++step) {
        const float xx = x * x;
        const float yy = y * y;
        if (xx + yy > 4.0f) return step;
        y = imaginary + (2.0f * x) * y;
        x = real + (xx - yy);
    }
    return limit;
}

#if defined(__GNUC__) || defined(__clang__)
using Float4 = float __attribute__((vector_size(16)));
using Int4 = int __attribute__((vector_size(16)));

Int4 escape_four(Float4 real, float imaginary, int limit) {
    const Float4 imag = {imaginary, imaginary, imaginary, imaginary};
    Float4 x = real;
    Float4 y = imag;
    Int4 active = {-1, -1, -1, -1};
    Int4 counts{};
    for (int step = 0; step < limit; ++step) {
        const Float4 xx = x * x;
        const Float4 yy = y * y;
        active &= (xx + yy <= 4.0f);
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (vmaxvq_u32(vreinterpretq_u32_s32(active)) == 0) break;
#else
        if ((active[0] | active[1] | active[2] | active[3]) == 0) break;
#endif
        counts -= active;
        y = imag + (2.0f * x) * y;
        x = real + (xx - yy);
    }
    return counts;
}
#endif

void render_rows(float x0, float y0, float dx, float dy, int width, int limit,
                 int first, int end, int stride, bool use_simd, int* pixels) {
    for (int row = first; row < end; row += stride) {
        const float imaginary = y0 + row * dy;
        int* output = pixels + static_cast<std::size_t>(row) * width;
        int column = 0;
#if defined(__GNUC__) || defined(__clang__)
        if (use_simd) {
            for (; column <= width - 4; column += 4) {
                const Float4 real = {x0 + column * dx, x0 + (column + 1) * dx,
                                     x0 + (column + 2) * dx, x0 + (column + 3) * dx};
                const Int4 counts = escape_four(real, imaginary, limit);
                for (int lane = 0; lane < 4; ++lane) output[column + lane] = counts[lane];
            }
        }
#else
        (void)use_simd;
#endif
        for (; column < width; ++column) {
            output[column] = escape_time(x0 + column * dx, imaginary, limit);
        }
    }
}

}  // namespace

double renderMandelbrot(int threads, float x0, float y0, float x1, float y1, int width,
                        int height, int limit, bool cyclic, bool use_simd, int* pixels,
                        double* worker_ms) {
    const float dx = (x1 - x0) / width;
    const float dy = (y1 - y0) / height;
    auto workerThreadStart = [&](int id) {
        const auto start = Clock::now();
        const int first = cyclic ? id : static_cast<long long>(id) * height / threads;
        const int end = cyclic ? height : static_cast<long long>(id + 1) * height / threads;
        const int stride = cyclic ? threads : 1;
        render_rows(x0, y0, dx, dy, width, limit, first, end, stride, use_simd, pixels);
        if (worker_ms) worker_ms[id] = Milliseconds(Clock::now() - start).count();
    };

    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    const auto start = Clock::now();
    try {
        for (int id = 1; id < threads; ++id) workers.emplace_back(workerThreadStart, id);
    } catch (...) {
        for (auto& thread : workers) thread.join();
        throw;
    }
    workerThreadStart(0);
    for (auto& thread : workers) thread.join();
    return Milliseconds(Clock::now() - start).count();
}

// Entry point for the original Stanford CS149 driver.
void mandelbrotThread(int threads, float x0, float y0, float x1, float y1,
                      int width, int height, int limit, int* output) {
    renderMandelbrot(threads, x0, y0, x1, y1, width, height, limit, true, true, output, nullptr);
}
