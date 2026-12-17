#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceMatrix {
public:
    explicit DeviceMatrix(std::size_t bytes) {
        check(cudaMalloc(&data, bytes), "cudaMalloc");
    }

    ~DeviceMatrix() { cudaFree(data); }
    DeviceMatrix(const DeviceMatrix&) = delete;
    DeviceMatrix& operator=(const DeviceMatrix&) = delete;

    double* data = nullptr;
};

class Event {
public:
    Event() { check(cudaEventCreate(&value), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t value{};
};

template <int Tile>
__global__ void multiply(const double* a, const double* b, double* c, std::size_t n) {
    __shared__ double tile_a[Tile][Tile];
    __shared__ double tile_b[Tile][Tile];

    const unsigned x = threadIdx.x;
    const unsigned y = threadIdx.y;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * Tile + y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * Tile + x;
    double sum = 0.0;

    for (std::size_t start = 0; start < n; start += Tile) {
        tile_a[y][x] = row < n && start + x < n ? a[row * n + start + x] : 0.0;
        tile_b[y][x] = start + y < n && col < n ? b[(start + y) * n + col] : 0.0;
        __syncthreads();
        for (int k = 0; k < Tile; ++k) {
            sum += tile_a[y][k] * tile_b[k][x];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

struct CudaRun {
    std::string gpu;
    unsigned grid_side;
    std::vector<double> matrix;
    std::vector<float> timings_ms;
    double transfer_ms;
};

CudaRun run_cuda(const std::vector<double>& a, const std::vector<double>& b,
                 std::size_t n, int tile, int repeats) {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    const auto blocks = static_cast<unsigned>((n + tile - 1) / tile);
    if (tile * tile > properties.maxThreadsPerBlock
        || tile > properties.maxThreadsDim[0] || tile > properties.maxThreadsDim[1]
        || 2 * tile * tile * sizeof(double) > properties.sharedMemPerBlock
        || blocks > static_cast<unsigned>(properties.maxGridSize[0])
        || blocks > static_cast<unsigned>(properties.maxGridSize[1])) {
        throw std::runtime_error("Конфигурация сетки превышает ограничения GPU");
    }
    const dim3 grid(blocks, blocks);
    const dim3 block(tile, tile);

    const std::size_t count = n * n;
    const std::size_t bytes = count * sizeof(double);
    std::vector<double> c(count);
    DeviceMatrix device_a(bytes), device_b(bytes), device_c(bytes);
    const auto transfer_in_start = std::chrono::steady_clock::now();
    check(cudaMemcpy(device_a.data, a.data(), bytes, cudaMemcpyHostToDevice), "copy A");
    check(cudaMemcpy(device_b.data, b.data(), bytes, cudaMemcpyHostToDevice), "copy B");
    check(cudaDeviceSynchronize(), "synchronize input transfers");
    const auto transfer_in_end = std::chrono::steady_clock::now();

    auto launch = [&] {
        switch (tile) {
            case 8: multiply<8><<<grid, block>>>(device_a.data, device_b.data, device_c.data, n); break;
            case 16: multiply<16><<<grid, block>>>(device_a.data, device_b.data, device_c.data, n); break;
            case 32: multiply<32><<<grid, block>>>(device_a.data, device_b.data, device_c.data, n); break;
        }
        check(cudaGetLastError(), "launch");
    };
    launch();
    check(cudaDeviceSynchronize(), "warm-up");

    Event start, end;
    std::vector<float> timings;
    timings.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        check(cudaEventRecord(start.value), "record start");
        launch();
        check(cudaEventRecord(end.value), "record end");
        check(cudaEventSynchronize(end.value), "synchronize end");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start.value, end.value), "measure kernel");
        timings.push_back(ms);
    }

    const auto transfer_out_start = std::chrono::steady_clock::now();
    check(cudaMemcpy(c.data(), device_c.data, bytes, cudaMemcpyDeviceToHost), "copy C");
    const auto transfer_out_end = std::chrono::steady_clock::now();
    const double transfer_ms = std::chrono::duration<double, std::milli>(
        (transfer_in_end - transfer_in_start) + (transfer_out_end - transfer_out_start)).count();

    return {properties.name, blocks, std::move(c), std::move(timings), transfer_ms};
}

int positive_int(const char* text) {
    std::size_t parsed = 0;
    const int value = std::stoi(text, &parsed);
    if (text[parsed] != '\0' || value < 1) {
        throw std::runtime_error("Ожидалось положительное целое число");
    }
    return value;
}

std::vector<double> read_matrix(std::istream& input, std::size_t count) {
    std::vector<double> result(count);
    for (double& value : result) {
        if (!(input >> value) || !std::isfinite(value)) {
            throw std::runtime_error("Некорректные данные матрицы");
        }
    }
    return result;
}

}  // namespace

#ifndef MATMUL_CUDA_NO_MAIN
int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "Использование: matmul_cuda INPUT OUTPUT [BLOCK=16] [REPEATS=1]\n";
        return 1;
    }
    try {
        const int tile = argc >= 4 ? positive_int(argv[3]) : 16;
        const int repeats = argc >= 5 ? positive_int(argv[4]) : 1;
        if (tile != 8 && tile != 16 && tile != 32) {
            throw std::runtime_error("Размер блока должен быть 8, 16 или 32");
        }

        std::ifstream input(argv[1]);
        int dimension = 0;
        if (!(input >> dimension) || dimension <= 0) {
            throw std::runtime_error("Не удалось прочитать размер матрицы");
        }
        const auto n = static_cast<std::size_t>(dimension);
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(double) / n) {
            throw std::runtime_error("Слишком большой размер матрицы");
        }
        const std::size_t count = n * n;
        const auto a = read_matrix(input, count);
        const auto b = read_matrix(input, count);
        const auto run = run_cuda(a, b, n, tile, repeats);

        std::ofstream output(argv[2]);
        output << n << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t col = 0; col < n; ++col) {
                if (col > 0) output << ' ';
                output << run.matrix[row * n + col];
            }
            output << '\n';
        }
        output << "strategy cuda\n"
               << "gpu " << run.gpu << '\n'
               << "block " << tile << '\n'
               << "grid " << run.grid_side << '\n'
               << "transfer_ms " << run.transfer_ms << '\n'
               << "kernel_ms";
        for (float ms : run.timings_ms) output << ' ' << ms;
        output << '\n';
        output.close();
        if (!output) throw std::runtime_error("Не удалось записать результат");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
#endif
