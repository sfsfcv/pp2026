#define MATMUL_CUDA_NO_MAIN
#include "main_cuda.cu"

#include <cstdint>

namespace {

std::uint64_t fingerprint(const std::vector<double>& values) {
    std::uint64_t hash = 14695981039346656037ull;
    for (double value : values) {
        if (!std::isfinite(value) || value != std::trunc(value)
            || value < std::numeric_limits<std::int32_t>::min()
            || value > std::numeric_limits<std::int32_t>::max()) {
            throw std::runtime_error("Ожидалось целое число в диапазоне int32");
        }
        const auto word = static_cast<std::uint32_t>(static_cast<std::int32_t>(value));
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (word >> shift) & 255u;
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    try {
        const int n = positive_int(argv[1]);
        const int repeats = positive_int(argv[2]);
        const std::size_t count = static_cast<std::size_t>(n) * n;
        std::vector<double> a(count), b(count);
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                const auto index = static_cast<std::size_t>(row) * n + col;
                a[index] = (11 * row + 13 * col + (row ^ col) % 23) % 17 - 8;
                b[index] = (7 * row + 11 * col + (row ^ col) % 19) % 19 - 9;
            }
        }

        int device = 0;
        int driver = 0;
        int runtime = 0;
        cudaDeviceProp properties{};
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
        check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        for (int block : {8, 16, 32}) {
            const auto run = run_cuda(a, b, n, block, repeats);
            std::cout << n << ',' << block << ',' << run.grid_side << ',' << run.gpu << ','
                      << properties.major << '.' << properties.minor << ',' << driver << ','
                      << runtime << ',' << run.transfer_ms << ',' << std::hex
                      << fingerprint(run.matrix) << std::dec << ',';
            const char* separator = "";
            for (const float ms : run.timings_ms) {
                std::cout << separator << ms;
                separator = " ";
            }
            std::cout << std::endl;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
