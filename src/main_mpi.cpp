#include <mpi.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) std::cerr << "Использование: mpirun -np P ./matmul_mpi <input_file> [output_dir]\n";
        MPI_Finalize();
        return 1;
    }
    std::string outDir = (argc >= 3) ? argv[2] : "data";

    int N = 0;
    std::vector<double> A, B;
    if (rank == 0) {
        std::ifstream in(argv[1]);
        if (!in) {
            std::cerr << "Не могу открыть файл: " << argv[1] << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        in >> N;
        A.resize((size_t)N * N);
        B.resize((size_t)N * N);
        for (size_t i = 0; i < A.size(); ++i) in >> A[i];
        for (size_t i = 0; i < B.size(); ++i) in >> B[i];
    }
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) B.resize((size_t)N * N);

    // Разбиение строк матрицы A между процессами
    std::vector<int> rows(size), sendcounts(size), displs(size);
    int base = N / size, rem = N % size, offset = 0;
    for (int r = 0; r < size; ++r) {
        rows[r] = base + (r < rem ? 1 : 0);
        sendcounts[r] = rows[r] * N;
        displs[r] = offset * N;
        offset += rows[r];
    }
    int myRows = rows[rank];
    std::vector<double> localA((size_t)myRows * N);
    std::vector<double> localC((size_t)myRows * N, 0.0);
    std::vector<double> C;
    if (rank == 0) C.resize((size_t)N * N);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    MPI_Bcast(B.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
                 localA.data(), myRows * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double c0 = MPI_Wtime();
    for (int i = 0; i < myRows; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int k = 0; k < N; ++k) {
                sum += localA[(size_t)i * N + k] * B[(size_t)k * N + j];
            }
            localC[(size_t)i * N + j] = sum;
        }
    }
    double c1 = MPI_Wtime();

    MPI_Gatherv(localC.data(), myRows * N, MPI_DOUBLE,
                C.data(), sendcounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    double localTotal = t1 - t0, localCompute = c1 - c0;
    double maxTotal = 0.0, maxCompute = 0.0;
    MPI_Reduce(&localTotal, &maxTotal, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localCompute, &maxCompute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::string path = outDir + "/output_" + std::to_string(N) + "_parallel_mpi_p" + std::to_string(size) + ".txt";
        std::ofstream out(path.c_str());
        out << N << "\n";
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) out << C[(size_t)i * N + j] << " ";
            out << "\n";
        }
        out << "strategy parallel_mpi\n";
        out << "processes " << size << "\n";
        out << "compute_seconds " << maxCompute << "\n";
        out << "time_seconds " << maxTotal << "\n";

        std::cout << "N=" << N << " strategy=parallel_mpi processes=" << size
                  << " time=" << maxTotal << "s compute=" << maxCompute << "s\n";
    }

    MPI_Finalize();
    return 0;
}
