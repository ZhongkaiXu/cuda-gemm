#include "gemm/host_utils.hpp"
#include "gemm/kernels.cuh"

#include <cublas_v2.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define CUBLAS_CHECK(expr)                                                   \
  do {                                                                       \
    cublasStatus_t _status = (expr);                                         \
    if (_status != CUBLAS_STATUS_SUCCESS) {                                  \
      throw std::runtime_error(std::string("cuBLAS error code ") +           \
                               std::to_string(static_cast<int>(_status)) +    \
                               " at " + __FILE__ + ":" +                    \
                               std::to_string(__LINE__));                    \
    }                                                                        \
  } while (0)

namespace {

struct Options {
  gemm::GemmProblem problem;
  std::string kernel = "all";
  int warmup = 5;
  int iters = 20;
  bool verify = true;
  bool list = false;
};

void print_usage(const char* argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n\n"
      << "Options:\n"
      << "  --m <int>             Rows of A and C (default: 1024)\n"
      << "  --n <int>             Columns of B and C (default: 1024)\n"
      << "  --k <int>             Columns of A / rows of B (default: 1024)\n"
      << "  --kernel <name|all>   Custom kernel to run (default: all)\n"
      << "  --warmup <int>        Warmup iterations (default: 5)\n"
      << "  --iters <int>         Timed iterations (default: 20)\n"
      << "  --no-verify           Skip correctness check\n"
      << "  --list                List custom kernels\n";
}

int parse_int_arg(int argc, char** argv, int& i) {
  if (i + 1 >= argc) {
    throw std::invalid_argument(std::string("Missing value for ") + argv[i]);
  }
  return std::stoi(argv[++i]);
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--m") {
      options.problem.m = parse_int_arg(argc, argv, i);
    } else if (arg == "--n") {
      options.problem.n = parse_int_arg(argc, argv, i);
    } else if (arg == "--k") {
      options.problem.k = parse_int_arg(argc, argv, i);
    } else if (arg == "--kernel") {
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for --kernel");
      }
      options.kernel = argv[++i];
    } else if (arg == "--warmup") {
      options.warmup = parse_int_arg(argc, argv, i);
    } else if (arg == "--iters") {
      options.iters = parse_int_arg(argc, argv, i);
    } else if (arg == "--no-verify") {
      options.verify = false;
    } else if (arg == "--list") {
      options.list = true;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + arg);
    }
  }
  return options;
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    CUDA_CHECK(cudaMalloc(&ptr_, count_ * sizeof(float)));
  }

  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  float* get() { return ptr_; }
  const float* get() const { return ptr_; }

  void copy_from_host(const std::vector<float>& host) {
    if (host.size() != count_) {
      throw std::invalid_argument("Host vector size does not match buffer");
    }
    CUDA_CHECK(cudaMemcpy(ptr_, host.data(), count_ * sizeof(float),
                          cudaMemcpyHostToDevice));
  }

  std::vector<float> copy_to_host() const {
    std::vector<float> host(count_);
    CUDA_CHECK(cudaMemcpy(host.data(), ptr_, count_ * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  float* ptr_ = nullptr;
  std::size_t count_ = 0;
};

float time_cuda_function(const std::function<void()>& fn, int warmup, int iters) {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float milliseconds = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return milliseconds / static_cast<float>(iters);
}

void run_cublas(const gemm::GemmProblem& problem,
                const DeviceBuffer& a,
                const DeviceBuffer& b,
                DeviceBuffer& c,
                cublasHandle_t handle) {
  // Matrices are stored row-major. cuBLAS is column-major, so compute
  // C^T = B^T * A^T with dimensions N x M.
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                           problem.n, problem.m, problem.k,
                           &problem.alpha,
                           b.get(), problem.n,
                           a.get(), problem.k,
                           &problem.beta,
                           c.get(), problem.n));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    if (options.list) {
      gemm::print_registered_kernels();
      return 0;
    }

    if (options.problem.m <= 0 || options.problem.n <= 0 ||
        options.problem.k <= 0 || options.warmup < 0 || options.iters <= 0) {
      throw std::invalid_argument("Invalid dimensions or iteration counts");
    }

    const auto a_host = gemm::make_random_vector(
        static_cast<std::size_t>(options.problem.m) * options.problem.k, 123);
    const auto b_host = gemm::make_random_vector(
        static_cast<std::size_t>(options.problem.k) * options.problem.n, 456);
    const auto c_initial = gemm::make_random_vector(
        static_cast<std::size_t>(options.problem.m) * options.problem.n, 789);

    DeviceBuffer a_dev(a_host.size());
    DeviceBuffer b_dev(b_host.size());
    DeviceBuffer c_dev(c_initial.size());
    a_dev.copy_from_host(a_host);
    b_dev.copy_from_host(b_host);

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));

    std::vector<float> reference;
    if (options.verify) {
      c_dev.copy_from_host(c_initial);
      run_cublas(options.problem, a_dev, b_dev, c_dev, handle);
      CUDA_CHECK(cudaDeviceSynchronize());
      reference = c_dev.copy_to_host();
    }

    std::vector<gemm::KernelInfo> kernels;
    if (options.kernel == "all") {
      kernels = gemm::registered_kernels();
    } else {
      const gemm::KernelInfo* kernel = gemm::find_kernel(options.kernel);
      if (kernel == nullptr) {
        throw std::invalid_argument("Unknown kernel: " + options.kernel);
      }
      kernels.push_back(*kernel);
    }

    std::cout << "backend,kernel,m,n,k,avg_ms,gflops,max_abs_err,max_rel_err\n";

    c_dev.copy_from_host(c_initial);
    const float cublas_ms = time_cuda_function(
        [&] {
          run_cublas(options.problem, a_dev, b_dev, c_dev, handle);
        },
        options.warmup, options.iters);
    std::cout << "cublas,cublasSgemm," << options.problem.m << ","
              << options.problem.n << "," << options.problem.k << ","
              << cublas_ms << "," << gemm::gemm_gflops(options.problem, cublas_ms)
              << ",0,0\n";

    for (const gemm::KernelInfo& kernel : kernels) {
      c_dev.copy_from_host(c_initial);
      const float ms = time_cuda_function(
          [&] {
            kernel.launch(options.problem, a_dev.get(), b_dev.get(), c_dev.get(),
                          nullptr);
          },
          options.warmup, options.iters);

      double abs_err = 0.0;
      double rel_err = 0.0;
      if (options.verify) {
        c_dev.copy_from_host(c_initial);
        kernel.launch(options.problem, a_dev.get(), b_dev.get(), c_dev.get(),
                      nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto actual = c_dev.copy_to_host();
        abs_err = gemm::max_abs_error(actual, reference);
        rel_err = gemm::max_relative_error(actual, reference);
      }

      std::cout << "custom," << kernel.name << "," << options.problem.m << ","
                << options.problem.n << "," << options.problem.k << "," << ms
                << "," << gemm::gemm_gflops(options.problem, ms) << ","
                << abs_err << "," << rel_err << "\n";
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
