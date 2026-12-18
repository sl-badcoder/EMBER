#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    if (argc != 3)
        return EXIT_FAILURE;

    // Close the race where the runner exits before the signal is installed.
    const long parent = std::strtol(argv[2], nullptr, 10);
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) == -1) {
        std::perror("prctl(PR_SET_PDEATHSIG)");
        return EXIT_FAILURE;
    }
    if (getppid() != parent)
        return EXIT_FAILURE;

    constexpr size_t bytes_per_mib = 1024 * 1024;
    char *end = nullptr;
    errno = 0;
    const unsigned long long mib = std::strtoull(argv[1], &end, 10);
    if (errno || *end || !mib || mib > std::numeric_limits<size_t>::max() / bytes_per_mib) {
        std::fprintf(stderr, "Invalid GPU reservation in MiB: %s\n", argv[1]);
        return EXIT_FAILURE;
    }

    void *allocation = nullptr;
    const cudaError_t result = cudaMalloc(&allocation, mib * bytes_per_mib);
    if (result != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(%llu MiB) failed: %s\n", mib, cudaGetErrorString(result));
        return EXIT_FAILURE;
    }

    if (std::puts("ready") == EOF || std::fflush(stdout) == EOF)
        return EXIT_FAILURE;

    // The CUDA context releases the allocation when this process exits.
    for (;;)
        pause();
}

