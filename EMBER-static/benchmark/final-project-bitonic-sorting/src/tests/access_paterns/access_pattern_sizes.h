#ifndef ACCESS_PATTERN_SIZES_H
#define ACCESS_PATTERN_SIZES_H

#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr size_t ACCESS_PATTERN_GIB = 1024ULL * 1024ULL * 1024ULL;

inline std::vector<size_t> defaultAccessPatternSizes()
{
    return {
        1ULL * ACCESS_PATTERN_GIB,
        2ULL * ACCESS_PATTERN_GIB,
        4ULL * ACCESS_PATTERN_GIB,
        8ULL * ACCESS_PATTERN_GIB,
        12ULL * ACCESS_PATTERN_GIB,
        16ULL * ACCESS_PATTERN_GIB,
        20ULL * ACCESS_PATTERN_GIB,
        24ULL * ACCESS_PATTERN_GIB,
        26ULL * ACCESS_PATTERN_GIB,
    };
}

inline void appendAccessPatternSizeToken(const char *token, std::vector<size_t> &sizes)
{
    if (token == nullptr || token[0] == '\0') {
        return;
    }

    errno = 0;
    char *end = nullptr;
    unsigned long long gb = std::strtoull(token, &end, 10);

    if (errno != 0 || end == token || *end != '\0' || gb == 0 ||
        gb > std::numeric_limits<size_t>::max() / ACCESS_PATTERN_GIB) {
        throw std::invalid_argument(std::string("invalid size in GiB: ") + token);
    }

    sizes.push_back(static_cast<size_t>(gb) * ACCESS_PATTERN_GIB);
}

inline std::vector<size_t> parseAccessPatternSizes(int argc, char **argv)
{
    if (argc <= 1) {
        return defaultAccessPatternSizes();
    }

    std::vector<size_t> sizes;
    for (int i = 1; i < argc; ++i) {
        char *arg = argv[i];
        char *token = std::strtok(arg, ",");
        while (token != nullptr) {
            appendAccessPatternSizeToken(token, sizes);
            token = std::strtok(nullptr, ",");
        }
    }

    if (sizes.empty()) {
        throw std::invalid_argument("at least one size in GiB is required");
    }

    return sizes;
}

inline int reportAccessPatternSizeError(const std::exception &ex, const char *program)
{
    std::cerr << "Usage: " << program << " <size_gib> [size_gib ...]" << std::endl;
    std::cerr << "Example: " << program << " 12 24 26" << std::endl;
    std::cerr << ex.what() << std::endl;
    return 2;
}

#endif
