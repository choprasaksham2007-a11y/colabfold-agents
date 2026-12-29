#include "jobs.cuh"

static void verify(std::mt19937& random, size_t rows, int C, bool bias, int oy, int ox) {
    size_t count = rows * C, width = bias ? size_t(C) : count;
    size_t ys = 16 + oy, xs = 16 + ox;
    std::vector<float> y(ys + count + 16, -713.25f), x(xs + width + 16, 524.125f);
    std::uniform_real_distribution<float> finite(-4.f, 4.f);
    for (size_t j = 0; j < count; ++j) y[ys + j] = finite(random);
    for (size_t j = 0; j < width; ++j) x[xs + j] = finite(random);
    std::vector<float> expected = y;
    for (size_t j = 0; j < count; ++j) expected[ys + j] += x[xs + j % width];
    Device dx(x.size()), dy(y.size());
    dx.upload(x);
    Job job{bias, rows, C, dy.p + ys, dx.p + xs};
    for (bool reduced : {false, true}) {
        dy.upload(y);
        job.run(reduced);
        CHECK(cudaGetLastError());
        dy.compare(expected, reduced ? "new y" : "old y");
        dx.compare(x, "read-only x");
    }
}

static void accuracy(std::mt19937& random) {
    int cases = 0;
    for (auto shape : std::vector<std::pair<size_t, int>>{
             {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 255}, {1, 256}, {1, 257},
             {1, 1020}, {1, 1024}, {1, 1028}, {257, 4}, {258, 7}, {1024, 3},
             {76, 63}, {69, 64}, {68, 65}, {53, 68}, {83, 128}, {77, 384}}) {
        for (bool bias : {false, true}) {
            for (int oy = 0; oy < 4; ++oy) {
                for (int ox = 0; ox < 4; ++ox) {
                    verify(random, shape.first, shape.second, bias, oy, ox);
                    ++cases;
                }
            }
        }
    }
    fprintf(stderr, "PASS %d shapes/offsets/operators, %d launches with bitwise CPU, guards and source checks\n",
            cases, cases * 2);
}

static void timing(std::mt19937& random, unsigned seed, size_t rows, int C, bool bias, int oy) {
    size_t n = rows * C, width = bias ? size_t(C) : n;
    Device dx(width), dy(n + oy);
    CHECK(cudaMemsetAsync(dx.p, 0x3c, width * sizeof(float), STREAM));
    CHECK(cudaMemsetAsync(dy.p, 0x3e, (n + oy) * sizeof(float), STREAM));
    Job job{bias, rows, C, dy.p + oy, dx.p};
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    int repeat = n <= (1u << 20) ? 80 : n <= (1u << 23) ? 28 : 8;
    for (int k = 0; k < 16; ++k) job.run(k & 1);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(STREAM));
    auto us = [&](bool reduced) {
        CHECK(cudaMemsetAsync(dy.p, 0x3e, (n + oy) * sizeof(float), STREAM));
        CHECK(cudaEventRecord(a, STREAM));
        for (int k = 0; k < repeat; ++k) job.run(reduced);
        CHECK(cudaEventRecord(b, STREAM));
        CHECK(cudaGetLastError());
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        return 1000.0 * ms / repeat;
    };
    for (int k = 0; k < 12; ++k) {
        bool first = random() & 1;
        for (int side = 0; side < 2; ++side, first = !first) {
            double t[2];
            t[first] = us(first);
            t[!first] = us(!first);
            printf("%u,%s,%zu,%d,%d,%d,%d,%d,%.8f,%.8f\n",
                   seed, bias ? "addBiasK" : "addK", rows, C, oy, 2*k + side, int(first), repeat, t[0], t[1]);
        }
    }
    fflush(stdout);
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "verify") && strcmp(argv[1], "large") && strcmp(argv[1], "time"))) return 1;
    cudaDeviceProp info;
    CHECK(cudaGetDeviceProperties(&info, 0));
    unsigned seed = static_cast<unsigned>(strtoul(argv[2], nullptr, 10));
    std::mt19937 random(seed);
    fprintf(stderr, "%s sm_%d%d seed %u\n", info.name, info.major, info.minor, seed);
    CHECK(cudaStreamCreateWithFlags(&STREAM, cudaStreamNonBlocking));
    std::vector<std::pair<size_t, int>> shapes = {
        {4096, 64}, {40000, 64}, {160000, 64}, {160000, 128}, {262144, 128}};
    if (!strcmp(argv[1], "verify")) {
        accuracy(random);
    } else if (!strcmp(argv[1], "large")) {
        for (bool bias : {false, true}) {
            for (auto shape : shapes) verify(random, shape.first, shape.second, bias, 0, 0);
            verify(random, 40000, 64, bias, 1, 0);
        }
        fprintf(stderr, "PASS 12 timed configurations, 24 launches with bitwise CPU, guards and source checks\n");
    } else {
        puts("seed,kernel,rows,width,y_offset,batch,new_first,launches,old_us,new_us");
        std::shuffle(shapes.begin(), shapes.end(), random);
        for (bool bias : {false, true}) {
            for (auto shape : shapes) timing(random, seed, shape.first, shape.second, bias, 0);
            timing(random, seed, 40000, 64, bias, 1);
        }
    }
    CHECK(cudaStreamDestroy(STREAM));
    CHECK(cudaDeviceReset());
    return 0;
}
