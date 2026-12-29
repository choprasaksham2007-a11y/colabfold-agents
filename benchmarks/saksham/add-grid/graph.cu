#include "jobs.cuh"
#include <array>

// Each triplet contains the identical scalar grid twice and the candidate once.
// All six orders appear once per round. Both graphs have eight matching nodes.
struct Replay {
    cudaGraphExec_t exec;
    static constexpr int repeat = 8;
    Replay(const Job& job, bool reduced) {
        cudaGraph_t graph;
        CHECK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < repeat; ++i) job.run(reduced);
        CHECK(cudaGetLastError());
        CHECK(cudaStreamEndCapture(STREAM, &graph));
        size_t nodes = 0;
        CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
        if (nodes != repeat) exit(4);
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CHECK(cudaGraphDestroy(graph));
    }
    ~Replay() { CHECK(cudaGraphExecDestroy(exec)); }
    Replay(const Replay&) = delete;
    void run() const { CHECK(cudaGraphLaunch(exec, STREAM)); }
};

static void measure(std::mt19937& rng, unsigned seed, bool bias, size_t rows, int C) {
    size_t n = rows * C;
    Device y(n), x(bias ? C : n), initial(n);
    std::vector<float> host(n);
    std::uniform_real_distribution<float> values(-2.f, 2.f);
    for (auto& a : host) a = values(rng);
    initial.upload(host);
    if (bias) host.resize(C);
    for (auto& a : host) a = values(rng);
    x.upload(host);
    auto reset = [&]() {
        CHECK(cudaMemcpyAsync(y.p, initial.p, n * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    };
    Job job{bias, rows, C, y.p, x.p};
    Replay base(job, false), test(job, true);
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    std::vector<float> baseline(n);
    reset();
    base.run();
    CHECK(cudaStreamSynchronize(STREAM));
    CHECK(cudaMemcpy(baseline.data(), y.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    reset();
    test.run();
    y.compare(baseline, "graph result");
    auto elapsed = [&](const Replay& replay) {
        reset();
        CHECK(cudaEventRecord(a, STREAM));
        replay.run();
        CHECK(cudaEventRecord(b, STREAM));
        CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms * 1000. / Replay::repeat;
    };
    std::array<int, 3> order{0, 1, 2};
    std::vector<std::array<int, 3>> orders;
    do { orders.push_back(order); } while (std::next_permutation(order.begin(), order.end()));
    for (int round = 0; round < 4; ++round) {
        std::shuffle(orders.begin(), orders.end(), rng);
        for (const auto& ids : orders) {
            double time[3];
            for (int id : ids) time[id] = elapsed(id == 2 ? test : base);
            printf("%u,%s,%zu,%d,%d,%d%d%d,%.8f,%.8f,%.8f\n", seed,
                   bias ? "addBiasK" : "addK", rows, C, round, ids[0], ids[1], ids[2],
                   time[0], time[1], time[2]);
        }
    }
    fflush(stdout);
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    unsigned seed = static_cast<unsigned>(strtoul(argv[1], nullptr, 10));
    std::mt19937 rng(seed);
    CHECK(cudaStreamCreateWithFlags(&STREAM, cudaStreamNonBlocking));
    puts("seed,kernel,rows,width,round,order,base0_us,base1_us,test_us");
    std::vector<std::pair<size_t,int>> shapes = {{160000,64}, {160000,128}, {262144,128}};
    std::shuffle(shapes.begin(), shapes.end(), rng);
    for (const auto& shape : shapes) {
        bool first = rng() & 1;
        for (bool bias : {first, !first}) measure(rng, seed, bias, shape.first, shape.second);
    }
    CHECK(cudaStreamDestroy(STREAM));
    CHECK(cudaDeviceReset());
    fprintf(stderr, "PASS graph bitwise comparisons at all six sizes/operators, seed %u\n", seed);
}
