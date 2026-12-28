// synapse_cpp_minimal.cpp -- the smallest correct SynapseAI C++ program that runs a GEMM
// on Gaudi 2 and verifies the result.
//
// This file is a working program: it was built and run against Synapse 1.24.2 on a real
// Gaudi 2 (module 6) as part of this manual, with the CPU reference matching bit-exactly
// (max |C - A*B| = 0 for M=64, K=48, N=80). It is also run by the manual's test command
// (`tools/run_examples.sh`).
//
// Build:
//   g++ -O2 -std=c++17 synapse_cpp_minimal.cpp \
//       -I/usr/include/habanalabs -L/usr/lib/habanalabs -lSynapse -o synapse_cpp_minimal
//
// Run (module id = physical AIP module, see `hl-smi -m`; omit to let the runtime choose):
//   ./synapse_cpp_minimal 6
//
// Note the library name: `libSynapse.so`, capital S. There is no `libsynapse.so`, and the
// graph compiler is statically linked into it -- there is no separate `libgc.so`.
//
// What to look for in the output:
//   * `synNodeCreate(guid="gemm") -> synSuccess`   -- the GC accepts the node type
//   * `synGraphCompile -> synSuccess`              -- lowering succeeded
//   * `max |C - A*B| = 0` and `OK`                 -- launch, sync and correctness
//
// Run it on an IDLE module. A vendor tool shows an idle Gaudi 2 at a low memory baseline; a
// device with a large footprint belongs to another process. A module another process already
// holds fails with synStatus 8 (synBusy) rather than silently sharing.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>

#include <synapse_api.h>
#include <synapse_common_types.hpp>   // REQUIRED: synTensorDescriptor / synTensorGeometry are
                                      // only forward-declared in the C header that
                                      // synapse_api.h pulls in.

#define CHECK(call)                                                            \
    do {                                                                       \
        synStatus _st = (call);                                                 \
        if (_st != synSuccess) {                                                \
            fprintf(stderr, "[FAIL] %s -> %d\n", #call, (int)_st);              \
            return 1;                                                           \
        }                                                                       \
    } while (0)

// The tensor-creation pattern that actually launches on Synapse 1.24.2.
//
// The older `synTensorDescriptor` + `synTensorCreate(&t, &d, sec, 0)` form compiles and the
// graph even compiles, but `synLaunch` then fails with synStatus 30
// (synFailedSectionValidation) -- verified on device. The working sequence is the one the
// graph compiler itself uses (and GaudiRun's GraphBuilder mirrors):
//
//   synTensorHandleCreate -> synTensorSetGeometry -> synTensorSetDeviceDataType
//   -> synSectionCreate + synSectionSetPersistent(true) + synTensorAssignToSection
//
// and the launch binds by **tensor id** from `synTensorRetrieveIds`, not by name.
//
// A graph INPUT must live in a persistent, application-managed ("User") section, or the
// compiler's checkInputPersistence pass rejects the graph. Give EACH tensor its own section:
// two tensors sharing a section at the same offset overlap, and synLaunch rejects that.
//
// Tensor geometry sizes are listed INNERMOST-FIRST. For a row-major [rows, cols] matrix the
// geometry is {cols, rows}. Getting this wrong gives a silently-transposed GEMM -- and a
// SQUARE test cannot catch it, so the shapes below are deliberately non-square.
static synStatus make_tensor(synGraphHandle g, const char* name,
                             const std::vector<unsigned>& sizes_innermost_first,
                             synTensor* out) {
    if (synTensorHandleCreate(out, g, DATA_TENSOR, name) != synSuccess) return synFail;
    synTensorGeometry geo{};
    geo.dims = (uint32_t)sizes_innermost_first.size();
    for (size_t d = 0; d < sizes_innermost_first.size(); ++d)
        geo.sizes[d] = sizes_innermost_first[d];
    if (synTensorSetGeometry(*out, &geo, synGeometrySizes) != synSuccess) return synFail;
    if (synTensorSetDeviceDataType(*out, syn_type_float) != synSuccess) return synFail;

    synSectionHandle sec = nullptr;
    if (synSectionCreate(&sec, 0, g) != synSuccess) return synFail;
    if (synSectionSetPersistent(sec, true) != synSuccess) return synFail;
    if (synTensorAssignToSection(*out, sec, 0) != synSuccess) return synFail;
    synSectionDestroy(sec);
    return synSuccess;
}

// Default module id: the first entry of HABANA_VISIBLE_MODULES when the container set it.
// That variable lists PHYSICAL module ids (see the manual's device-identity section); a
// dense local index is NOT a card selector here.
static int default_module_id() {
    const char* v = getenv("HABANA_VISIBLE_MODULES");
    if (v && *v) return atoi(v);
    return -1;   // let the runtime choose
}

int main(int argc, char** argv) {
    // Non-square on purpose: M=K=N would make a transposed reading indistinguishable.
    const unsigned M = 64, K = 48, N = 80;
    const int module_id = (argc > 1) ? atoi(argv[1]) : default_module_id();

    CHECK(synInitialize());

    synDeviceId dev = 0;
    if (module_id >= 0) {
        CHECK(synDeviceAcquireByModuleId(&dev, (synModuleId)module_id));
    } else {
        CHECK(synDeviceAcquireByDeviceType(&dev, synDeviceGaudi2));
    }

    synStreamHandle stream = nullptr;
    CHECK(synStreamCreateGeneric(&stream, dev, 0));

    // --- HBM allocations. Host buffers must come from synHostMalloc (a plain malloc/new
    //     pointer gives synMappingNotFound when you copy it in).
    uint64_t dA = 0, dB = 0, dC = 0;
    CHECK(synDeviceMalloc(dev, (uint64_t)M * K * sizeof(float), 0, 0, &dA));
    CHECK(synDeviceMalloc(dev, (uint64_t)K * N * sizeof(float), 0, 0, &dB));
    CHECK(synDeviceMalloc(dev, (uint64_t)M * N * sizeof(float), 0, 0, &dC));

    // --- Build the graph: one GEMM node.
    synGraphHandle graph = nullptr;
    CHECK(synGraphCreate(&graph, synDeviceGaudi2));

    // Row-major: A is [M,K] -> {K,M};  B is [K,N] -> {N,K};  C is [M,N] -> {N,M}.
    synTensor A = nullptr, B = nullptr, C = nullptr;
    if (make_tensor(graph, "A", {K, M}, &A) != synSuccess ||
        make_tensor(graph, "B", {N, K}, &B) != synSuccess ||
        make_tensor(graph, "C", {N, M}, &C) != synSuccess) {
        fprintf(stderr, "[FAIL] tensor creation\n");
        return 1;
    }

    synTensor in[2]  = {A, B};
    synTensor out[1] = {C};

    // The guid selects an OPERATION TYPE, not an engine. The graph compiler decides the
    // engine during lowering -- `gemm` happens to land on the MME, but that is the compiler's
    // node-type -> engine mapping, not the guid naming hardware. (A `matrix_multiply_dram_f32`
    // TPC kernel exists with the same intent, so "the matmul guid" is not unique.)
    synGEMMParams gemm_params(false /*transposeA*/, false /*transposeB*/);
    CHECK(synNodeCreate(graph, in, out, 2, 1,
                        &gemm_params, sizeof(gemm_params),
                        "gemm", "gemm0",
                        nullptr, nullptr));   // inputLayouts, outputLayouts
    printf("synNodeCreate(guid=\"gemm\") -> synSuccess\n");

    // --- Lower to a recipe. The 4-arg form is the only one that takes a build-log filename.
    synRecipeHandle recipe = nullptr;
    CHECK(synGraphCompile(&recipe, graph, "minimal_gemm", nullptr));
    printf("synGraphCompile -> synSuccess (recipe built)\n");

    // --- Host data + copy in.
    float* hA = nullptr;
    float* hB = nullptr;
    float* hC = nullptr;
    CHECK(synHostMalloc(dev, (uint64_t)M * K * sizeof(float), 0, (void**)&hA));
    CHECK(synHostMalloc(dev, (uint64_t)K * N * sizeof(float), 0, (void**)&hB));
    CHECK(synHostMalloc(dev, (uint64_t)M * N * sizeof(float), 0, (void**)&hC));
    for (unsigned i = 0; i < M * K; ++i) hA[i] = 1.0f + (float)(i % 7) * 0.5f;
    for (unsigned i = 0; i < K * N; ++i) hB[i] = 1.0f + (float)(i % 5) * 0.25f;
    std::memset(hC, 0, (uint64_t)M * N * sizeof(float));
    CHECK(synMemCopyAsync(stream, (uint64_t)hA, (uint64_t)M * K * sizeof(float), dA, HOST_TO_DRAM));
    CHECK(synMemCopyAsync(stream, (uint64_t)hB, (uint64_t)K * N * sizeof(float), dB, HOST_TO_DRAM));
    CHECK(synMemCopyAsync(stream, (uint64_t)hC, (uint64_t)M * N * sizeof(float), dC, HOST_TO_DRAM));
    CHECK(synStreamSynchronize(stream));

    // --- Launch. Bind by TENSOR ID, retrieved from the compiled recipe by name. (flags = 0;
    //     SYN_FLAGS_TENSOR_NAME would bind by name, but the ids are what the recipe exposes.)
    const char* names[3] = {"A", "B", "C"};
    uint64_t ids[3] = {0, 0, 0};
    CHECK(synTensorRetrieveIds(recipe, names, ids, 3));

    synLaunchTensorInfo li[3];
    memset(li, 0, sizeof(li));
    li[0].tensorName = "A"; li[0].tensorType = DATA_TENSOR; li[0].tensorId = ids[0];
    li[0].pTensorAddress = dA; li[0].tensorSize[0] = K; li[0].tensorSize[1] = M;
    li[1].tensorName = "B"; li[1].tensorType = DATA_TENSOR; li[1].tensorId = ids[1];
    li[1].pTensorAddress = dB; li[1].tensorSize[0] = N; li[1].tensorSize[1] = K;
    li[2].tensorName = "C"; li[2].tensorType = DATA_TENSOR; li[2].tensorId = ids[2];
    li[2].pTensorAddress = dC; li[2].tensorSize[0] = N; li[2].tensorSize[1] = M;

    // The recipe's workspace must be allocated and passed to synLaunch.
    uint64_t ws_size = 0;
    CHECK(synWorkspaceGetSize(&ws_size, recipe));
    uint64_t ws = 0;
    if (ws_size) CHECK(synDeviceMalloc(dev, ws_size, 0, 0, &ws));
    printf("workspace = %llu bytes\n", (unsigned long long)ws_size);

    CHECK(synLaunch(stream, li, 3, ws, recipe, 0));
    CHECK(synStreamSynchronize(stream));
    printf("launch + sync -> synSuccess\n");

    // --- Read back and check against a CPU reference. A launch that "succeeds" with garbage
    //     output is the failure mode a missing check hides.
    CHECK(synMemCopyAsync(stream, dC, (uint64_t)M * N * sizeof(float), (uint64_t)hC, DRAM_TO_HOST));
    CHECK(synStreamSynchronize(stream));

    double max_err = 0.0;
    for (unsigned m = 0; m < M; ++m) {
        for (unsigned n = 0; n < N; ++n) {
            double ref = 0.0;
            for (unsigned k = 0; k < K; ++k)
                ref += (double)hA[m * K + k] * (double)hB[k * N + n];
            double e = std::fabs((double)hC[m * N + n] - ref);
            if (e > max_err) max_err = e;
        }
    }
    printf("max |C - A*B| = %g   (C[0,0] = %g)\n", max_err, (double)hC[0]);

    // The inputs are exact multiples of 0.25 / 0.5, so the f32 sum is exact and
    // the launch must match the CPU reference bit-for-bit (max_err == 0).
    bool ok = max_err == 0.0;

    if (ws) synDeviceFree(dev, ws, 0);
    synRecipeDestroy(recipe);
    synGraphDestroy(graph);
    synDeviceFree(dev, dA, 0);
    synDeviceFree(dev, dB, 0);
    synDeviceFree(dev, dC, 0);
    synHostFree(dev, hA, 0);
    synHostFree(dev, hB, 0);
    synHostFree(dev, hC, 0);
    synStreamDestroy(stream);
    synDeviceRelease(dev);
    synDestroy();

    if (!ok) {
        fprintf(stderr, "[FAIL] GEMM result disagrees with the CPU reference\n");
        return 1;
    }
    printf("OK -- recipe built, launched, synchronised and verified\n");
    return 0;
}
