#pragma once
#include "elastic.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>

namespace muse_kv {
inline void checked(CUresult rc, const char *what) {
    if (rc == CUDA_SUCCESS) return;
    const char *msg = nullptr;
    cuGetErrorString(rc, &msg);
    std::fprintf(stderr, "[elastic] %s: %s\n", what, msg ? msg : "CUDA error");
    std::exit(1);
}
inline void select_card(int d) {
    auto rc = cudaSetDevice(d);
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "[elastic] cudaSetDevice: %s\n", cudaGetErrorString(rc));
        std::exit(1);
    }
}

template<int Sessions, int Arrays, int RowBytes>
struct VirtualKV {
    CUdeviceptr base[2]{};
    CUmemAllocationProp props[2]{}, host{};
    const Budget *limits = nullptr;
    CUmemAccessDesc access[2]{};
    size_t page = 0, stride = 0;

    void init(Budget &budget, int window) {
        checked(cuInit(0), "initialize driver");
        size_t unit = RowBytes;
        for (int d = 0; d < 2; ++d) {
            select_card(d);
            CUdevice dev;
            checked(cuDeviceGet(&dev, d), "find device");
            int supported = 0;
            checked(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev), "probe VMM");
            if (!supported) {
                std::fprintf(stderr, "[elastic] GPU %d lacks CUDA VMM. Start with MUSE_ELASTIC=0.\n", d);
                std::exit(1);
            }
            props[d].type = CU_MEM_ALLOCATION_TYPE_PINNED;
            props[d].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            props[d].location.id = dev;
            access[d].location = props[d].location;
            access[d].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            size_t g = 0;
            checked(cuMemGetAllocationGranularity(&g, &props[d], CU_MEM_ALLOC_GRANULARITY_MINIMUM), "probe granularity");
            unit = std::lcm(unit, g);
        }
        page = unit;
        if (!page || page > size_t(window + guard) * RowBytes) {
            std::fprintf(stderr, "[elastic] unsupported VMM page size %zu\n", page);
            std::exit(1);
        }
        budget.block_tokens = int(page / RowBytes);
        budget.block_bytes = Arrays * page;
        stride = budget.blocks(window) * page;
        for (int d = 0; d < 2; ++d) {
            select_card(d);
            checked(cuMemAddressReserve(&base[d], Sessions * Arrays * stride, 0, 0, 0), "reserve KV addresses");
        }
    }
    void enable_host(Budget &budget, int window) {
        host.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        host.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        host.location.id = 0;
        size_t unit = 0;
        checked(cuMemGetAllocationGranularity(&unit, &host, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "probe host KV granularity");
        if (!unit || page % unit) {
            std::fprintf(stderr, "[elastic] host pages incompatible with GPU KV pages\n");
            std::exit(2);
        }
        limits = &budget;
        budget.solo_blocks = budget.blocks(window);
    }
    CUdeviceptr ptr(int d, int s, int a, int b = 0) const {
        return base[d] + (s * Arrays + a) * stride + b * page;
    }
    bool map(int d, int s, int a, int b) {
        select_card(d);
        assert((b + 1) * page <= stride);
        CUmemGenericAllocationHandle h;
        // Use all the space on each card independently before mapping host RAM.
        const bool spill = limits && b >= limits->device_blocks(d);
        CUresult rc = cuMemCreate(&h, page, spill ? &host : &props[d], 0);
        if (rc == CUDA_ERROR_OUT_OF_MEMORY) return false;
        checked(rc, "allocate KV page");
        const auto at = ptr(d, s, a, b);
        rc = cuMemMap(at, page, 0, h, 0);
        // The mapping now owns the physical allocation. No hidden pool retains it.
        checked(cuMemRelease(h), "release KV handle");
        if (rc == CUDA_ERROR_OUT_OF_MEMORY) return false;
        checked(rc, "map KV page");
        rc = cuMemSetAccess(at, page, &access[d], 1);
        if (rc == CUDA_ERROR_OUT_OF_MEMORY) {
            unmap(d, s, a, b);
            return false;
        }
        checked(rc, "set KV access");
        checked(cuMemsetD8(at, 0, page), "initialize KV page");
        checked(cuStreamSynchronize(nullptr), "finish KV initialization");
        return true;
    }
    void unmap(int d, int s, int a, int b) {
        select_card(d);
        checked(cuMemUnmap(ptr(d, s, a, b), page), "unmap KV page");
    }
    void close() {
        for (int d = 0; d < 2; ++d) {
            select_card(d);
            checked(cuMemAddressFree(base[d], Sessions * Arrays * stride), "free KV addresses");
        }
    }
};
} // namespace muse_kv
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
