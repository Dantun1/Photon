#pragma once

#include <cstddef>
#include <memory>
#include <set>
#include <vector>

#ifndef PHOTON_API
#define PHOTON_API __attribute__((visibility("default")))
#endif

namespace photon::gpu {
    class TensorAllocator;

    /**
    * Represents an allocated chunk from a parent pool of memory 
    */
    struct Chunk {
    public:
        explicit Chunk(std::byte* d_start, size_t sz, bool is_small);
        explicit Chunk(std::byte* d_start, size_t sz, bool is_small, bool is_allocated, Chunk* prev, Chunk* next);

        std::byte* handle() const noexcept; // handle to device memory, 
        size_t size() const noexcept;
    private:
        friend class TensorAllocator;
        

        std::byte* _d_start = nullptr;
        size_t _sz = 0;
        bool _is_small = false;
        bool _is_allocated = false;

        // prev/next node in resident pool
        Chunk* _prev = nullptr; 
        Chunk* _next = nullptr;
    };

    /**
    * TensorAllocator 
    *
    * A caching allocator that reuses allocated memory generated from tensor operations. 
    * 
    * Description:
    * 
    * cudaMalloc and cudaFree are synchronising calls that force the host to block until all cuda streams have finished computing
    * as well as generally being slow operations. This allocator preemptively allocates larger pools of memory when necessary,
    * tracking available chunks and reusing allocated chunks when frees. This amortizes 
    * the overhead of the CUDA api calls.
    *  
    * The allocator manages small chunks and large chunks separately by querying the appropriate set depending on tensor
    * size. It is desirable to allocate smaller tensors in smaller pools and reserve larger pools for larger tensors to prevent internal fragmentation.
    *
    *
    * It is a singleton, intentionally leaked on heap to ensure it is never destroyed (enforcing chunk lifetime is shorter + no double cudafree)
    */
    class PHOTON_API TensorAllocator {
    private:
        static constexpr size_t ALIGNMENT = 256; // matching cuda for vectorised loads 
        static constexpr size_t SMALL_POOL_SIZE = 1 << 20; // 1 MiB for O(HundredThousands) fp32 Tensors
        static constexpr size_t SMALL_POOL_MAX_ALLOC = 100 << 10; // 100 KiB limit for small pool
        static constexpr size_t LARGE_POOL_SIZE = 10 << 20; // 10MiB for O(Millions) fp32 tensors

        // Chunk management structs 
        struct ChunkDeleter {
            void operator()(Chunk*) const noexcept; // just updates allocator metadata
        };
        struct ChunkPtrComparator {
            using is_transparent = void; //for sfinae, wow set is so old lol

            bool operator()(const Chunk* a, const Chunk* b) const noexcept;
            bool operator()(const Chunk* a, size_t sz) const noexcept;
            bool operator()(size_t sz, const Chunk* a) const noexcept;
        };
  

        // CudaMalloced memory 
        class Pool {
        public:
            explicit Pool(size_t sz);
        private:
            friend class TensorAllocator;
            struct PoolDeleter {
              void operator()(void* p) const noexcept;
            };
            std::unique_ptr<std::byte, PoolDeleter> _d_ptr; 
        };

    public:
        // TODO: to prevent leaking chunk nodes,transition to std::set<ChunkPtr>
        using ChunkPtr = std::unique_ptr<Chunk, ChunkDeleter>;

        static TensorAllocator& get();
        
        TensorAllocator(const TensorAllocator&) = delete;
        TensorAllocator& operator=(const TensorAllocator&) = delete;

        ChunkPtr allocate(size_t requested_bytes);
        void free(Chunk*) noexcept;

    private:
        TensorAllocator();


        std::optional<Chunk*> request_payload(size_t payload_size, bool is_small);

        bool create_new_pool(is_small);

        std::vector<Pool> _pools;

        std::set<Chunk*, ChunkPtrComparator> _small_free_chunks;
        std::set<Chunk*, ChunkPtrComparator> _large_free_chunks;
    };

}
