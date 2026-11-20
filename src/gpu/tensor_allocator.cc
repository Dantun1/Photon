#include "tensor_allocator.hpp"

namespace photon::gpu {
    //-------- Chunk -------
    
    explicit Chunk(std::byte* d_start, size_t sz, is_small) :
        _d_start{d_start},
        _sz{sz},
        _is_small{is_small}
    {}


    explicit Chunk(std::byte* d_start, size_t sz, bool is_small, bool is_allocated, Chunk* prev, Chunk* next) :
        _d_start{d_start},
        _sz{sz},
        _is_small{is_small},
        _is_allocated{is_allocated},
        _prev{prev},
        _next{next}
    {}

    std::byte* Chunk::handle() const noexcept {
        return _d_start;
    }

    size_t Chunk::size() const noexcept {
        return _sz;
    }
    
    void TensorAllocator::ChunkDeleter::operator()(Chunk* p) const noexcept {
        // if allocated, call alloc free to reuse 
        // else, delete as allocator owns it and has been destroyed (probably through exception)
        if (p != nullptr) {
          if (p->is_allocated) TensorAllocator::get().free(p);
          else delete p;
        }
    }
    // comparators for set
    bool TensorAllocator::ChunkComparator::operator()(const Chunk* p1, const Chunk* p2) const noexcept {
        size_t sz1 = p1->_sz;
        size_t sz2 = p2->_sz;
        if (sz1 != sz2) {
            return (sz1 < sz2) ? true : false;
        } 

        return (p1->_d_start < p2->_d_start ? true : false);
    }

    bool TensorAllocator::ChunkComparator::operator()(const Chunk* p, size_t sz) const noexcept {
        return p->_sz < sz;
    }

    bool TensorAllocator::ChunkComparator::operator()(size_t sz, const Chunk* p) const noexcept {
        return sz < p->_sz;
    }
    // --------- Pool -----------
    
    TensorAllocator::Pool(size_t sz) {
        void * _d_handle;
        cudaError_t err = cudaMalloc(&_d_handle, sz);

        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));

        _d_ptr.reset(static_cast<std::byte*>(_d_handle));
    }

    TensorAllocator::Pool::PoolDeleter::operator()(void * p) const noexcept{
        if (p != nullptr) cudaFree(p);
    }
    
    // ------- TensorAllocator -------
    

    static TensorAllocator& TensorAllocator::get() {
        static alloc = TensorAllocator();
        return alloc;
    }

    ChunkPtr TensorAllocator::allocate(size_t requested_bytes) {
        size_t payload_size = (requested_bytes + ALIGNMENT - 1) & ~(ALIGNMENT -1);

        bool is_small = payload_size < SMALL_POOL_MAX_ALLOC;
        
        auto result_chunk_ptr = request_payload(payload_size, is_small);

        if (!result_chunk_ptr) {
            auto new_chunk = create_new_pool(is_small);
        }

        Chunk* allocation = result_chunk_ptr.value();


        return ChunkPtr(allocation);
    }


    /**
     *
     */
    std::optional<Chunk*> request_payload(size_t payload_size, bool is_small) {
        auto& target_set = (is_small) ? _small_free_chunks : _large_free_chunks;

        auto it = target_set.lower_bound(payload_size);

        if (it == target_set.end()) {
          return std::nullopt;
        }

        return std::optional{*it};
    }
    
    /**
     * Create a new pool, return isolated ChunkPtr over that pool
     */
    TensorAllocator::ChunkPtr create_new_pool(size_t aligned_bytes, is_small) {
        size_t pool_size = is_small 
          ? SMALL_POOL_SIZE 
          : std::max(aligned_bytes, LARGE_POOL_SIZE);

        Pool new_pool{pool_size};

        // isolated chunk node over whole pool
        ChunkPtr new_chunk{new_pool->_d_handle, pool_size, is_small};

        _pools.push_back(std::move(new_pool));

        return new_chunk;
    }
}
