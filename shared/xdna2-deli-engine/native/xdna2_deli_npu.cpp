// xdna2_deli_npu.cpp — Direct AMD Ryzen AI XDNA2 (Strix Point) Deli-Sliced NPU Bridge
// Links against FastFlowLM's shipped lm_head.dll, nanbeige_npu.dll, gemm.dll, dequant.dll
// and system xrt_coreutil.dll to expose a minimal plain-C API for per-slice NPU execution.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <chrono>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// Matching FastFlowLM / XRT binary ABI declarations
// ---------------------------------------------------------------------------

enum ert_cmd_state : int {
    ERT_CMD_STATE_NEW = 1,
    ERT_CMD_STATE_QUEUED = 2,
    ERT_CMD_STATE_RUNNING = 3,
    ERT_CMD_STATE_COMPLETED = 4,
    ERT_CMD_STATE_ERROR = 5,
    ERT_CMD_STATE_ABORT = 6,
    ERT_CMD_STATE_SUBMITTED = 7,
    ERT_CMD_STATE_TIMEOUT = 8,
    ERT_CMD_STATE_NORESPONSE = 9,
    ERT_CMD_STATE_SKERROR = 10,
    ERT_CMD_STATE_SKCRASHED = 11,
    ERT_CMD_STATE_MAX = 12,
};

enum xclBOSyncDirection : int {
    XCL_BO_SYNC_BO_TO_DEVICE = 0,
    XCL_BO_SYNC_BO_FROM_DEVICE = 1,
};

typedef enum {
    device_npu1,
    device_npu2
} npu_device;

typedef enum : uint32_t {
    IT0 = 0x00, IT1 = 0x01, IT2 = 0x02, IT3 = 0x03,
    IT4 = 0x04, IT5 = 0x05, IT6 = 0x06, IT7 = 0x07,
} npu_tiles;

typedef enum : uint32_t {
    it_channel_0 = 0,
    it_channel_1 = 1
} npu_it_channel;

typedef enum : uint32_t {
    bd_0 = 0, bd_1 = 1, bd_2 = 2, bd_3 = 3,
    bd_4 = 4, bd_5 = 5, bd_6 = 6, bd_7 = 7,
    bd_8 = 8, bd_9 = 9, bd_10 = 10, bd_11 = 11,
    bd_12 = 12, bd_13 = 13, bd_14 = 14, bd_15 = 15
} npu_bd_id;

enum dma_direction : int {
    S2MM = 0,
    MM2S = 1
};

enum cache_flag_t : int {
    normal_cache = 0
};

namespace biovault {
class bfloat16_t {
public:
    uint16_t raw_bits_;
};
} // namespace biovault

using bf16 = biovault::bfloat16_t;

namespace xrt {

class device {
    std::shared_ptr<void> handle;
public:
    __declspec(dllimport) device(unsigned int didx);
    __declspec(dllimport) ~device();
};

class bo {
    std::shared_ptr<void> handle;
public:
    __declspec(dllimport) ~bo();
    __declspec(dllimport) void sync(xclBOSyncDirection dir);
    __declspec(dllimport) void sync(xclBOSyncDirection dir, size_t size, size_t offset);
};

class run {
    std::shared_ptr<void> handle;
public:
    __declspec(dllimport) ~run();
    __declspec(dllimport) void start();
    __declspec(dllimport) ert_cmd_state wait(const std::chrono::milliseconds& timeout) const;
};

} // namespace xrt

class bytes {
protected:
    std::unique_ptr<uint8_t[]> owned_data_;
    uint8_t* data_;
    size_t size_;
    bool is_owner_;
    bool is_bo_owner_;
    xrt::bo* bo_;
    std::unique_ptr<xrt::bo> owned_bo_;
public:
    __declspec(dllimport) bytes();
    __declspec(dllimport) virtual ~bytes();
    uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    xrt::bo& bo() { return *bo_; }
    void sync_to_device() { if (bo_) bo_->sync(XCL_BO_SYNC_BO_TO_DEVICE); }
    void sync_from_device() { if (bo_) bo_->sync(XCL_BO_SYNC_BO_FROM_DEVICE); }
    void sync_to_device_range(size_t nbytes, size_t offset = 0) {
        if (bo_) bo_->sync(XCL_BO_SYNC_BO_TO_DEVICE, nbytes, offset);
    }
    void sync_from_device_range(size_t nbytes, size_t offset = 0) {
        if (bo_) bo_->sync(XCL_BO_SYNC_BO_FROM_DEVICE, nbytes, offset);
    }
};

template <typename T>
class buffer : public bytes {
public:
    __declspec(dllimport) buffer();
    __declspec(dllimport) buffer(buffer&& other) noexcept;
    __declspec(dllimport) ~buffer();
    T* tdata() const { return reinterpret_cast<T*>(data_); }
};

class npu_sequence {
public:
    __declspec(dllimport) void clear_cmds();
    __declspec(dllimport) void cmds2seq();
    __declspec(dllimport) void npu_preemption(uint32_t preemption_level);
    __declspec(dllimport) void npu_dma_wait(npu_tiles tile, dma_direction dir, npu_it_channel channel);
    __declspec(dllimport) void npu_dma_memcpy_nd(
        int elem_size,
        int arg_idx,
        dma_direction channel_direction,
        npu_tiles tile,
        npu_bd_id bd_id,
        npu_it_channel it_channel,
        const std::vector<uint32_t>& offset,
        const std::vector<uint32_t>& size,
        const std::vector<uint32_t>& stride,
        int packet_id = -1,
        int packet_type = 0,
        bool issue_token = false,
        cache_flag_t cache_flag = normal_cache,
        int repeat_cnt = 0,
        bool enable_compression = false,
        int lock_id = -1
    );
};

class npu_app {
private:
    void* context;
    xrt::device* device;
    std::string kernel_name;
    npu_device device_gen;
    bool enable_preemption;
    bool module_valid;
    uint8_t module_version;
    void* module;
    void* elf;
    void* kernel;
    void* ctrl_seq;
public:
    std::map<ert_cmd_state, std::string> cmd_state_map;
    uint8_t _abi_safety_pad[256];

    __declspec(dllimport) npu_app();
    __declspec(dllimport) ~npu_app();
    __declspec(dllimport) npu_app& operator=(npu_app&& other);
    __declspec(dllimport) npu_sequence* seq();
    __declspec(dllimport) void update_ctrl_seq();

    template <typename T>
    __declspec(dllimport) buffer<T> create_bo_buffer(size_t size);

    template <typename... BoArgs>
    __declspec(dllimport) ert_cmd_state operator()(BoArgs&&... args);

    template <typename... BoArgs>
    __declspec(dllimport) xrt::run create_run(BoArgs&&... args);
};

class npu_app_manager {
public:
    __declspec(dllimport) ~npu_app_manager();
    __declspec(dllimport) npu_app create_app();
};

class npu_xclbin_manager {
private:
    std::vector<std::unique_ptr<npu_app_manager>> npu_xclbins;
    size_t xclbin_count;
    xrt::device* device;
    bool enable_preemption;
    npu_device npu_gen;
public:
    npu_xclbin_manager(npu_device dev, xrt::device* dev_inst, bool preemption)
        : xclbin_count(0), device(dev_inst), enable_preemption(preemption), npu_gen(dev) {
        npu_xclbins.reserve(16);
    }
    ~npu_xclbin_manager() = default;

    __declspec(dllimport) npu_app_manager* register_xclbin(std::string xclbin_name);
};

class LM_Config {
public:
    // Dummy opaque placeholder; Gemm::Gemm does not touch config, and Dequant::Impl::generate_dequant_q4_1_seq doesn't touch this->config
    uint8_t pad[512];
};

class Gemm {
public:
    typedef enum : int {
        NO_Activation = 0,
        GeLU = 1,
        SiLU = 2
    } Activation_Type_t;

    __declspec(dllimport) Gemm(LM_Config& config);
    __declspec(dllimport) ~Gemm();
    __declspec(dllimport) void generate_seq(
        npu_sequence* seq,
        const uint32_t M,
        const uint32_t K,
        const uint32_t N,
        const uint32_t weight_offset,
        bool ADD_BIAS,
        Activation_Type_t OUTPUT_MODE,
        const uint32_t bias_offset,
        const uint32_t output_offset
    );
private:
    void* _impl;
};

class Dequant {
public:
    struct Impl {
        typedef enum : int {
            NORMAL_DEQUANT = 0,
            UP_MATRIX = 1,
            GATE_MATRIX = 2
        } dequant_output_mode_t;

        __declspec(dllimport) void generate_dequant_q4_1_seq(
            npu_sequence* seq,
            const uint32_t D_in,
            const uint32_t D_out,
            const uint32_t weight_offset,
            dequant_output_mode_t output_mode
        );
    };
};

// ---------------------------------------------------------------------------
// Bridge context & cached per-shape ELF programs
// ---------------------------------------------------------------------------

struct DeliNpuContext {
    std::unique_ptr<xrt::device> device;
    std::unique_ptr<npu_xclbin_manager> mgr;
    npu_app_manager* dequant_mgr = nullptr;
    npu_app_manager* mm_mgr = nullptr;
    npu_app_manager* lm_head_mgr = nullptr;

    std::unique_ptr<npu_app> alloc_app; // used purely for create_bo_buffer
    LM_Config dummy_cfg{};
    std::unique_ptr<Gemm> gemm_gen;
    uint8_t dummy_dequant_impl[64]{};

    // Cached compiled npu_app instances keyed by shape
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<npu_app>> dequant_apps;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, int>, std::unique_ptr<npu_app>> mm_apps;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<npu_app>> gemv_apps;

    uint64_t dequant_calls = 0;
    uint64_t mm_calls = 0;
    uint64_t gemv_calls = 0;
};

static npu_app* get_or_build_dequant_app(DeliNpuContext* ctx, uint32_t K, uint32_t N) {
    auto key = std::make_pair(K, N);
    auto it = ctx->dequant_apps.find(key);
    if (it != ctx->dequant_apps.end()) {
        return it->second.get();
    }
    auto app = std::make_unique<npu_app>();
    *app = ctx->dequant_mgr->create_app();
    auto* dq_impl = reinterpret_cast<Dequant::Impl*>(ctx->dummy_dequant_impl);
    dq_impl->generate_dequant_q4_1_seq(app->seq(), K, N, 0, Dequant::Impl::NORMAL_DEQUANT);
    app->update_ctrl_seq();
    auto* ptr = app.get();
    ctx->dequant_apps.emplace(key, std::move(app));
    return ptr;
}

static npu_app* get_or_build_mm_app(DeliNpuContext* ctx, uint32_t M, uint32_t K, uint32_t N, int act_mode) {
    auto key = std::make_tuple(M, K, N, act_mode);
    auto it = ctx->mm_apps.find(key);
    if (it != ctx->mm_apps.end()) {
        return it->second.get();
    }
    auto app = std::make_unique<npu_app>();
    *app = ctx->mm_mgr->create_app();
    ctx->gemm_gen->generate_seq(
        app->seq(), M, K, N, 0, false,
        static_cast<Gemm::Activation_Type_t>(act_mode), 0, 0
    );
    app->update_ctrl_seq();
    auto* ptr = app.get();
    ctx->mm_apps.emplace(key, std::move(app));
    return ptr;
}

static npu_app* get_or_build_gemv_app(DeliNpuContext* ctx, uint32_t K, uint32_t N) {
    auto key = std::make_pair(K, N);
    auto it = ctx->gemv_apps.find(key);
    if (it != ctx->gemv_apps.end()) {
        return it->second.get();
    }
    // Same exact DMA schedule as LMHead::Impl::_generate_seq for a single chunk of size N (N % 1024 == 0, K % 256 == 0)
    static constexpr npu_tiles tiles[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t columns = 8;
    static constexpr uint32_t m = 32;
    static constexpr uint32_t cores = columns * 4; // 32
    static constexpr uint32_t a_block_size = 32 * 256 * 5 / 8 / 4; // 1280 uint32_t = 5120 bytes
    uint32_t blocks_per_row = K / 256;

    auto app = std::make_unique<npu_app>();
    *app = ctx->lm_head_mgr->create_app();
    npu_sequence& seq = *app->seq();
    seq.clear_cmds();
    seq.npu_preemption(0);

    // x_in: arg 2
    seq.npu_dma_memcpy_nd(
        sizeof(bf16), 2, MM2S, tiles[0], bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, K}, {0, 0, 0, 1}, -1, 0, false
    );

    // y_out: arg 0
    for (uint32_t col = 0; col < columns; col++) {
        uint32_t y_offset = 4 * m * col;
        seq.npu_dma_memcpy_nd(
            sizeof(bf16), 0, S2MM, tiles[col], bd_2, it_channel_0,
            {0, 0, 0, y_offset}, {1, 1, N / columns / 4 / m, 4 * m},
            {0, 0, columns * 4 * m, 1}, -1, 0, true
        );
    }

    // w_q4_1: arg 1
    uint32_t n_rounds = N / (m * cores);
    for (uint32_t round = 0; round < n_rounds; round++) {
        uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++) {
            seq.npu_dma_memcpy_nd(
                sizeof(uint32_t), 1, MM2S, tiles[col],
                static_cast<npu_bd_id>(bd_1 + bd_offset), it_channel_1,
                {0, 0, 0, (round * cores + col * 4) * a_block_size * blocks_per_row},
                {blocks_per_row, 4, 8, a_block_size / 8},
                {a_block_size, a_block_size * blocks_per_row, a_block_size / 8, 1},
                -1, 0, true
            );
        }
        if (round > 0) {
            for (uint32_t col = 0; col < columns; col++) {
                seq.npu_dma_wait(tiles[col], MM2S, it_channel_1);
            }
        }
    }
    for (uint32_t col = 0; col < columns; col++) {
        seq.npu_dma_wait(tiles[col], MM2S, it_channel_1);
    }
    for (uint32_t col = 0; col < columns; col++) {
        seq.npu_dma_wait(tiles[col], S2MM, it_channel_0);
    }
    seq.cmds2seq();
    app->update_ctrl_seq();

    auto* ptr = app.get();
    ctx->gemv_apps.emplace(key, std::move(app));
    return ptr;
}

extern "C" {

__declspec(dllexport) void* xdna2_open(
    const char* dequant_xclbin,
    const char* mm_xclbin,
    const char* lm_head_xclbin
) {
    try {
        auto* ctx = new DeliNpuContext();
        ctx->device = std::make_unique<xrt::device>(0u);
        ctx->mgr = std::make_unique<npu_xclbin_manager>(device_npu2, ctx->device.get(), false);
        ctx->gemm_gen = std::make_unique<Gemm>(ctx->dummy_cfg);

        if (dequant_xclbin && dequant_xclbin[0]) {
            ctx->dequant_mgr = ctx->mgr->register_xclbin(std::string(dequant_xclbin));
        }
        if (mm_xclbin && mm_xclbin[0]) {
            ctx->mm_mgr = ctx->mgr->register_xclbin(std::string(mm_xclbin));
        }
        if (lm_head_xclbin && lm_head_xclbin[0]) {
            ctx->lm_head_mgr = ctx->mgr->register_xclbin(std::string(lm_head_xclbin));
        }

        auto* any_mgr = ctx->mm_mgr ? ctx->mm_mgr : (ctx->lm_head_mgr ? ctx->lm_head_mgr : ctx->dequant_mgr);
        if (!any_mgr) {
            delete ctx;
            return nullptr;
        }
        ctx->alloc_app = std::make_unique<npu_app>();
        *ctx->alloc_app = any_mgr->create_app();
        return ctx;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_open] exception: " << e.what() << std::endl;
        return nullptr;
    } catch (...) {
        std::cerr << "[xdna2_open] unknown exception" << std::endl;
        return nullptr;
    }
}

__declspec(dllexport) void xdna2_close(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<DeliNpuContext*>(handle);
    ctx->dequant_apps.clear();
    ctx->mm_apps.clear();
    ctx->gemv_apps.clear();
    ctx->alloc_app.reset();
    ctx->mgr.reset();
    ctx->device.reset();
    delete ctx;
}

__declspec(dllexport) void* xdna2_alloc_u8(void* handle, size_t nbytes, void** out_ptr) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto* buf = new buffer<uint8_t>(ctx->alloc_app->create_bo_buffer<uint8_t>(nbytes));
        if (out_ptr) *out_ptr = buf->data();
        return buf;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_alloc_u8] exception: " << e.what() << std::endl;
        return nullptr;
    }
}

__declspec(dllexport) void xdna2_free_u8(void* buf_handle) {
    delete static_cast<buffer<uint8_t>*>(buf_handle);
}

__declspec(dllexport) void xdna2_sync_u8_to_device(void* buf_handle) {
    static_cast<buffer<uint8_t>*>(buf_handle)->sync_to_device();
}

__declspec(dllexport) void* xdna2_alloc_bf16(void* handle, size_t n_elems, void** out_ptr) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto* buf = new buffer<bf16>(ctx->alloc_app->create_bo_buffer<bf16>(n_elems));
        if (out_ptr) *out_ptr = buf->data();
        return buf;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_alloc_bf16] exception: " << e.what() << std::endl;
        return nullptr;
    }
}

__declspec(dllexport) void xdna2_free_bf16(void* buf_handle) {
    delete static_cast<buffer<bf16>*>(buf_handle);
}

__declspec(dllexport) void xdna2_sync_bf16_to_device(void* buf_handle) {
    static_cast<buffer<bf16>*>(buf_handle)->sync_to_device();
}

__declspec(dllexport) void xdna2_sync_bf16_from_device(void* buf_handle) {
    static_cast<buffer<bf16>*>(buf_handle)->sync_from_device();
}

__declspec(dllexport) int xdna2_run_dequant_q4_1(
    void* handle, uint32_t K, uint32_t N, void* w_out_bf16, void* qw_in_u8
) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto* app = get_or_build_dequant_app(ctx, K, N);
        auto& w_out = *static_cast<buffer<bf16>*>(w_out_bf16);
        auto& qw_in = *static_cast<buffer<uint8_t>*>(qw_in_u8);
        xrt::run r = app->create_run(w_out, qw_in);
        r.start();
        ert_cmd_state st = r.wait(std::chrono::milliseconds(30000));
        ctx->dequant_calls++;
        return (st == ERT_CMD_STATE_COMPLETED) ? 0 : static_cast<int>(st);
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_run_dequant_q4_1] exception: " << e.what() << std::endl;
        return -1;
    }
}

__declspec(dllexport) int xdna2_run_gemm_bf16(
    void* handle, uint32_t M, uint32_t K, uint32_t N, int act_mode,
    void* c_bf16, void* a_bf16, void* b_bf16
) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto* app = get_or_build_mm_app(ctx, M, K, N, act_mode);
        auto& c = *static_cast<buffer<bf16>*>(c_bf16);
        auto& a = *static_cast<buffer<bf16>*>(a_bf16);
        auto& b = *static_cast<buffer<bf16>*>(b_bf16);
        xrt::run r = app->create_run(c, a, b);
        r.start();
        ert_cmd_state st = r.wait(std::chrono::milliseconds(30000));
        ctx->mm_calls++;
        return (st == ERT_CMD_STATE_COMPLETED) ? 0 : static_cast<int>(st);
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_run_gemm_bf16] exception: " << e.what() << std::endl;
        return -1;
    }
}

__declspec(dllexport) int xdna2_run_gemv_q4_1(
    void* handle, uint32_t K, uint32_t N,
    void* y_bf16, void* w_q4_1_u8, void* x_bf16
) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto* app = get_or_build_gemv_app(ctx, K, N);
        auto& y = *static_cast<buffer<bf16>*>(y_bf16);
        auto& w = *static_cast<buffer<uint8_t>*>(w_q4_1_u8);
        auto& x = *static_cast<buffer<bf16>*>(x_bf16);
        ert_cmd_state st = (*app)(y, w, x);
        ctx->gemv_calls++;
        return (st == ERT_CMD_STATE_COMPLETED) ? 0 : static_cast<int>(st);
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_run_gemv_q4_1] exception: " << e.what() << std::endl;
        return -1;
    }
}

__declspec(dllexport) int xdna2_run_q4_1_multi_fast(
    void* handle,
    uint32_t M,
    uint32_t M_pad,
    uint32_t K,
    uint32_t n_proj,
    const uint32_t* N_arr,
    const int* act_modes,
    const uint16_t* x_bf16_in,
    uint16_t* const* y_bf16_outs,
    void* const* qw_in_bos,
    void* w_scratch_bf16,
    void* a_scratch_bf16,
    void* c_scratch_bf16
) {
    // Non-mechinterp fast path: copy & partial-sync input X[M, K] ONCE, then dispatch all n_proj
    // (dequant -> gemm -> partial sync_from -> memcpy Y[M, N]) inside a single native C++ call.
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto& w_out = *static_cast<buffer<bf16>*>(w_scratch_bf16);
        auto& a_buf = *static_cast<buffer<bf16>*>(a_scratch_bf16);
        auto& c_buf = *static_cast<buffer<bf16>*>(c_scratch_bf16);

        const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
        std::memcpy(a_buf.data(), x_bf16_in, x_bytes);
        a_buf.sync_to_device_range(x_bytes, 0);

        for (uint32_t i = 0; i < n_proj; ++i) {
            const uint32_t N = N_arr[i];
            const int act_mode = act_modes[i];
            auto& qw_in = *static_cast<buffer<uint8_t>*>(qw_in_bos[i]);

            auto* dq_app = get_or_build_dequant_app(ctx, K, N);
            {
                xrt::run r_dq = dq_app->create_run(w_out, qw_in);
                r_dq.start();
                ert_cmd_state st = r_dq.wait(std::chrono::milliseconds(30000));
                ctx->dequant_calls++;
                if (st != ERT_CMD_STATE_COMPLETED) return static_cast<int>(st);
            }

            auto* mm_app = get_or_build_mm_app(ctx, M_pad, K, N, act_mode);
            {
                xrt::run r_mm = mm_app->create_run(c_buf, a_buf, w_out);
                r_mm.start();
                ert_cmd_state st = r_mm.wait(std::chrono::milliseconds(30000));
                ctx->mm_calls++;
                if (st != ERT_CMD_STATE_COMPLETED) return static_cast<int>(st);
            }

            const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(uint16_t);
            c_buf.sync_from_device_range(y_bytes, 0);
            std::memcpy(y_bf16_outs[i], c_buf.data(), y_bytes);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_run_q4_1_multi_fast] exception: " << e.what() << std::endl;
        return -1;
    }
}

__declspec(dllexport) void xdna2_get_stats(
    void* handle, uint64_t* dequant_calls, uint64_t* mm_calls, uint64_t* gemv_calls
) {
    auto* ctx = static_cast<DeliNpuContext*>(handle);
    if (dequant_calls) *dequant_calls = ctx->dequant_calls;
    if (mm_calls) *mm_calls = ctx->mm_calls;
    if (gemv_calls) *gemv_calls = ctx->gemv_calls;
}

} // extern "C"
