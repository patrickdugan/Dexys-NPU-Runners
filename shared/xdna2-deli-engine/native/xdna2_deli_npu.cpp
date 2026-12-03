// xdna2_deli_npu.cpp — Direct AMD Ryzen AI XDNA2 (Strix Point) Deli-Sliced NPU Bridge
// Links against FastFlowLM's shipped lm_head.dll, nanbeige_npu.dll, gemm.dll, dequant.dll
// and system xrt_coreutil.dll to expose a minimal plain-C API for per-slice NPU execution.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <chrono>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

enum cache_flag_t : uint32_t {
    no_cache = 0x00,
    normal_cache = 0x02,
    aggressive_cache = 0x0e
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
    __declspec(dllimport) void rtp_write(npu_tiles tile, uint32_t addr, uint32_t val);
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
        int shm_control_packet_id = 15,
        bool submit_to_queue = true,
        int out_of_order_id = 0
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
    npu_app_manager* rtm2_mgr = nullptr;
    std::map<uint32_t, npu_app_manager*> gemv_q80_mgrs; // keyed by D (1024, 2048, 2560, 4096, 5120)

    std::unique_ptr<npu_app> alloc_app; // used purely for create_bo_buffer
    LM_Config dummy_cfg{};
    std::unique_ptr<Gemm> gemm_gen;
    uint8_t dummy_dequant_impl[64]{};

    // Cached compiled npu_app instances keyed by shape
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<npu_app>> dequant_apps;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, int>, std::unique_ptr<npu_app>> mm_apps;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<npu_app>> gemv_apps;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<npu_app>> gemv_q80_apps;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, int>, std::unique_ptr<npu_app>> rtm2_apps;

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

static npu_app* get_or_build_gemv_q80_app(DeliNpuContext* ctx, uint32_t D, uint32_t N) {
    // High-bandwidth dual-channel Q8_0 M=1 GEMV (Qwen3.5 / Qwen3.8 / Hy-Memory 216KB lm_head.xclbin)
    // Requires N % 1024 == 0 and D matching the registered xclbin's compiled hidden dim (1024/2048/2560/4096/5120).
    auto key = std::make_pair(D, N);
    auto it = ctx->gemv_q80_apps.find(key);
    if (it != ctx->gemv_q80_apps.end()) {
        return it->second.get();
    }
    auto mit = ctx->gemv_q80_mgrs.find(D);
    if (mit == ctx->gemv_q80_mgrs.end() || !mit->second) {
        return nullptr;
    }

    static constexpr npu_tiles ITs[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t COLS = 8;
    static constexpr uint32_t M_PER_COL = 32 * 4;        // 128 rows per column (4 cores x 32)
    static constexpr uint32_t M_PER_ROUND = M_PER_COL * COLS; // 1024 rows per round
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;

    const uint32_t rounds = N / M_PER_ROUND;
    const uint32_t lookahead = (rounds < 3u) ? rounds : 3u;
    // Q8_0: 8704 bytes per (32 x 256) block = 8.5 bits/weight -> (M_PER_COL * D * 17 / 16) bytes -> / 2 bf16 elems
    const size_t W_PER_COL = (static_cast<size_t>(M_PER_COL) * static_cast<size_t>(D) * 17 / 16) / sizeof(bf16);
    const size_t W_PER_ROUND = W_PER_COL * COLS;
    const size_t W_PER_STREAM = W_PER_COL / 2;

    auto app = std::make_unique<npu_app>();
    *app = mit->second->create_app();
    npu_sequence& seq = *app->seq();
    seq.clear_cmds();

    // x | rms_gamma (arg 2): 2 * D bf16 elements on IT0 channel 0 (packet id 0)
    seq.npu_dma_memcpy_nd(
        sizeof(bf16), 2, MM2S, ITs[0], bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, D * 2}, {0, 0, 0, 1},
        X_PKT_ID, 0, false, aggressive_cache
    );

    for (uint32_t r = 0; r < rounds; ++r) {
        const uint32_t bd_offset = (r % (lookahead + 1)) * 3;
        const auto bd_y = static_cast<npu_bd_id>(bd_1 + bd_offset);
        const auto bd_wa = static_cast<npu_bd_id>(bd_2 + bd_offset);
        const auto bd_wb = static_cast<npu_bd_id>(bd_3 + bd_offset);
        for (uint32_t col = 0; col < COLS; ++col) {
            const size_t w_col_offset = static_cast<size_t>(r) * W_PER_ROUND + static_cast<size_t>(col) * W_PER_COL;
            const uint32_t y_offset = r * M_PER_ROUND + col * M_PER_COL;
            seq.npu_dma_memcpy_nd(
                sizeof(bf16), 0, S2MM, ITs[col], bd_y, it_channel_0,
                {0, 0, 0, y_offset}, {1, 1, 1, M_PER_COL}, {0, 0, 0, 1},
                NO_PKT, 0, true, aggressive_cache
            );
            // Group a: cores 0 and 1 on channel 1
            seq.npu_dma_memcpy_nd(
                sizeof(bf16), 1, MM2S, ITs[col], bd_wa, it_channel_1,
                {0, 0, 0, static_cast<uint32_t>(w_col_offset)}, {1, 1, 1, static_cast<uint32_t>(W_PER_STREAM)},
                {0, 0, 0, 1}, NO_PKT, 0, false, aggressive_cache
            );
            // Group b: cores 2 and 3 on channel 0 (packet-switched on col 0 alongside x)
            seq.npu_dma_memcpy_nd(
                sizeof(bf16), 1, MM2S, ITs[col], bd_wb, it_channel_0,
                {0, 0, 0, static_cast<uint32_t>(w_col_offset + W_PER_STREAM)},
                {1, 1, 1, static_cast<uint32_t>(W_PER_STREAM)}, {0, 0, 0, 1},
                (col == 0) ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
            );
            if (r >= lookahead) {
                seq.npu_dma_wait(ITs[col], S2MM, it_channel_0);
            }
        }
    }
    for (uint32_t col = 0; col < COLS; ++col) {
        for (uint32_t i = 0; i < lookahead; ++i) {
            seq.npu_dma_wait(ITs[col], S2MM, it_channel_0);
        }
    }
    seq.cmds2seq();
    app->update_ctrl_seq();

    auto* ptr = app.get();
    ctx->gemv_q80_apps.emplace(key, std::move(app));
    return ptr;
}

// ---------------------------------------------------------------------------
// Fused Q4_K Dequant + BFP16 8x-MAC + Runtime-M (m=16..128) + GLU (mm_rtm2_glu.xclbin)
// ---------------------------------------------------------------------------
static inline npu_tiles rtm2_get_tile(uint32_t row, uint32_t col) {
    return static_cast<npu_tiles>((row << 4) | col);
}

static inline size_t q4k_bytes(size_t n_elems) {
    // 4736 bytes per 32x256=8192 elements (4.625 bits/weight)
    return (n_elems / 8192) * 4736;
}

struct Rtm2Geom { uint32_t blocks; uint32_t m; uint32_t covered; };

static inline Rtm2Geom rtm2_pick_geom(uint32_t rows) {
    Rtm2Geom g;
    g.blocks = (rows + 511) / 512;
    g.m = 16 * ((rows + g.blocks * 64 - 1) / (g.blocks * 64));
    g.covered = g.blocks * 4 * g.m;
    if (g.blocks * 512 - g.covered < 128) { g.m = 128; g.covered = g.blocks * 512; }
    return g;
}

static void rtm2_rearm(npu_sequence* seq, uint32_t m, uint32_t ymode) {
    static constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_LOCK_BASE = 0xC0000, MT_LOCK_STRIDE = 0x10;
    struct Ch { uint32_t ctrl; uint32_t start_bd; };
    static constexpr Ch MT_X_CH[] = {{0xA0600, 0}, {0xA0630, 2}};
    static constexpr Ch MT_Y_CH[] = {{0xA0608, 24}, {0xA0610, 6}, {0xA0618, 26}, {0xA0620, 8}, {0xA0638, 28}};
    static constexpr uint32_t MT_X_S2MM[] = {0, 1};
    static constexpr uint32_t MT_X_MM2S[] = {2, 3, 4, 5};
    static constexpr uint32_t MT_Y_S2MM[] = {6, 7, 8, 9, 24, 25, 26, 27};
    static constexpr uint32_t MT_Y_MM2S[] = {28, 29};
    static constexpr uint32_t MT_X_LOCKS[] = {0, 1, 2, 3, 4};
    static constexpr uint32_t MT_Y_LOCKS[] = {5, 6, 7, 8};
    static constexpr uint32_t MT_LOCK_INIT[] = {2, 0, 0, 0, 0};
    static constexpr uint32_t MT_Y_LOCK_INIT[] = {4, 4, 0, 0};
    static constexpr uint32_t MT_Y_S2MM_D2_PLAIN = (8u << 17) | 3u, MT_Y_S2MM_D2_GLU = (4u << 17) | 3u;
    static constexpr uint32_t MT_Y_MM2S_D0_PLAIN = 32u << 17, MT_Y_MM2S_D0_GLU = 16u << 17;
    auto bd_word = [](uint32_t bd, uint32_t word) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * word; };
    const bool glu = (ymode == 1);
    for (uint32_t col = 0; col < 8; ++col) {
        npu_tiles mt = rtm2_get_tile(1, col);
        const bool has_x = (col % 2) == 0;
        if (has_x) for (auto& c : MT_X_CH) seq->rtp_write(mt, c.ctrl, 2);
        for (auto& c : MT_Y_CH) seq->rtp_write(mt, c.ctrl, 2);
        if (has_x) for (uint32_t i = 0; i < 5; ++i) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_X_LOCKS[i], 63);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_X_LOCKS[i], MT_LOCK_INIT[i]);
        }
        for (uint32_t i = 0; i < 4; ++i) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_Y_LOCKS[i], 63);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_Y_LOCKS[i], MT_Y_LOCK_INIT[i]);
        }
        if (has_x) {
            for (uint32_t bd : MT_X_S2MM) seq->rtp_write(mt, bd_word(bd, 0), m * 256);
            for (uint32_t bd : MT_X_MM2S) seq->rtp_write(mt, bd_word(bd, 0), m * 128);
        }
        for (uint32_t bd : MT_Y_S2MM) {
            seq->rtp_write(mt, bd_word(bd, 0), glu ? m * 16 : m * 32);
            if (ymode != 0) seq->rtp_write(mt, bd_word(bd, 4), glu ? MT_Y_S2MM_D2_GLU : MT_Y_S2MM_D2_PLAIN);
        }
        for (uint32_t bd : MT_Y_MM2S) {
            seq->rtp_write(mt, bd_word(bd, 0), glu ? m * 64 : m * 128);
            if (ymode != 0) seq->rtp_write(mt, bd_word(bd, 2), glu ? MT_Y_MM2S_D0_GLU : MT_Y_MM2S_D0_PLAIN);
            seq->rtp_write(mt, bd_word(bd, 4), (m << 17) | 0x1F);
        }
        if (has_x) for (auto& c : MT_X_CH) { seq->rtp_write(mt, c.ctrl, 0); seq->rtp_write(mt, c.ctrl + 4, c.start_bd); }
        for (auto& c : MT_Y_CH) { seq->rtp_write(mt, c.ctrl, 0); seq->rtp_write(mt, c.ctrl + 4, c.start_bd); }
    }
}

static void rtm2_set_core_rows(npu_sequence* seq, uint32_t m) {
    static constexpr uint32_t CT_EVEN = 54784, CT_ODD = 61696;
    for (uint32_t row = 2; row < 6; ++row) {
        const uint32_t ctp = (row % 2 == 0) ? CT_EVEN : CT_ODD;
        for (uint32_t col = 0; col < 8; ++col) seq->rtp_write(rtm2_get_tile(row, col), ctp + 4, m / 16);
    }
}

static npu_app* get_or_build_rtm2_app(DeliNpuContext* ctx, uint32_t covered_rows, uint32_t Din, uint32_t Dout, int rtp_act) {
    auto key = std::make_tuple(covered_rows, Din, Dout, rtp_act);
    auto it = ctx->rtm2_apps.find(key);
    if (it != ctx->rtm2_apps.end()) return it->second.get();
    if (!ctx->rtm2_mgr) return nullptr;

    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t CT_EVEN = 54784, ACT_EVEN = 54848, CT_ODD = 61696, ACT_ODD = 61760;
    static constexpr uint32_t desired_k = 512, desired_n = 64, columns = 8;

    const Rtm2Geom g = rtm2_pick_geom(covered_rows);
    const uint32_t m = g.m;
    const uint32_t M_div_m = g.blocks;
    const uint32_t K_div_k = Din / desired_k;
    const uint32_t N_div_n = Dout / (desired_n * columns);
    const bool glu = (rtp_act == 3);
    const uint32_t Dy = glu ? (Dout / 2) : Dout;
    const uint32_t pass_cols = glu ? (desired_n * columns / 2) : (desired_n * columns);
    const uint32_t half_cols = pass_cols / 2;

    auto app = std::make_unique<npu_app>();
    *app = ctx->rtm2_mgr->create_app();
    npu_sequence* seq = app->seq();
    seq->clear_cmds();

    for (uint32_t row = 2; row < 6; ++row) {
        const bool even = (row % 2) == 0;
        const uint32_t ctp = even ? CT_EVEN : CT_ODD;
        const uint32_t atp = even ? ACT_EVEN : ACT_ODD;
        for (uint32_t col = 0; col < columns; ++col) {
            npu_tiles tile = rtm2_get_tile(row, col);
            seq->rtp_write(tile, ctp, K_div_k);
            seq->rtp_write(tile, atp, static_cast<uint32_t>(rtp_act));
        }
    }
    rtm2_set_core_rows(seq, m);
    if (glu) rtm2_rearm(seq, m, 1);
    else if (m != 128) rtm2_rearm(seq, m, 0);

    for (uint32_t i = 0; i < M_div_m; ++i) {
        for (uint32_t j = 0; j < N_div_n; ++j) {
            const uint32_t round = i * N_div_n + j;
            const uint32_t bd_offset = (round % 2) * 8;
            const uint32_t y_offset = (i * m * 4) * Dy + j * pass_cols;
            const uint32_t x_offset = (i * m * 4) * Din;
            const size_t w_offset = q4k_bytes(static_cast<size_t>(j) * desired_n * Din * columns);
            const size_t w_col_bytes = q4k_bytes(static_cast<size_t>(desired_n) * Din);

            auto y_bd_0 = static_cast<npu_bd_id>(0 + bd_offset);
            auto y_bd_1 = static_cast<npu_bd_id>(3 + bd_offset);
            auto x_bd   = static_cast<npu_bd_id>(1 + bd_offset);
            auto w_bd_0 = static_cast<npu_bd_id>(2 + bd_offset);
            auto w_bd_1 = static_cast<npu_bd_id>(4 + bd_offset);
            for (uint32_t col = 0; col < 4; ++col) {
                seq->npu_dma_memcpy_nd(
                    1, 2, MM2S, IT[col], w_bd_0, it_channel_1,
                    {0, 0, 0, static_cast<uint32_t>(w_offset + col * w_col_bytes)},
                    {1, 1, 1, static_cast<uint32_t>(w_col_bytes)},
                    {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(
                    1, 2, MM2S, IT[col + 4], w_bd_1, it_channel_1,
                    {0, 0, 0, static_cast<uint32_t>(w_offset + (col + 4) * w_col_bytes)},
                    {1, 1, 1, static_cast<uint32_t>(w_col_bytes)},
                    {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(
                    2, 0, S2MM, IT[col], y_bd_0, it_channel_0,
                    {0, 0, 0, y_offset + col * m * Dy},
                    {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(
                    2, 0, S2MM, IT[col + 4], y_bd_1, it_channel_0,
                    {0, 0, 0, y_offset + col * m * Dy + half_cols},
                    {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(
                    2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                    {0, 0, 0, x_offset + col * m * Din},
                    {1, K_div_k, m, desired_k}, {0, desired_k, Din, 1}, -1, 0, false);
            }
            if (round > 0) {
                for (int r = 0; r < 4; ++r) {
                    seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    if (glu) { rtm2_rearm(seq, 128, 2); rtm2_set_core_rows(seq, 128); }
    else if (m != 128) { rtm2_rearm(seq, 128, 0); rtm2_set_core_rows(seq, 128); }
    seq->cmds2seq();
    app->update_ctrl_seq();

    auto* ptr = app.get();
    ctx->rtm2_apps.emplace(key, std::move(app));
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
    ctx->gemv_q80_apps.clear();
    ctx->gemv_q80_mgrs.clear();
    ctx->rtm2_apps.clear();
    ctx->rtm2_mgr = nullptr;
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

__declspec(dllexport) void xdna2_sync_u8_to_device_range(void* buf_handle, size_t nbytes, size_t offset) {
    static_cast<buffer<uint8_t>*>(buf_handle)->sync_to_device_range(nbytes, offset);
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

__declspec(dllexport) int xdna2_register_gemv_q80(
    void* handle, uint32_t D, const char* xclbin_path
) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        if (!xclbin_path || !xclbin_path[0]) return -1;
        npu_app_manager* mgr = ctx->mgr->register_xclbin(std::string(xclbin_path));
        if (!mgr) return -2;
        ctx->gemv_q80_mgrs[D] = mgr;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_register_gemv_q80] exception: " << e.what() << std::endl;
        return -1;
    }
}

__declspec(dllexport) int xdna2_run_gemv_q80_multi(
    void* handle,
    uint32_t D,
    uint32_t n_proj,
    const uint32_t* N_arr,
    const uint16_t* x_2D_bf16_in,
    uint16_t* const* y_bf16_outs,
    void* const* qw_in_bos,
    void* x_scratch_bf16,
    void* y_scratch_bf16
) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto& x_buf = *static_cast<buffer<bf16>*>(x_scratch_bf16);
        auto& y_buf = *static_cast<buffer<bf16>*>(y_scratch_bf16);

        const size_t x_bytes = static_cast<size_t>(D) * 2 * sizeof(uint16_t);
        std::memcpy(x_buf.data(), x_2D_bf16_in, x_bytes);
        x_buf.sync_to_device_range(x_bytes, 0);

        for (uint32_t i = 0; i < n_proj; ++i) {
            const uint32_t N = N_arr[i];
            auto* app = get_or_build_gemv_q80_app(ctx, D, N);
            if (!app) return -3;
            auto& w_buf = *static_cast<buffer<uint8_t>*>(qw_in_bos[i]);
            xrt::run r = app->create_run(y_buf, w_buf, x_buf);
            r.start();
            ert_cmd_state st = r.wait(std::chrono::milliseconds(15000));
            ctx->gemv_calls++;
            if (st != ERT_CMD_STATE_COMPLETED) return static_cast<int>(st);
            const size_t y_bytes = static_cast<size_t>(N) * sizeof(uint16_t);
            y_buf.sync_from_device_range(y_bytes, 0);
            std::memcpy(y_bf16_outs[i], y_buf.data(), y_bytes);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_run_gemv_q80_multi] exception: " << e.what() << std::endl;
        return -1;
    }
}

__declspec(dllexport) int xdna2_register_rtm2(
    void* handle, const char* xclbin_path
) {
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        if (!xclbin_path || !xclbin_path[0]) return -1;
        npu_app_manager* mgr = ctx->mgr->register_xclbin(std::string(xclbin_path));
        if (!mgr) return -2;
        ctx->rtm2_mgr = mgr;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_register_rtm2] exception: " << e.what() << std::endl;
        return -1;
    }
}

__declspec(dllexport) int xdna2_run_q4k_rtm2_multi(
    void* handle,
    uint32_t M,
    uint32_t K,
    uint32_t n_proj,
    const uint32_t* N_arr,
    const int* act_modes,
    const uint16_t* x_bf16_in,
    uint16_t* const* y_bf16_outs,
    void* const* qw_q4k_bos,
    void* x_scratch_bf16,
    void* y_scratch_bf16
) {
    // Fused on-chip Q4_K dequant + BFP16 8x-MAC + runtime-M (64..512) + optional GLU (act_mode=3).
    // ZERO dequant.xclbin call, ZERO BF16 weight scratch DDR traffic, single partial input sync!
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto& x_buf = *static_cast<buffer<bf16>*>(x_scratch_bf16);
        auto& y_buf = *static_cast<buffer<bf16>*>(y_scratch_bf16);
        const Rtm2Geom g = rtm2_pick_geom(M);

        const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
        std::memcpy(x_buf.data(), x_bf16_in, x_bytes);
        x_buf.sync_to_device_range(x_bytes, 0);

        for (uint32_t i = 0; i < n_proj; ++i) {
            const uint32_t N = N_arr[i];
            const int act = act_modes[i];
            auto* app = get_or_build_rtm2_app(ctx, g.covered, K, N, act);
            if (!app) return -3;
            auto& w_buf = *static_cast<buffer<uint8_t>*>(qw_q4k_bos[i]);
            xrt::run r = app->create_run(y_buf, x_buf, w_buf);
            r.start();
            ert_cmd_state st = r.wait(std::chrono::milliseconds(15000));
            ctx->mm_calls++;
            if (st != ERT_CMD_STATE_COMPLETED) return static_cast<int>(st);
            const uint32_t Dy = (act == 3) ? (N / 2) : N;
            const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(Dy) * sizeof(uint16_t);
            y_buf.sync_from_device_range(y_bytes, 0);
            std::memcpy(y_bf16_outs[i], y_buf.data(), y_bytes);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_run_q4k_rtm2_multi] exception: " << e.what() << std::endl;
        return -1;
    }
}

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

} // extern "C"

static inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((man & 0x0400u) == 0) { man <<= 1; --exp; }
            man &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline void pack_row_256_to_q4k(
    const float* vals,
    uint32_t r,
    uint8_t* scales,
    uint8_t* mins,
    uint8_t* quants,
    uint16_t* S_out,
    uint16_t* M_out
) {
    float t[8], u[8], t_max = 0.0f, u_max = 0.0f;
    uint8_t q[256];
    for (uint32_t g = 0; g < 8; ++g) {
        const float* vg = vals + g * 32;
        float lo = vg[0], hi = vg[0];
        for (uint32_t e = 1; e < 32; ++e) {
            const float v = vg[e];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (lo > 0.0f) lo = 0.0f;
        t[g] = (hi - lo) * (1.0f / 15.0f);
        u[g] = -lo;
        if (t[g] > t_max) t_max = t[g];
        if (u[g] > u_max) u_max = u[g];
        const float inv = (t[g] > 0.0f) ? (1.0f / t[g]) : 0.0f;
        for (uint32_t e = 0; e < 32; ++e) {
            int qi = static_cast<int>((vg[e] - lo) * inv + 0.5f);
            q[g * 32 + e] = static_cast<uint8_t>(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
        }
    }
    const uint16_t S16 = f32_to_bf16_rn(t_max * (1.0f / 255.0f));
    const uint16_t M16 = f32_to_bf16_rn(-(u_max * (1.0f / 255.0f)));
    const float S_f = bf16_to_f32(S16);
    const float M_f = -bf16_to_f32(M16);
    const float inv_S = (S_f > 0.0f) ? (1.0f / S_f) : 0.0f;
    const float inv_M = (M_f > 0.0f) ? (1.0f / M_f) : 0.0f;
    S_out[r] = S16;
    M_out[r] = M16;
    for (uint32_t g = 0; g < 8; ++g) {
        int si = static_cast<int>(t[g] * inv_S + 0.5f);
        int mi = static_cast<int>(u[g] * inv_M + 0.5f);
        scales[g * 32 + r] = static_cast<uint8_t>(si < 0 ? 0 : (si > 255 ? 255 : si));
        mins[g * 32 + r]   = static_cast<uint8_t>(mi < 0 ? 0 : (mi > 255 ? 255 : mi));
    }
    const uint32_t r_half = r >> 1;
    const uint32_t shift = (r & 1u) << 2;
    if (shift == 0) {
        for (uint32_t c = 0; c < 256; ++c) quants[c * 16 + r_half] = q[c];
    } else {
        for (uint32_t c = 0; c < 256; ++c) quants[c * 16 + r_half] |= static_cast<uint8_t>(q[c] << 4);
    }
}

template <typename Fn>
static void parallel_for_blocks(uint32_t total, Fn&& fn) {
    uint32_t nt = std::thread::hardware_concurrency();
    if (nt == 0) nt = 4;
    if (nt > 8) nt = 8;
    if (total < 8 || nt <= 1) {
        fn(0, total);
        return;
    }
    if (nt > total) nt = total;
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    const uint32_t chunk = (total + nt - 1) / nt;
    for (uint32_t t = 1; t < nt; ++t) {
        const uint32_t s = t * chunk;
        const uint32_t e = (s + chunk < total) ? (s + chunk) : total;
        if (s < e) workers.emplace_back([&fn, s, e]() { fn(s, e); });
    }
    fn(0, (chunk < total) ? chunk : total);
    for (auto& w : workers) w.join();
}

extern "C" {

__declspec(dllexport) void xdna2_pack_q4k_from_fp32(
    uint8_t* dst_reordered,
    const float* w_fp32,
    uint32_t N,
    uint32_t K,
    uint32_t N_pad,
    uint32_t K_pad
) {
    const uint32_t rb = N_pad / 32;
    const uint32_t cb = K_pad / 256;
    constexpr size_t BLK = 4736;

    parallel_for_blocks(rb, [&](uint32_t br_s, uint32_t br_e) {
        float vals[256];
        for (uint32_t br = br_s; br < br_e; ++br) {
            for (uint32_t bc = 0; bc < cb; ++bc) {
                const size_t dst_idx = (static_cast<size_t>(br / 2) * 2 * cb + static_cast<size_t>(bc) * 2 + (br & 1u)) * BLK;
                uint8_t* blk = dst_reordered + dst_idx;
                uint8_t* scales = blk;
                uint8_t* mins   = blk + 256;
                uint8_t* quants = blk + 512;
                uint16_t* S_out = reinterpret_cast<uint16_t*>(blk + 512 + 4096);
                uint16_t* M_out = S_out + 32;
                const uint32_t c0 = bc * 256;

                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t row = br * 32 + r;
                    if (row >= N) {
                        std::memset(vals, 0, sizeof(vals));
                    } else {
                        const float* src = w_fp32 + static_cast<size_t>(row) * K;
                        if (c0 + 256 <= K) {
                            std::memcpy(vals, src + c0, 256 * sizeof(float));
                        } else {
                            for (uint32_t c = 0; c < 256; ++c) vals[c] = (c0 + c < K) ? src[c0 + c] : 0.0f;
                        }
                    }
                    pack_row_256_to_q4k(vals, r, scales, mins, quants, S_out, M_out);
                }
            }
        }
    });
}

static const float* get_ue4m3_lut() {
    static float lut[256];
    static bool init = false;
    if (!init) {
        for (int x = 0; x < 256; ++x) {
            if (x == 0 || x == 0x7F) {
                lut[x] = 0.0f;
            } else {
                int exp = (x >> 3) & 0xF;
                int man = x & 0x7;
                double raw = (exp == 0) ? std::ldexp(static_cast<double>(man), -9)
                                        : std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - 7);
                lut[x] = static_cast<float>(raw * 0.5);
            }
        }
        init = true;
    }
    return lut;
}

__declspec(dllexport) int xdna2_pack_ggml_to_q4k(
    uint8_t* dst_reordered,
    const uint8_t* raw_ggml,
    int ggml_type,
    float tensor_scale,
    uint32_t N,
    uint32_t K,
    uint32_t N_pad,
    uint32_t K_pad
) {
    // Direct multi-threaded GGML (NVFP4=40, Q8_0=8, Q5_K=13, Q4_K=12) -> FLM Q4_K (4736 B/tile).
    // Zero intermediate FP32 matrix allocation; operates strictly on 1 KB L1 stack buffer per row!
    static constexpr float KVAL_FP4[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f
    };
    const float* ue4m3 = get_ue4m3_lut();

    size_t row_bytes = 0;
    if (ggml_type == 40)      row_bytes = (K / 64) * 36;   // NVFP4
    else if (ggml_type == 8)  row_bytes = (K / 32) * 34;   // Q8_0
    else if (ggml_type == 13) row_bytes = (K / 256) * 176; // Q5_K
    else if (ggml_type == 12) row_bytes = (K / 256) * 144; // Q4_K
    else return -1;

    const uint32_t rb = N_pad / 32;
    const uint32_t cb = K_pad / 256;
    constexpr size_t BLK = 4736;

    parallel_for_blocks(rb, [&](uint32_t br_s, uint32_t br_e) {
        float vals[256];
        for (uint32_t br = br_s; br < br_e; ++br) {
            for (uint32_t bc = 0; bc < cb; ++bc) {
                const size_t dst_idx = (static_cast<size_t>(br / 2) * 2 * cb + static_cast<size_t>(bc) * 2 + (br & 1u)) * BLK;
                uint8_t* blk = dst_reordered + dst_idx;
                uint8_t* scales = blk;
                uint8_t* mins   = blk + 256;
                uint8_t* quants = blk + 512;
                uint16_t* S_out = reinterpret_cast<uint16_t*>(blk + 512 + 4096);
                uint16_t* M_out = S_out + 32;
                const uint32_t c0 = bc * 256;

                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t row = br * 32 + r;
                    std::memset(vals, 0, sizeof(vals));
                    if (row < N && c0 < K) {
                        const uint8_t* rptr = raw_ggml + static_cast<size_t>(row) * row_bytes;
                        const uint32_t valid = (c0 + 256 <= K) ? 256 : (K - c0);
                        if (ggml_type == 40) {
                            // NVFP4: 64 elems per 36-byte block (4 sub-blocks of 16)
                            const uint32_t nblk = valid / 64;
                            const uint8_t* bp = rptr + (c0 / 64) * 36;
                            for (uint32_t b = 0; b < nblk; ++b, bp += 36) {
                                float* vo = vals + b * 64;
                                for (uint32_t sb = 0; sb < 4; ++sb) {
                                    const float d = ue4m3[bp[sb]] * tensor_scale;
                                    const uint8_t* qs = bp + 4 + sb * 8;
                                    float* vs = vo + sb * 16;
                                    for (uint32_t i = 0; i < 8; ++i) {
                                        const uint8_t qbyte = qs[i];
                                        vs[i]     = KVAL_FP4[qbyte & 0x0Fu] * d;
                                        vs[i + 8] = KVAL_FP4[qbyte >> 4]    * d;
                                    }
                                }
                            }
                        } else if (ggml_type == 8) {
                            // Q8_0: 32 elems per 34-byte block
                            const uint32_t nblk = valid / 32;
                            const uint8_t* bp = rptr + (c0 / 32) * 34;
                            for (uint32_t b = 0; b < nblk; ++b, bp += 34) {
                                uint16_t dh;
                                std::memcpy(&dh, bp, 2);
                                const float d = fp16_to_f32(dh) * tensor_scale;
                                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                                float* vo = vals + b * 32;
                                for (uint32_t i = 0; i < 32; ++i) vo[i] = static_cast<float>(qs[i]) * d;
                            }
                        } else if (ggml_type == 13 || ggml_type == 12) {
                            // Q5_K (176 B) or Q4_K (144 B): 256 elems per block (valid == 256)
                            const size_t bsz = (ggml_type == 13) ? 176 : 144;
                            const uint8_t* bp = rptr + (c0 / 256) * bsz;
                            uint16_t dh, dmh;
                            std::memcpy(&dh, bp, 2);
                            std::memcpy(&dmh, bp + 2, 2);
                            const float d = fp16_to_f32(dh) * tensor_scale;
                            const float dmin = fp16_to_f32(dmh) * tensor_scale;
                            const uint8_t* scb = bp + 4;
                            uint8_t sc[8], mn[8];
                            for (int j = 0; j < 4; ++j) {
                                sc[j]     = scb[j] & 63;
                                mn[j]     = scb[j + 4] & 63;
                                sc[j + 4] = (scb[j + 8] & 0x0F) | ((scb[j] >> 6) << 4);
                                mn[j + 4] = (scb[j + 8] >> 4)   | ((scb[j + 4] >> 6) << 4);
                            }
                            if (ggml_type == 13) {
                                const uint8_t* qh = bp + 16;
                                const uint8_t* qs = bp + 48;
                                for (int j = 0; j < 4; ++j) {
                                    const float d1 = d * sc[2 * j], m1 = dmin * mn[2 * j];
                                    const float d2 = d * sc[2 * j + 1], m2 = dmin * mn[2 * j + 1];
                                    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j));
                                    const uint8_t u2 = static_cast<uint8_t>(1u << (2 * j + 1));
                                    const uint8_t* qj = qs + j * 32;
                                    float* v1 = vals + (2 * j) * 32;
                                    float* v2 = vals + (2 * j + 1) * 32;
                                    for (int i = 0; i < 32; ++i) {
                                        const int qlo = (qj[i] & 0x0F) + ((qh[i] & u1) ? 16 : 0);
                                        const int qhi = (qj[i] >> 4)   + ((qh[i] & u2) ? 16 : 0);
                                        v1[i] = d1 * qlo - m1;
                                        v2[i] = d2 * qhi - m2;
                                    }
                                }
                            } else {
                                const uint8_t* qs = bp + 16;
                                for (int j = 0; j < 4; ++j) {
                                    const float d1 = d * sc[2 * j], m1 = dmin * mn[2 * j];
                                    const float d2 = d * sc[2 * j + 1], m2 = dmin * mn[2 * j + 1];
                                    const uint8_t* qj = qs + j * 32;
                                    float* v1 = vals + (2 * j) * 32;
                                    float* v2 = vals + (2 * j + 1) * 32;
                                    for (int i = 0; i < 32; ++i) {
                                        v1[i] = d1 * (qj[i] & 0x0F) - m1;
                                        v2[i] = d2 * (qj[i] >> 4)   - m2;
                                    }
                                }
                            }
                        }
                    }
                    pack_row_256_to_q4k(vals, r, scales, mins, quants, S_out, M_out);
                }
            }
        }
    });
    return 0;
}

__declspec(dllexport) void xdna2_convert_q4_1_reordered_to_q4k(
    uint8_t* dst_q4k,
    const uint8_t* src_q4_1,
    uint32_t N,
    uint32_t K,
    uint32_t N_pad
) {
    // Direct multi-threaded tile conversion: reordered Q4_1 (5120B/tile) -> reordered Q4_K (4736B/tile).
    const uint32_t rb = N / 32;
    const uint32_t rb_pad = N_pad / 32;
    const uint32_t cb = K / 256;
    constexpr size_t BLK_Q41 = 5120;
    constexpr size_t BLK_Q4K = 4736;

    parallel_for_blocks(rb_pad, [&](uint32_t br_s, uint32_t br_e) {
        for (uint32_t br = br_s; br < br_e; ++br) {
            for (uint32_t bc = 0; bc < cb; ++bc) {
                const size_t dst_idx = (static_cast<size_t>(br / 2) * 2 * cb + static_cast<size_t>(bc) * 2 + (br & 1u)) * BLK_Q4K;
                uint8_t* dst = dst_q4k + dst_idx;
                if (br >= rb) {
                    std::memset(dst, 0, BLK_Q4K);
                    continue;
                }
                const size_t src_idx = (static_cast<size_t>(br / 2) * 2 * cb + static_cast<size_t>(bc) * 2 + (br & 1u)) * BLK_Q41;
                const uint8_t* src = src_q4_1 + src_idx;
                const uint16_t* d_in = reinterpret_cast<const uint16_t*>(src);
                const uint16_t* m_in = reinterpret_cast<const uint16_t*>(src + 512);
                const uint8_t*  q_in = src + 1024;

                uint8_t* scales = dst;
                uint8_t* mins   = dst + 256;
                uint8_t* quants = dst + 512;
                uint16_t* S_out = reinterpret_cast<uint16_t*>(dst + 512 + 4096);
                uint16_t* M_out = S_out + 32;

                for (uint32_t r = 0; r < 32; ++r) {
                    float t[8], u[8], t_max = 0.0f, u_max = 0.0f;
                    uint8_t q_row[256];
                    const uint32_t rp = r >> 4;
                    const uint32_t local_r = r & 15u;
                    const uint32_t byte_i = local_r >> 1;
                    const uint32_t nib_sh = (local_r & 1u) << 2;
                    const uint8_t* q_base = q_in + rp * (256 * 8);
                    for (uint32_t c = 0; c < 256; ++c) {
                        q_row[c] = (q_base[c * 8 + byte_i] >> nib_sh) & 0x0Fu;
                    }

                    for (uint32_t g = 0; g < 8; ++g) {
                        float dg = bf16_to_f32(d_in[g * 32 + r]);
                        float mg = bf16_to_f32(m_in[g * 32 + r]);
                        if (mg > 0.0f) {
                            float hi = mg + 15.0f * dg;
                            float new_d = hi * (1.0f / 15.0f);
                            float inv = (new_d > 0.0f) ? (1.0f / new_d) : 0.0f;
                            for (uint32_t e = 0; e < 32; ++e) {
                                float wv = static_cast<float>(q_row[g * 32 + e]) * dg + mg;
                                int qi = static_cast<int>(wv * inv + 0.5f);
                                q_row[g * 32 + e] = static_cast<uint8_t>(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
                            }
                            dg = new_d;
                            mg = 0.0f;
                        }
                        t[g] = dg;
                        u[g] = -mg;
                        if (t[g] > t_max) t_max = t[g];
                        if (u[g] > u_max) u_max = u[g];
                    }

                    const uint16_t S16 = f32_to_bf16_rn(t_max * (1.0f / 255.0f));
                    const uint16_t M16 = f32_to_bf16_rn(-(u_max * (1.0f / 255.0f)));
                    const float S_f = bf16_to_f32(S16);
                    const float M_f = -bf16_to_f32(M16);
                    const float inv_S = (S_f > 0.0f) ? (1.0f / S_f) : 0.0f;
                    const float inv_M = (M_f > 0.0f) ? (1.0f / M_f) : 0.0f;
                    S_out[r] = S16;
                    M_out[r] = M16;
                    for (uint32_t g = 0; g < 8; ++g) {
                        int si = static_cast<int>(t[g] * inv_S + 0.5f);
                        int mi = static_cast<int>(u[g] * inv_M + 0.5f);
                        scales[g * 32 + r] = static_cast<uint8_t>(si < 0 ? 0 : (si > 255 ? 255 : si));
                        mins[g * 32 + r]   = static_cast<uint8_t>(mi < 0 ? 0 : (mi > 255 ? 255 : mi));
                    }
                    const uint32_t r_half = r >> 1;
                    const uint32_t shift = (r & 1u) << 2;
                    if (shift == 0) {
                        for (uint32_t c = 0; c < 256; ++c) quants[c * 16 + r_half] = q_row[c];
                    } else {
                        for (uint32_t c = 0; c < 256; ++c) quants[c * 16 + r_half] |= static_cast<uint8_t>(q_row[c] << 4);
                    }
                }
            }
        }
    });
}

} // extern "C"

// ---------------------------------------------------------------------------
// Persistent low-overhead C++ worker pool (sleeps on CV when idle, 0% CPU!)
// Used for batched B>=8 AVX2 host ops (GQA decode, RMSNorm/L2Norm, BF16 top-k).
// ---------------------------------------------------------------------------
class MiniThreadPool {
public:
    explicit MiniThreadPool(uint32_t n_threads) {
        if (n_threads < 1) n_threads = 1;
        n_workers_ = n_threads - 1;
        for (uint32_t i = 0; i < n_workers_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }
    ~MiniThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }
    template <typename Fn>
    void parallel_for(uint32_t total, uint32_t min_per_thread, Fn&& fn) {
        const uint32_t max_t = n_workers_ + 1;
        if (total <= min_per_thread || max_t <= 1) {
            fn(0, total);
            return;
        }
        uint32_t active = (total + min_per_thread - 1) / min_per_thread;
        if (active > max_t) active = max_t;
        if (active <= 1) {
            fn(0, total);
            return;
        }
        const uint32_t chunk = (total + active - 1) / active;
        std::function<void(uint32_t, uint32_t)> task = [&](uint32_t s, uint32_t e) { fn(s, e); };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &task;
            cur_total_ = total;
            cur_chunk_ = chunk;
            cur_active_ = active - 1;
            done_count_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_start_.notify_all();
        // Caller runs slice 0
        fn(0, (chunk < total) ? chunk : total);
        // Wait for active - 1 workers
        if (done_count_.load(std::memory_order_acquire) < active - 1) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return done_count_.load(std::memory_order_acquire) >= active - 1; });
        }
    }

private:
    void worker_loop(uint32_t idx) {
        uint64_t my_gen = 0;
        while (true) {
            std::function<void(uint32_t, uint32_t)>* fn = nullptr;
            uint32_t s = 0, e = 0;
            bool run = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_ != my_gen; });
                my_gen = gen_;
                if (stop_) return;
                if (idx < cur_active_) {
                    fn = cur_fn_;
                    s = (idx + 1) * cur_chunk_;
                    e = (s + cur_chunk_ < cur_total_) ? (s + cur_chunk_) : cur_total_;
                    run = true;
                }
            }
            if (run) {
                if (s < e) (*fn)(s, e);
                const uint32_t prev = done_count_.fetch_add(1, std::memory_order_acq_rel);
                if (prev + 1 >= cur_active_) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t n_workers_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_, cv_done_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    std::function<void(uint32_t, uint32_t)>* cur_fn_ = nullptr;
    uint32_t cur_total_ = 0, cur_chunk_ = 0, cur_active_ = 0;
    std::atomic<uint32_t> done_count_{0};
};

static MiniThreadPool& get_host_pool() {
    static MiniThreadPool pool([]() {
        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 8;
        return hw > 8 ? 8u : hw;
    }());
    return pool;
}

static inline float fast_dot_f32(const float* __restrict a, const float* __restrict b, uint32_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline void fast_axpy_f32(float* __restrict dst, const float* __restrict src, float w, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) dst[i] += w * src[i];
}

extern "C" {

__declspec(dllexport) void xdna2_rmsnorm_f32_to_bf16(
    uint16_t* out_bf16,
    const float* x_f32,
    const float* w_f32,
    uint32_t M,
    uint32_t H,
    float eps
) {
    get_host_pool().parallel_for(M, 4, [&](uint32_t m0, uint32_t m1) {
        for (uint32_t m = m0; m < m1; ++m) {
            const float* xr = x_f32 + static_cast<size_t>(m) * H;
            uint16_t* yr = out_bf16 + static_cast<size_t>(m) * H;
            float ss = fast_dot_f32(xr, xr, H);
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
            for (uint32_t i = 0; i < H; ++i) yr[i] = f32_to_bf16_rn(xr[i] * inv * w_f32[i]);
        }
    });
}

__declspec(dllexport) void xdna2_add_bf16_and_rmsnorm(
    float* resid_f32,
    const uint16_t* delta_bf16,
    const float* next_norm_w,
    uint16_t* out_bf16,
    uint32_t M,
    uint32_t H,
    float eps
) {
    get_host_pool().parallel_for(M, 4, [&](uint32_t m0, uint32_t m1) {
        for (uint32_t m = m0; m < m1; ++m) {
            float* rr = resid_f32 + static_cast<size_t>(m) * H;
            const uint16_t* dr = delta_bf16 + static_cast<size_t>(m) * H;
            float ss = 0.0f;
            for (uint32_t i = 0; i < H; ++i) {
                float v = rr[i] + bf16_to_f32(dr[i]);
                rr[i] = v;
                ss += v * v;
            }
            if (next_norm_w && out_bf16) {
                uint16_t* yr = out_bf16 + static_cast<size_t>(m) * H;
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
                for (uint32_t i = 0; i < H; ++i) yr[i] = f32_to_bf16_rn(rr[i] * inv * next_norm_w[i]);
            }
        }
    });
}

__declspec(dllexport) void xdna2_l2norm_f32_to_bf16(
    float* x_f32,
    uint16_t* out_bf16,
    uint32_t M,
    uint32_t H,
    int inplace_f32
) {
    get_host_pool().parallel_for(M, 4, [&](uint32_t m0, uint32_t m1) {
        for (uint32_t m = m0; m < m1; ++m) {
            float* xr = x_f32 + static_cast<size_t>(m) * H;
            uint16_t* yr = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * H) : nullptr;
            const float inv = 1.0f / std::sqrt(fast_dot_f32(xr, xr, H) + 1e-6f);
            for (uint32_t i = 0; i < H; ++i) {
                const float v = xr[i] * inv;
                if (inplace_f32) xr[i] = v;
                if (yr) yr[i] = f32_to_bf16_rn(v);
            }
        }
    });
}

__declspec(dllexport) void xdna2_dory_interp_l2norm(
    float* h_f32,
    const uint16_t* delta_bf16,
    const float* rate_f32,
    uint16_t* out_bf16,
    uint32_t M,
    uint32_t H,
    int norm_next
) {
    // Dory nGPT: delta_n = L2Norm(delta_bf16); h = h + rate * (delta_n - h);
    // if norm_next: h = L2Norm(h) and write BF16 to out_bf16.
    get_host_pool().parallel_for(M, 4, [&](uint32_t m0, uint32_t m1) {
        for (uint32_t m = m0; m < m1; ++m) {
            float* hr = h_f32 + static_cast<size_t>(m) * H;
            const uint16_t* dr = delta_bf16 + static_cast<size_t>(m) * H;
            float ds = 0.0f;
            for (uint32_t i = 0; i < H; ++i) {
                float d = bf16_to_f32(dr[i]);
                ds += d * d;
            }
            const float inv_d = 1.0f / std::sqrt(ds + 1e-6f);
            float hs = 0.0f;
            for (uint32_t i = 0; i < H; ++i) {
                float dn = bf16_to_f32(dr[i]) * inv_d;
                float v = hr[i] + rate_f32[i] * (dn - hr[i]);
                hr[i] = v;
                hs += v * v;
            }
            if (norm_next) {
                const float inv_h = 1.0f / std::sqrt(hs + 1e-6f);
                uint16_t* yr = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * H) : nullptr;
                for (uint32_t i = 0; i < H; ++i) {
                    float v = hr[i] * inv_h;
                    hr[i] = v;
                    if (yr) yr[i] = f32_to_bf16_rn(v);
                }
            }
        }
    });
}

__declspec(dllexport) void xdna2_dory_silu_l2norm(
    uint16_t* out_bf16,
    const uint16_t* gate_bf16,
    uint32_t gate_stride,
    const uint16_t* up_bf16,
    uint32_t up_stride,
    const float* suv_gate,
    const float* suv_up,
    uint32_t M,
    uint32_t I
) {
    // Dory MLP activation: mlp_in = L2Norm(silu(gate * suv_gate) * (up * suv_up)) -> BF16
    get_host_pool().parallel_for(M, 4, [&](uint32_t m0, uint32_t m1) {
        std::vector<float> tmp(I);
        for (uint32_t m = m0; m < m1; ++m) {
            const uint16_t* gr = gate_bf16 + static_cast<size_t>(m) * gate_stride;
            const uint16_t* ur = up_bf16 + static_cast<size_t>(m) * up_stride;
            float ss = 0.0f;
            for (uint32_t i = 0; i < I; ++i) {
                float g = bf16_to_f32(gr[i]) * suv_gate[i];
                float sig = 1.0f / (1.0f + std::exp(-g));
                float v = (g * sig) * (bf16_to_f32(ur[i]) * suv_up[i]);
                tmp[i] = v;
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss + 1e-6f);
            uint16_t* yr = out_bf16 + static_cast<size_t>(m) * I;
            for (uint32_t i = 0; i < I; ++i) yr[i] = f32_to_bf16_rn(tmp[i] * inv);
        }
    });
}

__declspec(dllexport) void xdna2_fused_gqa_decode(
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t D,
    uint32_t max_len,
    const uint16_t* q_bf16, uint32_t q_stride,
    const uint16_t* k_bf16, uint32_t k_stride,
    const uint16_t* v_bf16, uint32_t v_stride,
    const float* cos_pos,   // [B, D]
    const float* sin_pos,   // [B, D]
    const float* q_scale,   // optional [Hq * D] (Dory sqk)
    int l2_norm_qk,         // 1 for Dory, 0 for Nanbeige
    float* k_cache,         // [B, Hkv, max_len, D]
    float* v_cache,         // [B, Hkv, max_len, D]
    const int32_t* write_pos,  // [B] index for current token (0..max_len-1)
    const int32_t* start_pos,  // [B] first attended index (0..write_pos[b])
    int should_write,       // 1 = store K/V to cache; 0 = attend without modifying cache
    float attn_scale,
    const uint16_t* g_bf16, uint32_t g_stride,  // optional Dory attn gate [B, Hq*D]
    const float* gate_scale,                    // optional Dory s_gate [Hq*D]
    uint16_t* out_bf16      // [B, Hq * D] output in BF16 (ready for o_proj on NPU!)
) {
    // Ultra-fast multi-threaded AVX2 fused RoPE + KV-Append + GQA Attention + optional Dory Gate&L2Norm.
    // Eliminates ~2000ms of PyTorch 5D matmul/cast/RoPE overhead at B=256 -> ~8-15ms!
    const uint32_t G = Hq / Hkv;
    const uint32_t half_D = D / 2;
    const uint32_t HD = Hq * D;

    get_host_pool().parallel_for(B, 2, [&](uint32_t b0, uint32_t b1) {
        std::vector<float> scores;
        std::vector<float> q_rot(D);
        std::vector<float> k_cur(D);
        std::vector<float> v_cur(D);
        std::vector<float> acc_all(HD);

        for (uint32_t b = b0; b < b1; ++b) {
            const int32_t wpos = write_pos[b];
            const int32_t spos = start_pos[b];
            const uint32_t seq_len = static_cast<uint32_t>(wpos - spos + 1);
            if (scores.size() < seq_len) scores.resize(seq_len);

            const float* cb = cos_pos + static_cast<size_t>(b) * D;
            const float* sb = sin_pos + static_cast<size_t>(b) * D;
            const uint16_t* qb_row = q_bf16 + static_cast<size_t>(b) * q_stride;
            const uint16_t* kb_row = k_bf16 + static_cast<size_t>(b) * k_stride;
            const uint16_t* vb_row = v_bf16 + static_cast<size_t>(b) * v_stride;

            for (uint32_t hkv = 0; hkv < Hkv; ++hkv) {
                const uint16_t* kh = kb_row + hkv * D;
                const uint16_t* vh = vb_row + hkv * D;
                float k_ss = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float kv = bf16_to_f32(kh[d]);
                    k_cur[d] = kv;
                    k_ss += kv * kv;
                    v_cur[d] = bf16_to_f32(vh[d]);
                }
                if (l2_norm_qk) {
                    const float inv_k = 1.0f / std::sqrt(k_ss + 1e-6f);
                    for (uint32_t d = 0; d < D; ++d) k_cur[d] *= inv_k;
                }
                // In-place RoPE on k_cur
                for (uint32_t d = 0; d < half_D; ++d) {
                    const float k0 = k_cur[d], k1 = k_cur[d + half_D];
                    k_cur[d]          = k0 * cb[d]          - k1 * sb[d];
                    k_cur[d + half_D] = k1 * cb[d + half_D] + k0 * sb[d + half_D];
                }

                float* kc_base = k_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_len * D;
                float* vc_base = v_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_len * D;
                if (should_write) {
                    std::memcpy(kc_base + static_cast<size_t>(wpos) * D, k_cur.data(), D * sizeof(float));
                    std::memcpy(vc_base + static_cast<size_t>(wpos) * D, v_cur.data(), D * sizeof(float));
                }

                for (uint32_t g = 0; g < G; ++g) {
                    const uint32_t hq = hkv * G + g;
                    const uint16_t* qh = qb_row + hq * D;
                    float q_ss = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        float qv = bf16_to_f32(qh[d]);
                        q_rot[d] = qv;
                        q_ss += qv * qv;
                    }
                    if (l2_norm_qk) {
                        const float inv_q = 1.0f / std::sqrt(q_ss + 1e-6f);
                        for (uint32_t d = 0; d < D; ++d) q_rot[d] *= inv_q;
                    }
                    for (uint32_t d = 0; d < half_D; ++d) {
                        const float q0 = q_rot[d], q1 = q_rot[d + half_D];
                        q_rot[d]          = q0 * cb[d]          - q1 * sb[d];
                        q_rot[d + half_D] = q1 * cb[d + half_D] + q0 * sb[d + half_D];
                    }
                    if (q_scale) {
                        const float* qs = q_scale + hq * D;
                        for (uint32_t d = 0; d < D; ++d) q_rot[d] *= qs[d];
                    }

                    // Attention scores over t in [spos .. wpos]
                    float max_s = -1e30f;
                    const uint32_t hist_len = static_cast<uint32_t>(wpos - spos);
                    for (uint32_t t = 0; t < hist_len; ++t) {
                        const float* kt = kc_base + static_cast<size_t>(spos + t) * D;
                        float s = fast_dot_f32(q_rot.data(), kt, D) * attn_scale;
                        scores[t] = s;
                        if (s > max_s) max_s = s;
                    }
                    // Current token score (uses k_cur directly so should_write=0 is exact too!)
                    {
                        float s = fast_dot_f32(q_rot.data(), k_cur.data(), D) * attn_scale;
                        scores[hist_len] = s;
                        if (s > max_s) max_s = s;
                    }

                    // Softmax
                    float sum_e = 0.0f;
                    for (uint32_t t = 0; t <= hist_len; ++t) {
                        float e = std::exp(scores[t] - max_s);
                        scores[t] = e;
                        sum_e += e;
                    }
                    const float inv_e = 1.0f / sum_e;

                    // Weighted sum over V
                    float* dst = acc_all.data() + hq * D;
                    std::memset(dst, 0, D * sizeof(float));
                    for (uint32_t t = 0; t < hist_len; ++t) {
                        const float* vt = vc_base + static_cast<size_t>(spos + t) * D;
                        fast_axpy_f32(dst, vt, scores[t] * inv_e, D);
                    }
                    fast_axpy_f32(dst, v_cur.data(), scores[hist_len] * inv_e, D);
                }
            }

            uint16_t* ob = out_bf16 + static_cast<size_t>(b) * HD;
            if (g_bf16 && gate_scale) {
                // Dory fused output gate + L2Norm -> BF16
                const uint16_t* gb = g_bf16 + static_cast<size_t>(b) * g_stride;
                float ss = 0.0f;
                for (uint32_t i = 0; i < HD; ++i) {
                    float gv = bf16_to_f32(gb[i]) * gate_scale[i];
                    float sig = 1.0f / (1.0f + std::exp(-gv));
                    float v = acc_all[i] * sig;
                    acc_all[i] = v;
                    ss += v * v;
                }
                const float inv = 1.0f / std::sqrt(ss + 1e-6f);
                for (uint32_t i = 0; i < HD; ++i) ob[i] = f32_to_bf16_rn(acc_all[i] * inv);
            } else {
                for (uint32_t i = 0; i < HD; ++i) ob[i] = f32_to_bf16_rn(acc_all[i]);
            }
        }
    });
}

__declspec(dllexport) int xdna2_run_q4k_rtm2_lm_head_topk(
    void* handle,
    uint32_t M,
    uint32_t K,
    uint32_t n_chunks,
    const uint32_t* chunk_r0,
    const uint32_t* chunk_nr,
    const uint32_t* chunk_npad,
    void* const* chunk_bos,
    const uint16_t* x_bf16_in,
    void* x_scratch_bf16,
    void* y_scratch_bf16,
    uint32_t top_k,
    float logit_scale,
    const float* logit_scale_vec,  // optional per-vocab scale [vocab] (e.g., Dory lm_head.logit_scale)
    float* out_vals_f32,    // [M, top_k]
    int32_t* out_ids_i32    // [M, top_k]
) {
    // Runs all lm_head chunks on mm_rtm2_glu and computes exact streaming BF16 top-k (or argmax for top_k=1)
    // directly out of y_scratch_bf16 — ZERO 170 MB FP32 logits allocation or BF16->FP32 conversion!
    try {
        auto* ctx = static_cast<DeliNpuContext*>(handle);
        auto& x_buf = *static_cast<buffer<bf16>*>(x_scratch_bf16);
        auto& y_buf = *static_cast<buffer<bf16>*>(y_scratch_bf16);
        const Rtm2Geom g = rtm2_pick_geom(M);

        const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
        std::memcpy(x_buf.data(), x_bf16_in, x_bytes);
        x_buf.sync_to_device_range(x_bytes, 0);

        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < top_k; ++k) {
                out_vals_f32[m * top_k + k] = -1e30f;
                out_ids_i32[m * top_k + k] = 0;
            }
        }

        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t r0 = chunk_r0[c];
            const uint32_t nr = chunk_nr[c];
            const uint32_t npad = chunk_npad[c];
            auto* app = get_or_build_rtm2_app(ctx, g.covered, K, npad, 0);
            if (!app) return -3;
            auto& w_buf = *static_cast<buffer<uint8_t>*>(chunk_bos[c]);
            xrt::run r = app->create_run(y_buf, x_buf, w_buf);
            r.start();
            ert_cmd_state st = r.wait(std::chrono::milliseconds(15000));
            ctx->mm_calls++;
            if (st != ERT_CMD_STATE_COMPLETED) return static_cast<int>(st);
            const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(npad) * sizeof(uint16_t);
            y_buf.sync_from_device_range(y_bytes, 0);
            const uint16_t* y_ptr = reinterpret_cast<const uint16_t*>(y_buf.data());

            const float* ls_chunk = logit_scale_vec ? (logit_scale_vec + r0) : nullptr;
            get_host_pool().parallel_for(M, 2, [&](uint32_t m0, uint32_t m1) {
                for (uint32_t m = m0; m < m1; ++m) {
                    const uint16_t* row = y_ptr + static_cast<size_t>(m) * npad;
                    float* vals = out_vals_f32 + static_cast<size_t>(m) * top_k;
                    int32_t* ids = out_ids_i32 + static_cast<size_t>(m) * top_k;
                    if (top_k == 1) {
                        float best_v = vals[0];
                        int32_t best_i = ids[0];
                        if (ls_chunk) {
                            for (uint32_t j = 0; j < nr; ++j) {
                                float v = bf16_to_f32(row[j]) * ls_chunk[j];
                                if (v > best_v) { best_v = v; best_i = static_cast<int32_t>(r0 + j); }
                            }
                        } else {
                            for (uint32_t j = 0; j < nr; ++j) {
                                float v = bf16_to_f32(row[j]) * logit_scale;
                                if (v > best_v) { best_v = v; best_i = static_cast<int32_t>(r0 + j); }
                            }
                        }
                        vals[0] = best_v;
                        ids[0] = best_i;
                    } else {
                        // Maintain sorted descending top_k (vals[top_k-1] is current threshold)
                        float thresh = vals[top_k - 1];
                        for (uint32_t j = 0; j < nr; ++j) {
                            float sc = ls_chunk ? ls_chunk[j] : logit_scale;
                            float v = bf16_to_f32(row[j]) * sc;
                            if (v > thresh) {
                                int pos = static_cast<int>(top_k) - 1;
                                while (pos > 0 && v > vals[pos - 1]) {
                                    vals[pos] = vals[pos - 1];
                                    ids[pos] = ids[pos - 1];
                                    --pos;
                                }
                                vals[pos] = v;
                                ids[pos] = static_cast<int32_t>(r0 + j);
                                thresh = vals[top_k - 1];
                            }
                        }
                    }
                }
            });
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[xdna2_run_q4k_rtm2_lm_head_topk] exception: " << e.what() << std::endl;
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
