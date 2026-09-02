#include <torch/extension.h>
#include <vector>
#include <cstdint>
#include <cmath>
#include <map>
#include <iostream>
#include <algorithm>
#include <thread>
#include <functional>

#ifdef _MSC_VER
#include <intrin.h>
static inline int clz_uint32(uint32_t x) {
    unsigned long index;
    if (_BitScanReverse(&index, x)) {
        return 31 - index;
    }
    return 32;
}
#else
static inline int clz_uint32(uint32_t x) {
    return __builtin_clz(x);
}
#endif

using namespace std;

// ---------------------------------------------------------
// Byte-buffer input adapter
// ---------------------------------------------------------
// The decoders used to take `py::bytes`, which rejects every other buffer type.
// The FUSE mount hands out `memoryview` slices over an mmap'd .syndiff so that
// nothing is copied at mount time, and those raised
// `TypeError: incompatible function arguments` -- every syndiff read failed with
// EIO. Accepting `py::buffer` lets bytes, bytearray, memoryview and any other
// C-contiguous 1-byte buffer through the same path with no copy.
//
// The buffer_info is held for the lifetime of the call, which keeps the exporter
// pinned while we read from it.
struct ByteInput {
    py::buffer_info info;
    const uint8_t* data;
    size_t size;

    explicit ByteInput(const py::buffer& buf) : info(buf.request()) {
        if (info.ndim != 1) {
            throw std::invalid_argument(
                "expected a 1-dimensional byte buffer, got ndim=" + std::to_string(info.ndim));
        }
        if (info.itemsize != 1) {
            throw std::invalid_argument(
                "expected a buffer of single bytes, got itemsize=" + std::to_string(info.itemsize));
        }
        if (!info.strides.empty() && info.strides[0] != 1) {
            throw std::invalid_argument("expected a contiguous byte buffer");
        }
        data = static_cast<const uint8_t*>(info.ptr);
        size = static_cast<size_t>(info.size);
    }
};

class RangeEncoder {
public:
    uint64_t low = 0; 
    uint32_t range = 0xFFFFFFFF;
    uint32_t FFNum = 0;
    uint8_t Cache = 0;
    bool First = true;
    vector<uint8_t> out;

    void ShiftLow() {
        uint32_t l32 = (uint32_t)low;
        uint8_t carry = (uint8_t)(low >> 32);
        if ((l32 < 0xFF000000) || (carry != 0)) {
            if (!First) out.push_back(Cache + carry);
            First = false;
            while (FFNum > 0) {
                out.push_back((uint8_t)(0xFF + carry));
                FFNum--;
            }
            Cache = (uint8_t)(l32 >> 24);
        } else {
            FFNum++;
        }
        low = (l32 << 8) & 0xFFFFFFFF;
    }

    void Encode(uint32_t cumFreq, uint32_t freq, uint32_t totalFreq) {
        range /= totalFreq;
        low += (uint64_t)cumFreq * range;
        range *= freq;
        while (range < 0x1000000) {
            range <<= 8;
            ShiftLow();
        }
    }

    void Flush() {
        for (int i = 0; i < 5; i++) ShiftLow();
    }
};

class RangeDecoder {
public:
    uint32_t range = 0xFFFFFFFF;
    uint32_t code = 0;
    const uint8_t* in;
    size_t in_size;
    size_t in_pos = 0;

    RangeDecoder(const uint8_t* data, size_t size) : in(data), in_size(size) {
        code = 0;
        for (int i = 0; i < 4; i++) {
            code = (code << 8) | (in_pos < in_size ? in[in_pos++] : 0);
        }
    }

    uint32_t GetFreq(uint32_t totalFreq) {
        return code / (range /= totalFreq);
    }

    void Decode(uint32_t cumFreq, uint32_t freq) {
        code -= cumFreq * range;
        range *= freq;
        while (range < 0x1000000) {
            code = (code << 8) | (in_pos < in_size ? in[in_pos++] : 0);
            range <<= 8;
        }
    }
};

class BitWriter {
public:
    vector<uint8_t> out;
    uint8_t buf = 0;
    int bits = 0;

    void write(uint32_t val, int n) {
        for (int i = 0; i < n; i++) {
            buf = (buf << 1) | ((val >> (n - 1 - i)) & 1);
            bits++;
            if (bits == 8) {
                out.push_back(buf);
                buf = 0;
                bits = 0;
            }
        }
    }
    void flush() {
        if (bits > 0) {
            buf <<= (8 - bits);
            out.push_back(buf);
            bits = 0;
        }
    }
};

class BitReader {
public:
    const uint8_t* data;
    size_t size;
    size_t pos = 0;
    uint8_t buf = 0;
    int bits = 0;

    BitReader(const uint8_t* d, size_t s) : data(d), size(s) {}

    uint32_t read(int n) {
        uint32_t val = 0;
        for (int i = 0; i < n; i++) {
            if (bits == 0) {
                if (pos < size) buf = data[pos++];
                else buf = 0;
                bits = 8;
            }
            val = (val << 1) | ((buf >> 7) & 1);
            buf <<= 1;
            bits--;
        }
        return val;
    }
};

// ---------------------------------------------------------
// Vanilla FM-Delta (65 symbols)
// ---------------------------------------------------------
static const int NUM_SYMBOLS = 65;

py::bytes encode_cxx(torch::Tensor t_int_delta) {
    auto arr = t_int_delta.contiguous().data_ptr<int32_t>();
    size_t N = t_int_delta.numel();

    vector<uint8_t> symbols(N);
    vector<uint32_t> raw_bits_vec(N);
    vector<uint8_t> msb_vec(N);
    uint32_t freqs[NUM_SYMBOLS] = {0};
    
    for (size_t i = 0; i < N; i++) {
        int32_t val = arr[i];
        if (val == 0) {
            symbols[i] = 0;
            freqs[0]++;
            raw_bits_vec[i] = 0;
            msb_vec[i] = 0;
        } else {
            bool is_pos = (val > 0);
            uint32_t mag = is_pos ? (uint32_t)val : (0u - (uint32_t)val);
            int msb = 32 - clz_uint32(mag); 
            symbols[i] = is_pos ? msb : (32 + msb);
            freqs[symbols[i]]++;
            raw_bits_vec[i] = mag & ((1u << (msb - 1)) - 1);
            msb_vec[i] = msb;
        }
    }

    uint32_t totalFreq = 0;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (freqs[i] == 0) freqs[i] = 1;
        totalFreq += freqs[i];
    }

    uint32_t cumFreqs[NUM_SYMBOLS + 1] = {0};
    for (int i = 0; i < NUM_SYMBOLS; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];

    uint32_t MAX_TOTAL_FREQ = 65535;
    if (totalFreq > MAX_TOTAL_FREQ) {
        uint32_t newTotal = 0;
        for (int i = 0; i < NUM_SYMBOLS; i++) {
            uint64_t scaled = (uint64_t)freqs[i] * MAX_TOTAL_FREQ / totalFreq;
            freqs[i] = (uint32_t)scaled;
            if (freqs[i] == 0) freqs[i] = 1;
            newTotal += freqs[i];
        }
        totalFreq = newTotal;
        for (int i = 0; i < NUM_SYMBOLS + 1; i++) cumFreqs[i] = 0;
        for (int i = 0; i < NUM_SYMBOLS; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];
    }

    BitWriter bw;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        bw.write(freqs[i], 32);
    }
    bw.flush();

    RangeEncoder re;
    for (size_t i = 0; i < N; i++) {
        uint8_t sym = symbols[i];
        re.Encode(cumFreqs[sym], freqs[sym], totalFreq);
    }
    re.Flush();

    BitWriter raw_bw;
    for (size_t i = 0; i < N; i++) {
        int msb = msb_vec[i];
        if (msb > 1) {
            raw_bw.write(raw_bits_vec[i], msb - 1);
        }
    }
    raw_bw.flush();

    vector<uint8_t> final_out;
    final_out.insert(final_out.end(), bw.out.begin(), bw.out.end());
    
    uint32_t re_size = re.out.size();
    final_out.push_back((re_size >> 24) & 0xFF);
    final_out.push_back((re_size >> 16) & 0xFF);
    final_out.push_back((re_size >> 8) & 0xFF);
    final_out.push_back(re_size & 0xFF);
    
    final_out.insert(final_out.end(), re.out.begin(), re.out.end());
    final_out.insert(final_out.end(), raw_bw.out.begin(), raw_bw.out.end());

    return py::bytes((const char*)final_out.data(), final_out.size());
}

torch::Tensor decode_cxx(py::buffer compressed_bytes, std::vector<int64_t> shape) {
    ByteInput in(compressed_bytes);
    const uint8_t* data = in.data;
    size_t size = in.size;

    size_t N = 1;
    for (auto s : shape) N *= s;
    torch::Tensor out = torch::empty(shape, torch::dtype(torch::kInt32));
    int32_t* arr = out.data_ptr<int32_t>();

    BitReader br(data, size);
    uint32_t freqs[NUM_SYMBOLS] = {0};
    uint32_t totalFreq = 0;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        freqs[i] = br.read(32);
        totalFreq += freqs[i];
    }
    uint32_t cumFreqs[NUM_SYMBOLS + 1] = {0};
    for (int i = 0; i < NUM_SYMBOLS; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];

    size_t header_bytes = (NUM_SYMBOLS * 32) / 8;
    uint32_t re_size = (data[header_bytes] << 24) | (data[header_bytes+1] << 16) | (data[header_bytes+2] << 8) | data[header_bytes+3];
    
    size_t re_start = header_bytes + 4;
    size_t raw_start = re_start + re_size;

    RangeDecoder rd(data + re_start, re_size);
    vector<uint8_t> symbols(N);
    for (size_t i = 0; i < N; i++) {
        uint32_t val = rd.GetFreq(totalFreq);
        auto it = upper_bound(cumFreqs, cumFreqs + NUM_SYMBOLS + 1, val);
        int sym = (it - cumFreqs) - 1;
        rd.Decode(cumFreqs[sym], freqs[sym]);
        symbols[i] = (uint8_t)sym;
    }

    BitReader raw_br(data + raw_start, size - raw_start);
    for (size_t i = 0; i < N; i++) {
        uint8_t sym = symbols[i];
        if (sym == 0) {
            arr[i] = 0;
        } else {
            bool is_pos = (sym <= 32);
            int msb = is_pos ? sym : (sym - 32);
            uint32_t raw = 0;
            if (msb > 1) {
                raw = raw_br.read(msb - 1);
            }
            uint32_t mag = (msb == 32) ? (raw | (1u << 31)) : ((1u << (msb - 1)) | raw);
            arr[i] = is_pos ? (int32_t)mag : (int32_t)(0u - mag);
        }
    }

    return out;
}

// ---------------------------------------------------------
// Per-plane Byte Grouping Range Coder
// ---------------------------------------------------------
static vector<uint8_t> encode_single_plane(const uint8_t* data, size_t N) {
    uint32_t freqs[256] = {0};
    for (size_t i = 0; i < N; i++) freqs[data[i]]++;

    uint32_t totalFreq = 0;
    for (int i = 0; i < 256; i++) {
        if (freqs[i] == 0) freqs[i] = 1;
        totalFreq += freqs[i];
    }

    uint32_t cumFreqs[257] = {0};
    for (int i = 0; i < 256; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];

    uint32_t MAX_TOTAL_FREQ = 65535;
    if (totalFreq > MAX_TOTAL_FREQ) {
        uint32_t newTotal = 0;
        for (int i = 0; i < 256; i++) {
            uint64_t scaled = (uint64_t)freqs[i] * MAX_TOTAL_FREQ / totalFreq;
            freqs[i] = (uint32_t)scaled;
            if (freqs[i] == 0) freqs[i] = 1;
            newTotal += freqs[i];
        }
        totalFreq = newTotal;
        for (int i = 0; i < 257; i++) cumFreqs[i] = 0;
        for (int i = 0; i < 256; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];
    }

    vector<uint8_t> out;
    for (int i = 0; i < 256; i++) {
        out.push_back((freqs[i] >> 8) & 0xFF);
        out.push_back(freqs[i] & 0xFF);
    }

    RangeEncoder re;
    for (size_t i = 0; i < N; i++) {
        uint8_t sym = data[i];
        re.Encode(cumFreqs[sym], freqs[sym], totalFreq);
    }
    re.Flush();

    out.insert(out.end(), re.out.begin(), re.out.end());
    return out;
}

static vector<uint8_t> decode_single_plane(const uint8_t* compressed, size_t comp_size, size_t N) {
    uint32_t freqs[256] = {0};
    uint32_t totalFreq = 0;
    for (int i = 0; i < 256; i++) {
        freqs[i] = (compressed[i * 2] << 8) | compressed[i * 2 + 1];
        totalFreq += freqs[i];
    }
    uint32_t cumFreqs[257] = {0};
    for (int i = 0; i < 256; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];

    size_t header_bytes = 512;
    RangeDecoder rd(compressed + header_bytes, comp_size - header_bytes);
    vector<uint8_t> out(N);
    for (size_t i = 0; i < N; i++) {
        uint32_t val = rd.GetFreq(totalFreq);
        auto it = upper_bound(cumFreqs, cumFreqs + 257, val);
        int sym = (it - cumFreqs) - 1;
        rd.Decode(cumFreqs[sym], freqs[sym]);
        out[i] = (uint8_t)sym;
    }
    return out;
}

py::bytes encode_byte_grouped_cxx(py::buffer grouped_bytes, int num_planes, int plane_size) {
    ByteInput in(grouped_bytes);
    const uint8_t* in_data = in.data;
    vector<uint8_t> final_out;
    
    final_out.push_back((uint8_t)num_planes);
    
    for (int p = 0; p < num_planes; p++) {
        const uint8_t* plane_data = in_data + p * plane_size;
        vector<uint8_t> encoded_plane = encode_single_plane(plane_data, plane_size);
        
        uint32_t p_size = encoded_plane.size();
        final_out.push_back((p_size >> 24) & 0xFF);
        final_out.push_back((p_size >> 16) & 0xFF);
        final_out.push_back((p_size >> 8) & 0xFF);
        final_out.push_back(p_size & 0xFF);
        
        final_out.insert(final_out.end(), encoded_plane.begin(), encoded_plane.end());
    }
    return py::bytes((const char*)final_out.data(), final_out.size());
}

py::bytes decode_byte_grouped_cxx(py::buffer compressed_bytes, int plane_size) {
    ByteInput in(compressed_bytes);
    const uint8_t* in_data = in.data;
    
    int num_planes = in_data[0];
    size_t pos = 1;
    
    vector<uint8_t> final_out;
    final_out.reserve(num_planes * plane_size);
    
    for (int p = 0; p < num_planes; p++) {
        uint32_t p_size = (in_data[pos] << 24) | (in_data[pos+1] << 16) | (in_data[pos+2] << 8) | in_data[pos+3];
        pos += 4;
        
        vector<uint8_t> decoded_plane = decode_single_plane(in_data + pos, p_size, plane_size);
        pos += p_size;
        
        final_out.insert(final_out.end(), decoded_plane.begin(), decoded_plane.end());
    }
    return py::bytes((const char*)final_out.data(), final_out.size());
}

// ---------------------------------------------------------
// FM++ Chunk-Parallel Prefix-Extended Range Coder
// Alphabet: 128 symbols (supports full int32 range losslessly)
// ---------------------------------------------------------
static const int FMPP_NUM_SYMBOLS = 128;
static const size_t FMPP_CHUNK_SIZE = 65536;

static inline uint8_t get_fmpp_symbol(int32_t val, int& out_raw_bits_len, uint32_t& out_raw_bits) {
    if (val == 0) {
        out_raw_bits_len = 0;
        out_raw_bits = 0;
        return 0;
    }
    bool is_pos = (val > 0);
    uint32_t mag = is_pos ? (uint32_t)val : (0u - (uint32_t)val);
    int msb = 32 - clz_uint32(mag);
    if (msb == 1) {
        out_raw_bits_len = 0;
        out_raw_bits = 0;
        return is_pos ? 1 : 2;
    }
    uint32_t prefix = (mag >> (msb - 2)) & 1;
    out_raw_bits_len = msb - 2;
    out_raw_bits = (out_raw_bits_len > 0) ? (mag & ((1u << out_raw_bits_len) - 1)) : 0;
    return (uint8_t)(3 + (msb - 2) * 4 + (is_pos ? 0 : 2) + prefix);
}

static inline int32_t decode_fmpp_symbol(uint8_t sym, BitReader& br) {
    if (sym == 0) return 0;
    if (sym == 1) return 1;
    if (sym == 2) return -1;
    int idx = sym - 3;
    int msb = (idx / 4) + 2;
    int rem = idx % 4;
    bool is_pos = (rem < 2);
    uint32_t prefix = (rem % 2);
    int raw_len = msb - 2;
    uint32_t raw = (raw_len > 0) ? br.read(raw_len) : 0;
    uint32_t mag = (msb == 32) ? (raw | (1u << 31) | (prefix << 30)) : ((1u << (msb - 1)) | (prefix << (msb - 2)) | raw);
    return is_pos ? (int32_t)mag : (int32_t)(0u - mag);
}

static vector<uint8_t> encode_fmpp_chunk(const int32_t* arr, size_t N) {
    vector<uint8_t> symbols(N);
    vector<uint32_t> raw_bits_vec(N);
    vector<uint8_t> raw_len_vec(N);
    uint32_t freqs[FMPP_NUM_SYMBOLS] = {0};

    for (size_t i = 0; i < N; i++) {
        int raw_len = 0;
        uint32_t raw_val = 0;
        symbols[i] = get_fmpp_symbol(arr[i], raw_len, raw_val);
        raw_len_vec[i] = (uint8_t)raw_len;
        raw_bits_vec[i] = raw_val;
        freqs[symbols[i]]++;
    }

    uint32_t totalFreq = 0;
    for (int i = 0; i < FMPP_NUM_SYMBOLS; i++) {
        if (freqs[i] == 0) freqs[i] = 1;
        totalFreq += freqs[i];
    }

    uint32_t cumFreqs[FMPP_NUM_SYMBOLS + 1] = {0};
    for (int i = 0; i < FMPP_NUM_SYMBOLS; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];

    uint32_t MAX_TOTAL_FREQ = 65535;
    if (totalFreq > MAX_TOTAL_FREQ) {
        uint32_t newTotal = 0;
        for (int i = 0; i < FMPP_NUM_SYMBOLS; i++) {
            uint64_t scaled = (uint64_t)freqs[i] * MAX_TOTAL_FREQ / totalFreq;
            freqs[i] = (uint32_t)scaled;
            if (freqs[i] == 0) freqs[i] = 1;
            newTotal += freqs[i];
        }
        totalFreq = newTotal;
        for (int i = 0; i < FMPP_NUM_SYMBOLS + 1; i++) cumFreqs[i] = 0;
        for (int i = 0; i < FMPP_NUM_SYMBOLS; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];
    }

    BitWriter bw;
    for (int i = 0; i < FMPP_NUM_SYMBOLS; i++) bw.write(freqs[i], 16);
    bw.flush();

    RangeEncoder re;
    for (size_t i = 0; i < N; i++) {
        uint8_t sym = symbols[i];
        re.Encode(cumFreqs[sym], freqs[sym], totalFreq);
    }
    re.Flush();

    BitWriter raw_bw;
    for (size_t i = 0; i < N; i++) {
        if (raw_len_vec[i] > 0) raw_bw.write(raw_bits_vec[i], raw_len_vec[i]);
    }
    raw_bw.flush();

    vector<uint8_t> out;
    out.insert(out.end(), bw.out.begin(), bw.out.end());
    uint32_t re_size = re.out.size();
    out.push_back((re_size >> 24) & 0xFF);
    out.push_back((re_size >> 16) & 0xFF);
    out.push_back((re_size >> 8) & 0xFF);
    out.push_back(re_size & 0xFF);

    out.insert(out.end(), re.out.begin(), re.out.end());
    out.insert(out.end(), raw_bw.out.begin(), raw_bw.out.end());
    return out;
}

static void decode_fmpp_chunk(const uint8_t* data, size_t size, int32_t* out, size_t N) {
    BitReader br(data, size);
    uint32_t freqs[FMPP_NUM_SYMBOLS] = {0};
    uint32_t totalFreq = 0;
    for (int i = 0; i < FMPP_NUM_SYMBOLS; i++) {
        freqs[i] = br.read(16);
        totalFreq += freqs[i];
    }
    uint32_t cumFreqs[FMPP_NUM_SYMBOLS + 1] = {0};
    for (int i = 0; i < FMPP_NUM_SYMBOLS; i++) cumFreqs[i + 1] = cumFreqs[i] + freqs[i];

    size_t header_bytes = (FMPP_NUM_SYMBOLS * 16) / 8; // 256 bytes
    uint32_t re_size = (data[header_bytes] << 24) | (data[header_bytes+1] << 16) | (data[header_bytes+2] << 8) | data[header_bytes+3];
    size_t re_start = header_bytes + 4;
    size_t raw_start = re_start + re_size;

    RangeDecoder rd(data + re_start, re_size);
    vector<uint8_t> symbols(N);
    for (size_t i = 0; i < N; i++) {
        uint32_t val = rd.GetFreq(totalFreq);
        auto it = upper_bound(cumFreqs, cumFreqs + FMPP_NUM_SYMBOLS + 1, val);
        int sym = (it - cumFreqs) - 1;
        rd.Decode(cumFreqs[sym], freqs[sym]);
        symbols[i] = (uint8_t)sym;
    }

    BitReader raw_br(data + raw_start, size - raw_start);
    for (size_t i = 0; i < N; i++) {
        out[i] = decode_fmpp_symbol(symbols[i], raw_br);
    }
}

// Parallel helper using std::thread (safe, zero OpenMP conflict)
static void parallel_for_chunks(size_t num_chunks, const function<void(size_t)>& worker) {
    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4;
    num_threads = min((size_t)num_threads, num_chunks);
    if (num_threads <= 1) {
        for (size_t c = 0; c < num_chunks; c++) worker(c);
        return;
    }
    vector<thread> threads;
    threads.reserve(num_threads);
    for (unsigned int t = 0; t < num_threads; t++) {
        threads.emplace_back([&, t, num_threads]() {
            for (size_t c = t; c < num_chunks; c += num_threads) {
                worker(c);
            }
        });
    }
    for (auto& th : threads) th.join();
}

py::bytes encode_fmpp_cxx(torch::Tensor t_int_delta) {
    auto arr = t_int_delta.contiguous().data_ptr<int32_t>();
    size_t N = t_int_delta.numel();

    size_t num_chunks = (N + FMPP_CHUNK_SIZE - 1) / FMPP_CHUNK_SIZE;
    vector<vector<uint8_t>> chunk_outputs(num_chunks);

    parallel_for_chunks(num_chunks, [&](size_t c) {
        size_t start = c * FMPP_CHUNK_SIZE;
        size_t len = min(FMPP_CHUNK_SIZE, N - start);
        chunk_outputs[c] = encode_fmpp_chunk(arr + start, len);
    });

    vector<uint8_t> final_out;
    // Store num_chunks (4 bytes)
    final_out.push_back((num_chunks >> 24) & 0xFF);
    final_out.push_back((num_chunks >> 16) & 0xFF);
    final_out.push_back((num_chunks >> 8) & 0xFF);
    final_out.push_back(num_chunks & 0xFF);

    // Store chunk sizes table
    for (size_t c = 0; c < num_chunks; c++) {
        uint32_t c_size = chunk_outputs[c].size();
        final_out.push_back((c_size >> 24) & 0xFF);
        final_out.push_back((c_size >> 16) & 0xFF);
        final_out.push_back((c_size >> 8) & 0xFF);
        final_out.push_back(c_size & 0xFF);
    }

    // Append chunks
    for (size_t c = 0; c < num_chunks; c++) {
        final_out.insert(final_out.end(), chunk_outputs[c].begin(), chunk_outputs[c].end());
    }

    return py::bytes((const char*)final_out.data(), final_out.size());
}

torch::Tensor decode_fmpp_cxx(py::buffer compressed_bytes, std::vector<int64_t> shape) {
    ByteInput in(compressed_bytes);
    const uint8_t* in_data = in.data;

    size_t N = 1;
    for (auto s : shape) N *= s;
    torch::Tensor out = torch::empty(shape, torch::dtype(torch::kInt32));
    int32_t* arr = out.data_ptr<int32_t>();

    uint32_t num_chunks = (in_data[0] << 24) | (in_data[1] << 16) | (in_data[2] << 8) | in_data[3];
    size_t pos = 4;

    vector<uint32_t> chunk_sizes(num_chunks);
    vector<size_t> chunk_offsets(num_chunks);
    size_t data_pos = 4 + num_chunks * 4;

    for (size_t c = 0; c < num_chunks; c++) {
        chunk_sizes[c] = (in_data[pos] << 24) | (in_data[pos+1] << 16) | (in_data[pos+2] << 8) | in_data[pos+3];
        pos += 4;
        chunk_offsets[c] = data_pos;
        data_pos += chunk_sizes[c];
    }

    parallel_for_chunks(num_chunks, [&](size_t c) {
        size_t start = c * FMPP_CHUNK_SIZE;
        size_t len = min(FMPP_CHUNK_SIZE, N - start);
        decode_fmpp_chunk(in_data + chunk_offsets[c], chunk_sizes[c], arr + start, len);
    });

    return out;
}

// Decode only the chunks in [chunk_start, chunk_end) of an FM++ payload.
//
// The container already carries everything needed to do this: a 4-byte chunk count,
// a 4-byte size per chunk, then the chunks themselves, each independently decodable
// (its own frequency table and range-coded stream). `decode_fmpp_cxx` walked all of
// them unconditionally, so a 4 KiB page fault through the mount decoded an entire
// tensor -- 262 MB of work to answer 4 KiB. This exposes the addressability the
// format always had.
//
// Returns a flat int32 tensor covering elements
// [chunk_start*FMPP_CHUNK_SIZE, min(total_elements, chunk_end*FMPP_CHUNK_SIZE)).
torch::Tensor decode_fmpp_range_cxx(py::buffer compressed_bytes,
                                    int64_t chunk_start,
                                    int64_t chunk_end,
                                    int64_t total_elements) {
    ByteInput in(compressed_bytes);
    const uint8_t* in_data = in.data;

    if (in.size < 4) {
        throw std::runtime_error("fmpp payload too short to hold a chunk table");
    }
    uint32_t num_chunks = (in_data[0] << 24) | (in_data[1] << 16) | (in_data[2] << 8) | in_data[3];

    if (chunk_start < 0 || chunk_end < chunk_start || chunk_end > (int64_t)num_chunks) {
        throw std::runtime_error("chunk range out of bounds for this payload");
    }
    if (total_elements < 0) {
        throw std::runtime_error("total_elements must be non-negative");
    }

    size_t N = (size_t)total_elements;
    size_t pos = 4;
    size_t data_pos = 4 + (size_t)num_chunks * 4;
    if (in.size < data_pos) {
        throw std::runtime_error("fmpp payload truncated inside the chunk table");
    }

    // Chunk payloads are variable length, so offsets are only known by walking the
    // size table from the start -- cheap (4 bytes per chunk) next to decoding.
    std::vector<uint32_t> chunk_sizes(num_chunks);
    std::vector<size_t> chunk_offsets(num_chunks);
    for (size_t c = 0; c < num_chunks; c++) {
        chunk_sizes[c] = (in_data[pos] << 24) | (in_data[pos+1] << 16)
                       | (in_data[pos+2] << 8) | in_data[pos+3];
        pos += 4;
        chunk_offsets[c] = data_pos;
        data_pos += chunk_sizes[c];
    }
    if (data_pos > in.size) {
        throw std::runtime_error("fmpp payload truncated: chunk table overruns the buffer");
    }

    size_t elem_start = (size_t)chunk_start * FMPP_CHUNK_SIZE;
    size_t elem_end = std::min(N, (size_t)chunk_end * FMPP_CHUNK_SIZE);
    if (elem_start > N) elem_start = N;
    if (elem_end < elem_start) elem_end = elem_start;

    torch::Tensor out = torch::empty({(int64_t)(elem_end - elem_start)},
                                     torch::dtype(torch::kInt32));
    int32_t* arr = out.data_ptr<int32_t>();

    size_t n_sel = (size_t)(chunk_end - chunk_start);
    parallel_for_chunks(n_sel, [&](size_t k) {
        size_t c = (size_t)chunk_start + k;
        size_t start = c * FMPP_CHUNK_SIZE;
        if (start >= N) return;
        size_t len = std::min((size_t)FMPP_CHUNK_SIZE, N - start);
        decode_fmpp_chunk(in_data + chunk_offsets[c], chunk_sizes[c],
                          arr + (start - elem_start), len);
    });

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("FMPP_CHUNK_SIZE") = (int64_t)FMPP_CHUNK_SIZE;
    m.def("decode_fmpp_range_cxx", &decode_fmpp_range_cxx,
          "FM++ partial decode of a chunk interval");
    m.def("encode_cxx", &encode_cxx, "Range Encode");
    m.def("decode_cxx", &decode_cxx, "Range Decode");
    m.def("encode_byte_grouped_cxx", &encode_byte_grouped_cxx, "Byte Grouped Range Encode");
    m.def("decode_byte_grouped_cxx", &decode_byte_grouped_cxx, "Byte Grouped Range Decode");
    m.def("encode_fmpp_cxx", &encode_fmpp_cxx, "FM++ Parallel Prefix Range Encode");
    m.def("decode_fmpp_cxx", &decode_fmpp_cxx, "FM++ Parallel Prefix Range Decode");
}
