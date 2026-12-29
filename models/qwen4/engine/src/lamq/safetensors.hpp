#pragma once
// Zero-dependency mmap safetensors + lightweight JSON parser for LookAtMyQuant
// `qwen4-packed-1`, `qwen4-mtp-1`, and `bf16_sharded` PLE tables.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

namespace vf { namespace lamq {

using std::string;
using std::vector;
using std::map;
using Byte = unsigned char;

inline void check_ok(bool ok, const string& msg) {
    if (!ok) throw std::runtime_error("lamq: " + msg);
}

inline bool is_dir(const char* path) {
    struct stat st{};
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

inline bool file_exists(const string& path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline string read_text_file(const string& path) {
    std::ifstream in(path, std::ios::binary);
    check_ok(bool(in), "cannot open " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ---- Minimal recursive-descent JSON parser ----
struct Json {
    enum Kind { JNull, JBool, JNum, JStr, JArr, JObj } kind = JNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    string str;
    vector<Json> arr;
    map<string, Json> obj;

    bool has(const string& k) const { return kind == JObj && obj.count(k) != 0; }
    const Json& at(const string& k) const {
        check_ok(kind == JObj, "json expected object");
        auto it = obj.find(k);
        check_ok(it != obj.end(), "json missing key " + k);
        return it->second;
    }
    const string& as_str() const { check_ok(kind == JStr, "json expected string"); return str; }
    int64_t as_i64() const { check_ok(kind == JNum, "json expected number"); return i64; }
    bool as_bool() const { check_ok(kind == JBool, "json expected bool"); return b; }
    const vector<Json>& as_arr() const { check_ok(kind == JArr, "json expected array"); return arr; }
    const map<string, Json>& as_obj() const { check_ok(kind == JObj, "json expected object"); return obj; }
};

struct JsonParser {
    const char* s;
    size_t n, pos = 0;
    void ws() {
        while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    }
    char peek() { ws(); check_ok(pos < n, "unexpected EOF in json"); return s[pos]; }
    void expect(char c) { check_ok(peek() == c, string("json expected ") + c); ++pos; }
    string parse_string() {
        expect('"');
        string out;
        while (pos < n) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                check_ok(pos < n, "bad escape in json");
                char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'u') {
                    check_ok(pos + 4 <= n, "bad \\u escape");
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
                        else check_ok(false, "bad hex in \\u");
                    }
                    if (cp < 0x80) out.push_back(char(cp));
                    else out.push_back('?');
                } else out.push_back(e);
            } else out.push_back(c);
        }
        check_ok(false, "unterminated json string");
        return out;
    }
    Json parse() {
        char c = peek();
        if (c == '"') { Json j; j.kind = Json::JStr; j.str = parse_string(); return j; }
        if (c == '{') {
            ++pos;
            Json j; j.kind = Json::JObj;
            if (peek() == '}') { ++pos; return j; }
            for (;;) {
                string k = parse_string();
                expect(':');
                j.obj[k] = parse();
                char nxt = peek();
                if (nxt == ',') { ++pos; continue; }
                if (nxt == '}') { ++pos; return j; }
                check_ok(false, "json expected , or }");
            }
        }
        if (c == '[') {
            ++pos;
            Json j; j.kind = Json::JArr;
            if (peek() == ']') { ++pos; return j; }
            for (;;) {
                j.arr.push_back(parse());
                char nxt = peek();
                if (nxt == ',') { ++pos; continue; }
                if (nxt == ']') { ++pos; return j; }
                check_ok(false, "json expected , or ]");
            }
        }
        if (c == 't') { check_ok(pos + 4 <= n && !memcmp(s + pos, "true", 4), "bad true"); pos += 4; Json j; j.kind = Json::JBool; j.b = true; return j; }
        if (c == 'f') { check_ok(pos + 5 <= n && !memcmp(s + pos, "false", 5), "bad false"); pos += 5; Json j; j.kind = Json::JBool; j.b = false; return j; }
        if (c == 'n') { check_ok(pos + 4 <= n && !memcmp(s + pos, "null", 4), "bad null"); pos += 4; Json j; j.kind = Json::JNull; return j; }
        // Number
        size_t start = pos;
        if (s[pos] == '-') ++pos;
        while (pos < n && (std::isdigit((unsigned char)s[pos]) || s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' || s[pos] == '+' || s[pos] == '-')) ++pos;
        string tok(s + start, pos - start);
        Json j; j.kind = Json::JNum;
        j.num = std::stod(tok);
        if (tok.find('.') == string::npos && tok.find('e') == string::npos && tok.find('E') == string::npos)
            j.i64 = std::stoll(tok);
        else
            j.i64 = int64_t(j.num);
        return j;
    }
};

inline Json parse_json(const string& text) {
    JsonParser p{text.data(), text.size(), 0};
    return p.parse();
}

inline Json parse_json_file(const string& path) {
    return parse_json(read_text_file(path));
}

// ---- Scalar conversion helpers ----
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f; memcpy(&f, &u, 4); return f;
}
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7fffu + lsb) >> 16);
}
inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = float(m) * (1.0f / 16777216.0f);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f; memcpy(&f, &u, 4); return f;
}

// ---- Mmap Safetensors Reader ----
struct TensorView {
    string dtype;
    vector<int64_t> shape;
    const Byte* ptr = nullptr;
    size_t bytes = 0;

    int64_t numel() const {
        int64_t v = 1;
        for (auto d : shape) {
            check_ok(d >= 0, "negative safetensors dimension");
            if (d == 0) return 0;
            check_ok(v <= INT64_MAX / d, "safetensors numel overflow");
            v *= d;
        }
        return v;
    }
};

struct Safetensors {
    const Byte* base = nullptr;
    size_t file_size = 0;
    size_t data_start = 0;
    map<string, TensorView> tensors;

    Safetensors() = default;
    explicit Safetensors(const string& path) { open_file(path); }
    Safetensors(const Safetensors&) = delete;
    Safetensors& operator=(const Safetensors&) = delete;
    ~Safetensors() { close_file(); }

    void close_file() {
        if (base) { munmap(const_cast<Byte*>(base), file_size); base = nullptr; }
        file_size = 0; data_start = 0; tensors.clear();
    }

    void open_file(const string& path) {
        close_file();
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        check_ok(fd >= 0, "unable to open safetensors " + path);
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 16) {
            ::close(fd);
            check_ok(false, "bad safetensors file " + path);
        }
        file_size = size_t(st.st_size);
        void* q = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        check_ok(q != MAP_FAILED, "mmap safetensors " + path);
        base = static_cast<const Byte*>(q);

        uint64_t hdr_len = 0;
        memcpy(&hdr_len, base, 8);
        check_ok(hdr_len > 0 && hdr_len <= file_size - 8, "bad safetensors header length in " + path);
        data_start = size_t(8 + hdr_len);
        string hdr_str(reinterpret_cast<const char*>(base + 8), size_t(hdr_len));
        Json hdr = parse_json(hdr_str);
        check_ok(hdr.kind == Json::JObj, "safetensors header not object");
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__") continue;
            const auto& v = kv.second;
            TensorView tv;
            tv.dtype = v.at("dtype").as_str();
            for (const auto& d : v.at("shape").as_arr()) {
                int64_t dim = d.as_i64();
                check_ok(dim >= 0, "negative tensor dim for " + kv.first);
                tv.shape.push_back(dim);
            }
            const auto& offs = v.at("data_offsets").as_arr();
            check_ok(offs.size() == 2, "bad data_offsets for " + kv.first);
            int64_t a64 = offs[0].as_i64(), b64 = offs[1].as_i64();
            check_ok(a64 >= 0 && b64 >= a64 && size_t(b64) <= file_size - data_start,
                     "tensor bounds for " + kv.first);
            size_t a = size_t(a64), b = size_t(b64);
            check_ok(b >= a && data_start + b <= file_size, "tensor bounds for " + kv.first);
            tv.ptr = base + data_start + a;
            tv.bytes = b - a;
            tensors.emplace(kv.first, std::move(tv));
        }
    }

    bool has(const string& name) const { return tensors.count(name) != 0; }
    const TensorView& get(const string& name) const {
        auto it = tensors.find(name);
        check_ok(it != tensors.end(), "missing safetensors key " + name);
        return it->second;
    }

    vector<float> read_f32(const string& name, bool add_one = false) const {
        const auto& tv = get(name);
        size_t n = size_t(tv.numel());
        vector<float> out(n);
        if (tv.dtype == "F32") {
            check_ok(tv.bytes == n * 4, "F32 size " + name);
            memcpy(out.data(), tv.ptr, n * 4);
        } else if (tv.dtype == "BF16") {
            check_ok(tv.bytes == n * 2, "BF16 size " + name);
            const auto* p = reinterpret_cast<const uint16_t*>(tv.ptr);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
        } else if (tv.dtype == "F16") {
            check_ok(tv.bytes == n * 2, "F16 size " + name);
            const auto* p = reinterpret_cast<const uint16_t*>(tv.ptr);
            for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
        } else {
            check_ok(false, "unsupported float dtype " + tv.dtype + " for " + name);
        }
        if (add_one) {
            for (size_t i = 0; i < n; ++i) out[i] += 1.0f;
        }
        return out;
    }

    vector<uint16_t> read_bf16(const string& name) const {
        const auto& tv = get(name);
        size_t n = size_t(tv.numel());
        vector<uint16_t> out(n);
        if (tv.dtype == "BF16") {
            check_ok(tv.bytes == n * 2, "BF16 size " + name);
            memcpy(out.data(), tv.ptr, n * 2);
        } else if (tv.dtype == "F16") {
            check_ok(tv.bytes == n * 2, "F16 size " + name);
            const auto* p = reinterpret_cast<const uint16_t*>(tv.ptr);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rn(f16_to_f32(p[i]));
        } else if (tv.dtype == "F32") {
            check_ok(tv.bytes == n * 4, "F32 size " + name);
            const auto* p = reinterpret_cast<const float*>(tv.ptr);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rn(p[i]);
        } else {
            check_ok(false, "unsupported bf16-convertible dtype " + tv.dtype + " for " + name);
        }
        return out;
    }
};

} } // namespace vf::lamq
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
