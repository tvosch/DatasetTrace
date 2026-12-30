// thin_samples IN.fm9 OUT.fm9 KEEP_SA KEEP_ISA
// Copy an FM-index and keep only every KEEP_SA-th suffix-array sample and every
// KEEP_ISA-th inverse sample (64/128 with 4 2 gives 256/256). sdsl stores
// SA[i * dens] and ISA[i * dens] in order, so this equals an index built with
// the sparser setting. Everything else is copied byte for byte. The result is
// then read back and compared with the source: every byte and every kept sample.
//
// Needs only the sdsl in this repository, no container (thin_shards.sh compiles it).
#include <sdsl/suffix_arrays.hpp>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
static void die(const string& m) { cerr << "FAIL: " << m << endl; exit(1); }
static void copy_range(ifstream& in, ofstream& out, uint64_t from, uint64_t to) {
    vector<char> b(64 << 20);
    in.clear(); in.seekg(from);
    for (uint64_t left = to - from; left;) {
        uint64_t k = min<uint64_t>(left, b.size());
        if (!in.read(b.data(), k) || !out.write(b.data(), k)) die("copy");
        left -= k;
    }
}
static void same_range(ifstream& a, uint64_t from_a, ifstream& b, uint64_t from_b, uint64_t len) {
    vector<char> x(16 << 20), y(16 << 20);
    a.clear(); a.seekg(from_a);
    b.clear(); b.seekg(from_b);
    while (len) {
        const uint64_t k = min<uint64_t>(len, x.size());
        if (!a.read(x.data(), k) || !b.read(y.data(), k) || memcmp(x.data(), y.data(), k)) die("check: copied part differs");
        len -= k;
    }
}
// Where the text structure and the two sample lists end. Everything loaded with
// load_ is memory-mapped and never destroyed: the destructor would free() it.
struct Parts {
    uint64_t total, wt_end, isa_end, n;
    const sdsl::int_vector<0>* v[2];
    ifstream in;
    explicit Parts(const string& path) : in(path, ios::binary | ios::ate) {
        if (!in) die("open " + path);
        total = in.tellg(); in.seekg(0);
        auto& wt = *new sdsl::wt_huff<sdsl::rrr_vector<127>>; wt.load_(in, path);
        n = wt.size(); wt_end = in.tellg();
        for (auto& p : v) { auto& x = *new sdsl::int_vector<0>; x.load_(in, path); p = &x; }
        isa_end = in.tellg();
        if (!in || isa_end >= total) die("not a complete FM-index: " + path);
    }
};
int main(int argc, char** argv) {
    if (argc != 5) die("usage: thin_samples IN OUT KEEP_SA KEEP_ISA");
    const string src = argv[1], dst = argv[2], tmp = dst + ".tmp";
    const uint64_t keep[2] = {stoull(argv[3]), stoull(argv[4])};
    auto t0 = chrono::steady_clock::now();
    if (!keep[0] || !keep[1]) die("KEEP must be at least 1");
    Parts a(src);
    ofstream out(tmp, ios::binary); if (!out) die("open " + tmp);
    copy_range(a.in, out, 0, a.wt_end);
    for (int k = 0; k < 2; ++k) {
        const auto& v = *a.v[k];
        const uint64_t m = (v.size() + keep[k] - 1) / keep[k];
        const uint8_t w = v.width();
        cout << (k ? "ISA" : "SA") << " samples " << v.size() << " -> " << m << ", " << int(w) << " bits" << endl;
        sdsl::int_vector<0>::write_header(m * w, w, out);
        // Written in pieces of a multiple of 64 entries: whole 64-bit words.
        const uint64_t P = 64 << 18;
        for (uint64_t i0 = 0; i0 < m; i0 += P) {
            const uint64_t n = min(P, m - i0);
            sdsl::int_vector<0> x(n, 0, w);
            for (uint64_t i = 0; i < n; ++i) x[i] = v[(i0 + i) * keep[k]];
            out.write(reinterpret_cast<const char*>(x.data()), ((n * w + 63) / 64) * 8);
        }
    }
    copy_range(a.in, out, a.isa_end, a.total);
    out.close(); if (!out) die("write");

    Parts b(tmp);
    if (a.n != b.n || a.wt_end != b.wt_end || a.total - a.isa_end != b.total - b.isa_end) die("check: layout differs");
    same_range(a.in, 0, b.in, 0, a.wt_end);
    same_range(a.in, a.isa_end, b.in, b.isa_end, a.total - a.isa_end);
    for (int k = 0; k < 2; ++k) {
        const auto &x = *a.v[k], &y = *b.v[k];
        if (y.width() != x.width() || y.size() != (x.size() + keep[k] - 1) / keep[k]) die("check: number of samples");
        for (uint64_t i = 0; i < y.size(); ++i)
            if (y[i] != x[i * keep[k]]) die("check: sample " + to_string(i));
    }
    if (rename(tmp.c_str(), dst.c_str())) die("rename");
    printf("n %.2f GB, %.2f -> %.2f GB (%.1f%%), all checked, in %.0f s\n", a.n / 1e9, a.total / 1e9, b.total / 1e9,
           100.0 * b.total / a.total, chrono::duration<double>(chrono::steady_clock::now() - t0).count());
}
