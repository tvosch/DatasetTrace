/**
 * fm_sampling_bench.cpp: FM-index size and query speed at different sampling
 * rates. Used by scripts/test_sampling.sh; not part of the production build.
 *
 * The FM-index type is csa_wt<wt_huff<rrr_vector<127>>, SA_DENS, ISA_DENS>.
 *   SA_DENS   one suffix-array sample per SA_DENS positions: locate (which text
 *             position / document a hit is in) walks up to ~SA_DENS LF steps.
 *   ISA_DENS  one inverse-SA sample per ISA_DENS text positions: extract (read
 *             text back) starts with up to ISA_DENS extra LF steps.
 * Production uses 32 / 64 (engine/src/cpp_engine.h, indexing/cpp/*.cpp).
 *
 * Two programs from one file, both compiled with -DSA_DENS=.. -DISA_DENS=..:
 *
 *   -DFM_BUILD, linked against parallel_sdsl (as cpp_indexing):
 *       fm_build DIR
 *     DIR holds text_data.sdsl, sa_data.sdsl, bwt_data.sdsl (from indexing.py
 *     steps 1-2). Writes DIR/data.fm9; the cache files are deleted, as in
 *     production. Prints one JSON line.
 *
 *   default, linked against sdsl (as the query engine):
 *       fm_query DIR QUERIES_HEX [madv_random 0|1] [TEXT_SDSL]
 *     Memory-maps DIR/data.fm9 and DIR/data_offset (as the engine does with
 *     load_to_ram=false) and runs, per query:
 *       count    backward search
 *       locate   text position of up to K_LOCATE occurrences
 *       snippet  extract 200 bytes either side of the first hit (1 thread)
 *       snippet_par  same, split over threads like Engine::_parallel_extract
 *       doc      extract the document holding the first hit (capped), split
 *                over threads like the engine
 *     Every operation runs twice: "cold" (this file's pages dropped from our
 *     mappings and from the page cache right before it) and "warm" (second
 *     pass, pages resident). Major page faults per operation are recorded:
 *     cold, they approximate random disk reads. Prints one JSON object.
 */

#ifndef SA_DENS
#define SA_DENS 32
#endif
#ifndef ISA_DENS
#define ISA_DENS 64
#endif

#include <sdsl/suffix_arrays.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using index_t = sdsl::csa_wt<sdsl::wt_huff<sdsl::rrr_vector<127>>, SA_DENS, ISA_DENS>;
using clk = std::chrono::steady_clock;

static double secs_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

#ifdef FM_BUILD

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s DIR\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    index_t idx;
    auto t0 = clk::now();
    sdsl::cache_config config(true, dir, "data");
    sdsl::construct(idx, dir + "/data", config, 1);
    const double build_s = secs_since(t0);
    t0 = clk::now();
    sdsl::store_to_file(idx, dir + "/data.fm9");
    std::printf("{\"sa_dens\": %d, \"isa_dens\": %d, \"build_s\": %.1f, \"store_s\": %.1f}\n",
                SA_DENS, ISA_DENS, build_s, secs_since(t0));
    return 0;
}

#else  // query benchmark

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fstream>
#include <sstream>
#include <thread>

static constexpr std::size_t K_LOCATE = 5;      // occurrences located per query
static constexpr std::size_t SNIPPET_CTX = 200; // bytes either side of a hit
static constexpr std::size_t DOC_CAP = 10000;   // max bytes extracted per document

// ---- page-cache control ----------------------------------------------------

// Drops the pages of the given files: first from this process's mappings
// (MADV_DONTNEED, safe for read-only MAP_PRIVATE file maps), then from the
// page cache (POSIX_FADV_DONTNEED only drops pages nobody has mapped).
struct Evictor {
    std::vector<std::string> paths;
    std::vector<ino_t> inodes;
    std::vector<int> fds;

    explicit Evictor(const std::vector<std::string>& ps) : paths(ps) {
        for (const auto& p : ps) {
            struct stat st{};
            if (stat(p.c_str(), &st) != 0) { std::perror(p.c_str()); std::exit(1); }
            inodes.push_back(st.st_ino);
            fds.push_back(open(p.c_str(), O_RDONLY));
        }
    }

    template <class F>
    void for_each_mapping(F f) const {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            unsigned long lo, hi, off, ino;
            char perms[8], dev[16];
            if (std::sscanf(line.c_str(), "%lx-%lx %7s %lx %15s %lu", &lo, &hi, perms, &off, dev, &ino) != 6)
                continue;
            if (std::find(inodes.begin(), inodes.end(), (ino_t)ino) != inodes.end())
                f((void*)lo, hi - lo);
        }
    }

    void evict() const {
        for_each_mapping([](void* a, std::size_t n) { madvise(a, n, MADV_DONTNEED); });
        for (int fd : fds) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }

    void madv_random() const {
        for_each_mapping([](void* a, std::size_t n) { madvise(a, n, MADV_RANDOM); });
    }

    // Fraction of the first file's pages in the page cache (mincore on a fresh map).
    double resident_fraction() const {
        const int fd = fds[0];
        const off_t size = lseek(fd, 0, SEEK_END);
        void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) return -1;
        const long page = sysconf(_SC_PAGESIZE);
        const std::size_t pages = (size + page - 1) / page;
        std::vector<unsigned char> vec(pages);
        mincore(m, size, vec.data());
        std::size_t res = 0;
        for (auto v : vec) res += v & 1;
        munmap(m, size);
        return double(res) / pages;
    }
};

// Page faults so far: major (page read from disk) and minor (page already in
// the page cache, only our mapping was missing).
struct Faults { long maj, min; };
static Faults faults_self() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return {ru.ru_majflt, ru.ru_minflt};
}

// ---- statistics --------------------------------------------------------------

struct Series {
    std::vector<double> ms;
    std::vector<long> flt, minflt;
    std::vector<double> bytes;  // for extract ops; empty otherwise
    void add(double m, Faults f0, double b = -1) {
        const Faults f1 = faults_self();
        ms.push_back(m); flt.push_back(f1.maj - f0.maj); minflt.push_back(f1.min - f0.min);
        if (b >= 0) bytes.push_back(b);
    }
};

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (std::size_t)(p * (v.size() - 1) + 0.5))];
}

static std::string series_json(const Series& s) {
    double sum_ms = 0, sum_f = 0, sum_b = 0, sum_min = 0;
    for (auto x : s.minflt) sum_min += x;
    for (auto x : s.ms) sum_ms += x;
    for (auto x : s.flt) sum_f += x;
    for (auto x : s.bytes) sum_b += x;
    std::vector<double> f(s.flt.begin(), s.flt.end());
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(3);
    o << "{\"n\": " << s.ms.size()
      << ", \"p50_ms\": " << pct(s.ms, 0.5) << ", \"p90_ms\": " << pct(s.ms, 0.9)
      << ", \"max_ms\": " << pct(s.ms, 1.0)
      << ", \"mean_ms\": " << (s.ms.empty() ? 0 : sum_ms / s.ms.size())
      << ", \"mean_majflt\": " << (s.flt.empty() ? 0 : sum_f / s.flt.size())
      << ", \"p90_majflt\": " << pct(f, 0.9)
      << ", \"mean_minflt\": " << (s.minflt.empty() ? 0 : sum_min / s.minflt.size());
    if (!s.bytes.empty()) o << ", \"mean_bytes\": " << sum_b / s.bytes.size();
    o << "}";
    return o.str();
}

// FNV-1a, to check every variant returns identical results.
struct Hash {
    uint64_t h = 1469598103934665603ULL;
    void add(const void* p, std::size_t n) {
        auto c = (const unsigned char*)p;
        for (std::size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ULL; }
    }
    void add(uint64_t x) { add(&x, sizeof x); }
    void add(const std::string& s) { add(s.data(), s.size()); }
};

// ---- operations ----------------------------------------------------------------

static std::string extract_par(const index_t& idx, std::size_t start, std::size_t end) {
    // Same split as Engine::_parallel_extract: [start, end), up to 10 threads.
    const std::size_t total = end - start;
    if (total < 100) return sdsl::extract(idx, start, end - 1);
    const std::size_t nt = std::min(total / 100, std::size_t{10});
    const std::size_t chunk = (total + nt - 1) / nt;
    std::vector<std::string> seg(nt);
    std::vector<std::thread> th;
    for (std::size_t i = 0; i < nt; ++i) {
        const std::size_t a = start + i * chunk;
        if (a >= end) break;
        const std::size_t b = std::min(a + chunk, end);
        th.emplace_back([&, i, a, b] { seg[i] = sdsl::extract(idx, a, b - 1); });
    }
    for (auto& t : th) t.join();
    std::string out;
    out.reserve(total);
    for (auto& s : seg) out += s;
    return out;
}

static std::string unhex(const std::string& h) {
    std::string s;
    s.reserve(h.size() / 2);
    for (std::size_t i = 0; i + 1 < h.size(); i += 2)
        s.push_back((char)std::stoi(h.substr(i, 2), nullptr, 16));
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s DIR QUERIES_HEX [madv_random 0|1] [TEXT_SDSL]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    const bool madv_random = argc > 3 && std::string(argv[3]) == "1";
    // Optional: the plain text (indexing.py's text_data.sdsl: 8-byte header,
    // then the bytes) to check every result against. Checks run outside the
    // timed sections, in the cold pass only. Mismatches go to stderr, one line
    // per query: "Q <i> <op> ...".
    const char* text = nullptr;
    std::size_t text_n = 0;
    if (argc > 4) {
        const int tfd = open(argv[4], O_RDONLY);
        const off_t tsz = lseek(tfd, 0, SEEK_END);
        text = (const char*)mmap(nullptr, tsz, PROT_READ, MAP_PRIVATE, tfd, 0) + 8;
        text_n = tsz - 8;
        close(tfd);
    }
    auto text_eq = [&](std::size_t a, const std::string& s) {
        return a + s.size() <= text_n && std::memcmp(text + a, s.data(), s.size()) == 0;
    };
    std::size_t bad_locate = 0, bad_snip = 0, bad_snip_par = 0, bad_doc = 0, checked_locate = 0;

    std::vector<std::string> queries;
    {
        std::ifstream in(argv[2]);
        std::string line;
        while (std::getline(in, line))
            if (!line.empty()) queries.push_back(unhex(line));
    }

    const std::string fm_path = dir + "/data.fm9";
    const std::string off_path = dir + "/data_offset";

    auto t0 = clk::now();
    // Never deleted: an mmap-loaded sdsl object must not run its destructor
    // (it would free() mapped memory); the engine does the same.
    auto* idx_ptr = new index_t();
    index_t& idx = *idx_ptr;
    if (!sdsl::load_from_file_(idx, fm_path)) { std::fprintf(stderr, "load failed\n"); return 1; }
    const double load_s = secs_since(t0);

    const int ofd = open(off_path.c_str(), O_RDONLY);
    const off_t off_size = lseek(ofd, 0, SEEK_END);
    auto* offsets = (const uint64_t*)mmap(nullptr, off_size, PROT_READ, MAP_PRIVATE, ofd, 0);
    close(ofd);
    const std::size_t doc_cnt = off_size / sizeof(uint64_t);
    const std::size_t n = idx.size();  // text length + terminal '\0'

    Evictor ev({fm_path, off_path});  // text (if given) is not evicted: not part of the index
    if (madv_random) ev.madv_random();

    struct stat st{};
    stat(fm_path.c_str(), &st);

    // Per-component sizes, to see where the bytes go.
    const double wt_b = sdsl::size_in_bytes(idx.wavelet_tree);
    const double sa_b = sdsl::size_in_bytes(idx.sa_sample);
    const double isa_b = sdsl::size_in_bytes(idx.isa_sample);

    ev.evict();
    const double resident_after_evict = ev.resident_fraction();

    // Index of the document holding text position p (same rule as the engine).
    auto doc_of = [&](std::size_t p) {
        std::size_t lo = 0, hi = doc_cnt;
        while (hi - lo > 1) {
            const std::size_t mid = (lo + hi) >> 1;
            if (offsets[mid] <= p) lo = mid; else hi = mid;
        }
        return lo;
    };

    const char* pass_names[2] = {"cold", "warm"};
    std::ostringstream out;
    out << "{\"sa_dens\": " << SA_DENS << ", \"isa_dens\": " << ISA_DENS
        << ", \"madv_random\": " << (madv_random ? "true" : "false")
        << ", \"text_len\": " << n << ", \"docs\": " << doc_cnt
        << ", \"queries\": " << queries.size()
        << ", \"file_bytes\": " << (long long)st.st_size
        << ", \"wt_bytes\": " << (long long)wt_b << ", \"sa_sample_bytes\": " << (long long)sa_b
        << ", \"isa_sample_bytes\": " << (long long)isa_b
        << ", \"bytes_per_text_byte\": " << double(st.st_size) / n
        << ", \"load_s\": " << load_s
        << ", \"resident_after_evict\": " << resident_after_evict;

    Hash hash;
    for (int pass = 0; pass < 2; ++pass) {
        const bool cold = pass == 0;
        Series count_s, locate_s, snip_s, snip_par_s, doc_s;
        auto before = [&] { if (cold) ev.evict(); return std::make_pair(clk::now(), faults_self()); };
        auto ms_since = [](clk::time_point t) { return 1000.0 * secs_since(t); };

        for (std::size_t qi = 0; qi < queries.size(); ++qi) {
            const auto& q = queries[qi];
            // count
            auto [t, f] = before();
            std::size_t lo = 0, hi = 0;
            const std::size_t cnt = sdsl::backward_search(idx, 0, n - 1, q.begin(), q.end(), lo, hi);
            count_s.add(ms_since(t), f);
            if (pass == 0) hash.add(cnt);
            if (cnt == 0) continue;

            // locate up to K_LOCATE occurrences, spread over [lo, hi]
            const std::size_t k = std::min<std::size_t>(cnt, K_LOCATE);
            std::size_t first_pos = 0;
            for (std::size_t i = 0; i < k; ++i) {
                const std::size_t rank = lo + (cnt * i) / k;
                auto [t2, f2] = before();
                const std::size_t pos = idx[rank];
                locate_s.add(ms_since(t2), f2);
                if (i == 0) first_pos = pos;
                if (pass == 0) hash.add(pos);
                if (pass == 0 && text) {
                    ++checked_locate;
                    if (!text_eq(pos, q)) {
                        ++bad_locate;
                        std::fprintf(stderr, "Q %zu locate cnt=%zu rank=%zu (lo+%zu) pos=%zu len=%zu\n",
                                     qi, cnt, rank, rank - lo, pos, q.size());
                    }
                }
            }

            // snippet around the first located hit
            const std::size_t s0 = first_pos > SNIPPET_CTX ? first_pos - SNIPPET_CTX : 0;
            const std::size_t s1 = std::min(first_pos + q.size() + SNIPPET_CTX, n - 1);
            {
                auto [t3, f3] = before();
                const std::string snip = sdsl::extract(idx, s0, s1 - 1);
                snip_s.add(ms_since(t3), f3, (double)snip.size());
                if (pass == 0) hash.add(snip);
                if (pass == 0 && text && !text_eq(s0, snip)) {
                    ++bad_snip;
                    std::fprintf(stderr, "Q %zu snippet [%zu,%zu)\n", qi, s0, s1);
                }
            }
            {
                auto [t4, f4] = before();
                const std::string snip = extract_par(idx, s0, s1);
                snip_par_s.add(ms_since(t4), f4, (double)snip.size());
                if (pass == 0) hash.add(snip);
                if (pass == 0 && text && !text_eq(s0, snip)) {
                    ++bad_snip_par;
                    std::fprintf(stderr, "Q %zu snippet_par [%zu,%zu)\n", qi, s0, s1);
                }
            }

            // the document holding that hit (first DOC_CAP bytes)
            {
                auto [t5, f5] = before();
                const std::size_t d = doc_of(first_pos);
                const std::size_t d0 = offsets[d] + 1;
                const std::size_t dend = d + 1 < doc_cnt ? offsets[d + 1] : n - 1;
                const std::size_t d1 = std::min(dend, d0 + DOC_CAP);
                const std::string doc = d0 < d1 ? extract_par(idx, d0, d1) : std::string();
                doc_s.add(ms_since(t5), f5, (double)doc.size());
                if (pass == 0) hash.add(doc);
                if (pass == 0 && text && !text_eq(d0, doc)) {
                    ++bad_doc;
                    std::size_t k = 0;
                    while (k < doc.size() && d0 + k < text_n && doc[k] == text[d0 + k]) ++k;
                    std::size_t k_end = 0;  // matching bytes counted from the end
                    while (k_end < doc.size() && doc[doc.size() - 1 - k_end] == text[d0 + doc.size() - 1 - k_end]) ++k_end;
                    std::fprintf(stderr, "Q %zu doc %zu [%zu,%zu) len=%zu first_diff=%zu last_diff=%zu\n",
                                 qi, d, d0, d1, doc.size(), d0 + k, d0 + doc.size() - 1 - k_end);
                }
            }
        }
        out << ", \"" << pass_names[pass] << "\": {"
            << "\"count\": " << series_json(count_s)
            << ", \"locate\": " << series_json(locate_s)
            << ", \"snippet\": " << series_json(snip_s)
            << ", \"snippet_par\": " << series_json(snip_par_s)
            << ", \"doc\": " << series_json(doc_s) << "}";
    }
    if (text)
        out << ", \"text_check\": {\"locate_checked\": " << checked_locate
            << ", \"locate_bad\": " << bad_locate << ", \"snippet_bad\": " << bad_snip
            << ", \"snippet_par_bad\": " << bad_snip_par << ", \"doc_bad\": " << bad_doc << "}";
    out << ", \"results_hash\": \"" << std::hex << hash.h << "\"}";
    std::printf("%s\n", out.str().c_str());
    std::fflush(stdout);
    std::_Exit(0);  // skip static destructors of the mapped index
}

#endif
