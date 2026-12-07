/**
 * sa_repair.cpp: fix the suffix-array order where the text repeats for more
 * than MIN_LCP bytes (audit I7). Runs as indexing.py step 2.4, after
 * `rust_indexing concat`.
 *
 *   sa_repair TEXT_SDSL SA_SDSL BWT_SDSL MIN_LCP
 *
 * Why: `rust_indexing merge` compares suffixes over at most `hacksize` bytes
 * (indexing.py passes _SA_MIN_CHUNK = 1,000), and each part carries only that
 * many bytes of overlap. Suffixes that agree on their first MIN_LCP bytes end
 * up in an arbitrary order. In HPLT3 web text that is 2-10% of all rows;
 * the FM-index's LF mapping is wrong there, so extract returns text from a
 * different copy and locate can return one copy twice.
 *
 * Order by the first MIN_LCP bytes is correct, so suffixes sharing that prefix
 * already sit next to each other: maximal runs of rows i..j where every
 * adjacent pair shares >= MIN_LCP bytes ("groups"). This tool finds every
 * group, sorts it by full suffix comparison (starting at byte MIN_LCP), and
 * rewrites the group's SA entries and BWT bytes in place. Rows outside groups
 * are not touched.
 *
 * Files are memory-mapped (SA and BWT read-write); nothing is loaded into
 * process memory except the group list (8 bytes per group) and one group at
 * a time. Text should
 * fit in the page cache for speed. Threads: OMP_NUM_THREADS.
 *
 * File layouts (sdsl): text and BWT are int_vector<8> (8-byte bit-length
 * header, then bytes; text ends with a single 0 byte); SA is int_vector<>
 * (8-byte bit length, 1-byte width, then little-endian packed values; widths
 * that are a multiple of 8 are byte-aligned, which `ratio` in indexing.py
 * guarantees).
 *
 * Prints one JSON line with counts and timings. Exit code 0 on success.
 *
 * Build: g++ -std=c++17 -O3 -fopenmp sa_repair.cpp -o sa_repair
 */
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using clk = std::chrono::steady_clock;
double secs_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "sa_repair: %s\n", msg.c_str());
    std::exit(1);
}

struct Mapped {
    unsigned char* p = nullptr;
    std::size_t size = 0;
    Mapped(const char* path, bool writable) {
        const int fd = open(path, writable ? O_RDWR : O_RDONLY);
        if (fd < 0) die(std::string("cannot open ") + path);
        struct stat st{};
        fstat(fd, &st);
        size = st.st_size;
        void* m = mmap(nullptr, size, writable ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) die(std::string("cannot mmap ") + path);
        p = (unsigned char*)m;
    }
    // No msync: the next step reads these files on the same node, through the
    // page cache, which already holds the changes. A forced sync cost ~55 s
    // on GPFS for a 10 MB test (the kernel writes the pages back by itself).
    ~Mapped() {
        if (p) munmap(p, size);
    }
};

uint64_t read_u64(const unsigned char* p) {
    uint64_t x;
    std::memcpy(&x, p, 8);
    return x;
}

// A group: rows chunk_start + off .. + len - 1. 8 bytes, as there can be
// over a billion groups per shard (1.49 G in HPLT3 shard 17).
struct Group {
    uint32_t off, len;
};

// Process CPU time and page faults, to tell compute from I/O wait.
struct Usage {
    double user_s = 0, sys_s = 0;
    long maj = 0, min = 0;
    static Usage now() {
        struct rusage r{};
        getrusage(RUSAGE_SELF, &r);
        Usage u;
        u.user_s = r.ru_utime.tv_sec + r.ru_utime.tv_usec / 1e6;
        u.sys_s = r.ru_stime.tv_sec + r.ru_stime.tv_usec / 1e6;
        u.maj = r.ru_majflt;
        u.min = r.ru_minflt;
        return u;
    }
    Usage operator-(const Usage& o) const { return {user_s - o.user_s, sys_s - o.sys_s, maj - o.maj, min - o.min}; }
    std::string json() const {
        char b[160];
        std::snprintf(b, sizeof b, "{\"user_s\": %.1f, \"sys_s\": %.1f, \"major_faults\": %ld, \"minor_faults\": %ld}",
                      user_s, sys_s, maj, min);
        return b;
    }
};

// Group-size buckets for the profile: <=2, <=16, <=256, <=4096, more.
constexpr int N_BUCKETS = 5;
const char* const BUCKET_NAMES[N_BUCKETS] = {"2", "3-16", "17-256", "257-4096", ">4096"};
int bucket_of(std::size_t len) {
    return len <= 2 ? 0 : len <= 16 ? 1 : len <= 256 ? 2 : len <= 4096 ? 3 : 4;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s TEXT_SDSL SA_SDSL BWT_SDSL MIN_LCP\n", argv[0]);
        return 1;
    }
    const std::size_t H = std::stoul(argv[4]);
    if (H == 0) die("MIN_LCP must be > 0");
    const auto t_start = clk::now();

    Mapped text_f(argv[1], false), sa_f(argv[2], true), bwt_f(argv[3], true);
    if (text_f.size < 8 || bwt_f.size < 8 || sa_f.size < 9) die("file too small");
    const std::size_t n = read_u64(text_f.p) / 8;
    const unsigned char* T = text_f.p + 8;
    const std::size_t sa_bits = read_u64(sa_f.p);
    const unsigned width = sa_f.p[8];
    if (width == 0 || width > 64 || width % 8 != 0)
        die("SA width " + std::to_string(width) + " is not a whole number of bytes");
    const std::size_t wb = width / 8;
    const std::size_t m = sa_bits / width;
    unsigned char* SA = sa_f.p + 9;
    const std::size_t nb = read_u64(bwt_f.p) / 8;
    unsigned char* BWT = bwt_f.p + 8;
    if (m != n || nb != n) die("sizes differ: text " + std::to_string(n) + ", SA " + std::to_string(m) +
                               ", BWT " + std::to_string(nb));
    if (8 + n > text_f.size || 9 + m * wb > sa_f.size || 8 + n > bwt_f.size) die("file shorter than its header");
    if (n < 2) {
        std::printf("{\"text_bytes\": %zu, \"groups\": 0}\n", n);
        return 0;
    }
    const uint64_t mask = wb == 8 ? ~uint64_t{0} : (uint64_t{1} << width) - 1;
    auto sa_get = [&](std::size_t i) {
        uint64_t x = 0;
        std::memcpy(&x, SA + i * wb, wb);  // little-endian
        return (std::size_t)(x & mask);
    };
    auto sa_set = [&](std::size_t i, uint64_t v) { std::memcpy(SA + i * wb, &v, wb); };

    // Rows i and i+1 belong to the same group if their suffixes share >= H bytes.
    auto linked = [&](std::size_t i) {
        const std::size_t a = sa_get(i), b = sa_get(i + 1);
        if (a >= n || b >= n) die("SA value out of range at row " + std::to_string(i));
        if (n - a < H || n - b < H) return false;
        return T[a] == T[b] && std::memcmp(T + a, T + b, H) == 0;
    };

    // ---- pass 1: find groups -------------------------------------------------
    // A chunk owns the groups that start inside it; a group may run past the
    // chunk end. Rows continuing a group from the previous chunk are skipped.
    auto t1 = clk::now();
    const Usage u1 = Usage::now();
    const std::size_t CHUNK = std::size_t{1} << 20;
    const std::size_t n_chunks = (m + CHUNK - 1) / CHUNK;
    std::vector<std::vector<Group>> chunk_groups(n_chunks);
#pragma omp parallel for schedule(dynamic, 4)
    for (std::size_t c = 0; c < n_chunks; ++c) {
        const std::size_t c0 = c * CHUNK, c1 = std::min(m, c0 + CHUNK);
        std::size_t i = c0;
        while (i < c1 && i > 0 && linked(i - 1)) ++i;  // inside a group started earlier
        auto& out = chunk_groups[c];
        while (i < c1) {
            if (i + 1 < m && linked(i)) {
                std::size_t e = i + 1;
                while (e + 1 < m && linked(e)) ++e;
                if (e - i + 1 > UINT32_MAX) die("group of more than 2^32 rows at row " + std::to_string(i));
                out.push_back({(uint32_t)(i - c0), (uint32_t)(e - i + 1)});
                i = e + 1;  // linked(e) is false: e + 1 starts fresh
            } else {
                ++i;
            }
        }
    }
    const double find_s = secs_since(t1);
    const Usage u2 = Usage::now();
    std::size_t n_groups = 0, rows_in_groups = 0, max_group = 0;
    std::vector<std::size_t> bucket_groups(N_BUCKETS, 0), bucket_rows(N_BUCKETS, 0);
    for (auto& cg : chunk_groups)
        for (auto& g : cg) {
            ++n_groups;
            rows_in_groups += g.len;
            max_group = std::max<std::size_t>(max_group, g.len);
            ++bucket_groups[bucket_of(g.len)];
            bucket_rows[bucket_of(g.len)] += g.len;
        }

    // ---- pass 2: sort each group by full suffix, fix SA and BWT ----------------
    // All members share their first H bytes, so comparison starts at byte H.
    // The text ends with a unique 0 byte, so two suffixes always differ before
    // either one ends; the end check is only a guard.
    // Per-thread counters for the profile: compares, and bytes compared past H
    // (counted per step, so an upper bound by at most one step per compare).
    static thread_local std::size_t tl_cmp = 0, tl_bytes = 0;
    auto less = [&](std::size_t a, std::size_t b) {
        std::size_t k = H;
        ++tl_cmp;
        for (;;) {
            if (a + k >= n || b + k >= n) { tl_bytes += k - H; return a + k >= n && b + k < n; }
            // 64 bytes first, then 4 KB: most pairs differ early, and the
            // byte count below is then accurate to within one step.
            const std::size_t step = std::min<std::size_t>({n - a - k, n - b - k, k == H ? std::size_t{64} : std::size_t{4096}});
            const int c = std::memcmp(T + a + k, T + b + k, step);
            if (c != 0) { tl_bytes += k - H + step; return c < 0; }
            k += step;
        }
    };
    auto t2 = clk::now();
    std::atomic<std::size_t> groups_changed{0}, rows_changed{0}, compares{0}, cmp_bytes{0};
    std::vector<double> bucket_s(N_BUCKETS, 0.0), thread_busy(omp_get_max_threads(), 0.0);
    double max_group_s = 0;
    // Work goes chunk by chunk in suffix-array order, so the SA and BWT pages
    // are read and written front to back. Profiling (job 30159798, 38 GB
    // shard) showed why: taking the biggest groups first jumped across the
    // whole memory-mapped SA, every 5-byte write dirtied a random page, and
    // the threads spent most of the time waiting for page writeback (9.5 M
    // major faults, 73 min). In SA order: 9.5 k major faults, 15 min with 64
    // threads, 8 min with 192. Groups are small (largest 76 k rows in HPLT3),
    // so chunks balance well.
#pragma omp parallel
    {
        std::vector<std::size_t> pos;
        double my_bucket_s[N_BUCKETS] = {0}, my_max = 0;
        const auto t_thread = clk::now();
        tl_cmp = tl_bytes = 0;
#pragma omp for schedule(dynamic, 1) nowait
        for (std::size_t c = 0; c < n_chunks; ++c) {
          for (const Group g : chunk_groups[c]) {
            const std::size_t start = c * CHUNK + g.off;
            const auto tg = clk::now();
            struct Timer {  // adds this group's time to its bucket on every exit path
                const clk::time_point t; double* slot; double* mx;
                ~Timer() { const double d = secs_since(t); *slot += d; if (d > *mx) *mx = d; }
            } timer{tg, &my_bucket_s[bucket_of(g.len)], &my_max};
            pos.resize(g.len);
            for (std::size_t k = 0; k < g.len; ++k) pos[k] = sa_get(start + k);
            if (g.len == 2) {
                // 79% of groups are pairs: one comparison decides (suffixes
                // are distinct), instead of is_sorted plus std::sort.
                if (!less(pos[1], pos[0])) continue;
                std::swap(pos[0], pos[1]);
            } else {
                if (std::is_sorted(pos.begin(), pos.end(), less)) continue;
                std::sort(pos.begin(), pos.end(), less);
            }
            std::size_t changed = 0;
            for (std::size_t k = 0; k < g.len; ++k) {
                const std::size_t row = start + k;
                const std::size_t p = pos[k];
                if (sa_get(row) != p) {
                    ++changed;
                    sa_set(row, p);
                }
                BWT[row] = T[p ? p - 1 : n - 1];
            }
            if (changed) {
                ++groups_changed;
                rows_changed += changed;
            }
          }
          std::vector<Group>().swap(chunk_groups[c]);
        }
        compares += tl_cmp;
        cmp_bytes += tl_bytes;
#pragma omp critical
        {
            for (int b = 0; b < N_BUCKETS; ++b) bucket_s[b] += my_bucket_s[b];
            max_group_s = std::max(max_group_s, my_max);
            thread_busy[omp_get_thread_num()] = secs_since(t_thread);
        }
    }
    const double sort_s = secs_since(t2);
    const Usage u3 = Usage::now();
    std::string buckets = "[";
    for (int b = 0; b < N_BUCKETS; ++b) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s{\"rows\": \"%s\", \"groups\": %zu, \"members\": %zu, \"thread_s\": %.1f}",
                      b ? ", " : "", BUCKET_NAMES[b], bucket_groups[b], bucket_rows[b], bucket_s[b]);
        buckets += buf;
    }
    buckets += "]";
    double busy_min = 1e300, busy_max = 0;
    for (double x : thread_busy) { busy_min = std::min(busy_min, x); busy_max = std::max(busy_max, x); }

    std::printf("{\"text_bytes\": %zu, \"min_lcp\": %zu, \"threads\": %d, \"groups\": %zu, "
                "\"rows_in_groups\": %zu, \"max_group_rows\": %zu, \"groups_reordered\": %zu, "
                "\"rows_moved\": %zu, \"find_s\": %.1f, \"sort_s\": %.1f, \"total_s\": %.1f, "
                "\"profile\": {\"find\": %s, \"sort\": %s, \"compares\": %zu, \"compare_bytes\": %zu, "
                "\"max_group_s\": %.2f, \"thread_s_min\": %.1f, \"thread_s_max\": %.1f, \"buckets\": %s}}\n",
                n, H, omp_get_max_threads(), n_groups, rows_in_groups, max_group,
                groups_changed.load(), rows_changed.load(), find_s, sort_s, secs_since(t_start),
                (u2 - u1).json().c_str(), (u3 - u2).json().c_str(), compares.load(), cmp_bytes.load(),
                max_group_s, busy_min, busy_max, buckets.c_str());
    return 0;
}
