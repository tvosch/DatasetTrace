/**
 * sa_repair.cpp: fix the suffix-array order where the text repeats for more
 * than MIN_LCP bytes (audit I7). Runs as indexing.py step 2.4, after
 * `rust_indexing concat`.
 *
 *   sa_repair TEXT_SDSL SA_SDSL BWT_SDSL MIN_LCP
 *
 * Why: `rust_indexing merge` compares suffixes over at most `hacksize` bytes
 * (indexing.py passes _SA_MIN_CHUNK = 1,000). Suffixes that agree on their
 * first H = MIN_LCP bytes end up in an arbitrary order; the FM-index's LF
 * mapping is wrong there, so extract returns text from a different copy and
 * locate can return one copy twice.
 *
 * Order by the first H bytes is correct, so suffixes sharing that prefix sit
 * next to each other in the suffix array: a "group". Each group is sorted by
 * full suffix order, and its SA entries and BWT bytes are rewritten in place.
 * Rows outside groups are not touched.
 *
 * How: comparing the suffixes byte by byte costs O(L^2) for a repeat of L
 * bytes, because each of its L start positions reads up to L bytes. That took
 * days for chat logs that repeat the conversation so far. Instead:
 *  1. link:    one bit per row, set if it shares >= H bytes with the next row.
 *  2. anchors: the position with the smallest hash in every window of W bytes
 *     (about 2/W of all positions). Which one is picked depends only on the
 *     bytes in the window, so all members of a group have their first anchor
 *     at the same distance.
 *  3. rank:    an anchor's first rank is the first row of its group. Anchors
 *     with the same rank are told apart by the rank of an anchor further on,
 *     inside the H bytes they share; that distance doubles every round
 *     (prefix doubling), so a repeat of L bytes takes log2(L/H) rounds.
 *  4. sort:    each group by the rank of its members' first anchor.
 *  5. check:   every row of the result, also those outside groups; a wrong
 *     order or BWT byte is an error (exit code 1).
 *
 * Memory besides the mapped files: 1 bit per row, 1.14 bits per byte of text,
 * and up to 40 bytes per anchor. Text should fit in the page cache for speed.
 * Threads: OMP_NUM_THREADS.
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
#include <sys/stat.h>
#include <unistd.h>

#include <parallel/algorithm>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using clk = std::chrono::steady_clock;
double secs_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "sa_repair: %s\n", msg.c_str());
    std::_Exit(1);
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

// Zeroed memory in huge pages where possible: it is read in random order.
template <class T>
struct Array {
    T* p = nullptr;
    std::size_t bytes = 0;
    explicit Array(std::size_t count) : bytes(std::max<std::size_t>(count, 1) * sizeof(T)) {
        void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) die("out of memory: " + std::to_string(bytes) + " bytes");
        madvise(m, bytes, MADV_HUGEPAGE);
        p = (T*)m;
    }
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
    ~Array() { munmap(p, bytes); }
    T& operator[](std::size_t i) { return p[i]; }
    const T& operator[](std::size_t i) const { return p[i]; }
};

uint64_t read_u64(const unsigned char* p) {
    uint64_t x;
    std::memcpy(&x, p, 8);
    return x;
}

// One bit per text position, with the number of set bits before each block, so
// a lookup touches one cache line.
struct AnchorSet {
    static constexpr std::size_t BITS = 448;
    struct alignas(64) Block {
        uint64_t before;
        uint64_t w[7];
    };
    std::size_t n_blocks;
    Array<Block> b;
    explicit AnchorSet(std::size_t n) : n_blocks(n / BITS + 1), b(n_blocks) {}
    void set(std::size_t p) {
        const std::size_t r = p % BITS;
        __atomic_fetch_or(&b[p / BITS].w[r / 64], uint64_t{1} << (r % 64), __ATOMIC_RELAXED);
    }
    bool has(std::size_t p) const {
        const std::size_t r = p % BITS;
        return b[p / BITS].w[r / 64] >> (r % 64) & 1;
    }
    // Number of anchors before p.
    std::size_t index(std::size_t p) const {
        const Block& k = b[p / BITS];
        const std::size_t r = p % BITS;
        std::size_t c = k.before;
        for (std::size_t i = 0; i < r / 64; ++i) c += __builtin_popcountll(k.w[i]);
        return c + __builtin_popcountll(k.w[r / 64] & ((uint64_t{1} << (r % 64)) - 1));
    }
    void prefetch(std::size_t p) const { __builtin_prefetch(&b[p / BITS]); }
    std::size_t count_up() {
        std::size_t total = 0;
        std::vector<std::size_t> part(omp_get_max_threads() + 1, 0);
#pragma omp parallel
        {
            const std::size_t nt = omp_get_num_threads(), t = omp_get_thread_num();
            const std::size_t lo = n_blocks * t / nt, hi = n_blocks * (t + 1) / nt;
            std::size_t c = 0;
            for (std::size_t i = lo; i < hi; ++i)
                for (uint64_t x : b[i].w) c += __builtin_popcountll(x);
            part[t] = c;
#pragma omp barrier
#pragma omp single
            for (std::size_t i = 0; i < nt; ++i) { const std::size_t x = part[i]; part[i] = total; total += x; }
            c = part[t];
            for (std::size_t i = lo; i < hi; ++i) {
                b[i].before = c;
                for (uint64_t x : b[i].w) c += __builtin_popcountll(x);
            }
        }
        return total;
    }
};

// An anchor that still shares its rank with another one.
struct Tied {
    uint64_t rank, id, key;
};

constexpr std::size_t CHUNK = std::size_t{1} << 20;  // rows; a multiple of 64
constexpr std::size_t BIG_GROUP = std::size_t{1} << 18;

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
        std::printf("{\"text_bytes\": %zu, \"min_lcp\": %zu, \"groups\": 0, \"rows_in_groups\": 0, \"max_group_rows\": 0, "
                    "\"groups_reordered\": 0, \"rows_moved\": 0, \"total_s\": 0.0}\n", n, H);
        return 0;
    }
    const uint64_t mask = wb == 8 ? ~uint64_t{0} : (uint64_t{1} << width) - 1;
    auto sa_get = [&](std::size_t i) {
        uint64_t x = 0;
        std::memcpy(&x, SA + i * wb, wb);  // little-endian
        return (std::size_t)(x & mask);
    };
    auto sa_set = [&](std::size_t i, uint64_t v) { std::memcpy(SA + i * wb, &v, wb); };
    // Progress on stderr, only for a person who runs it by hand.
    const bool verbose = std::getenv("SA_REPAIR_VERBOSE") != nullptr;
    auto note = [&](const char* what, std::size_t x) {
        if (verbose) std::fprintf(stderr, "%8.1f s  %s %zu\n", secs_since(t_start), what, x);
    };

    // ---- 1. link: rows i and i+1 share >= H bytes ------------------------------
    auto t1 = clk::now();
    const std::size_t n_chunks = (m + CHUNK - 1) / CHUNK;
    Array<uint64_t> link(m / 64 + 1);
    std::atomic<bool> bad_sa{false};
    std::atomic<std::size_t> n_links{0};
#pragma omp parallel for schedule(dynamic, 4)
    for (std::size_t c = 0; c < n_chunks; ++c) {
        const std::size_t c0 = c * CHUNK, c1 = std::min(m - 1, c0 + CHUNK);
        std::size_t a = sa_get(c0), found = 0;
        if (a >= n) { bad_sa = true; continue; }
        for (std::size_t i = c0; i < c1; ++i) {
            if (i + 16 < m) __builtin_prefetch(T + std::min(sa_get(i + 16), n - 1));
            const std::size_t b = sa_get(i + 1);
            if (b >= n) { bad_sa = true; break; }
            if (n - a >= H && n - b >= H && T[a] == T[b] && std::memcmp(T + a, T + b, H) == 0) {
                link[i / 64] |= uint64_t{1} << (i % 64);
                ++found;
            }
            a = b;
        }
        n_links += found;
    }
    if (bad_sa) die("SA value out of range");
    const double find_s = secs_since(t1);
    note("rows linked:", n_links);
    auto linked = [&](std::size_t i) { return link[i / 64] >> (i % 64) & 1; };
    // End (exclusive) of the group that row i is in.
    auto group_end = [&](std::size_t i) {
        std::size_t k = i / 64;
        uint64_t x = ~link[k] & (~uint64_t{0} << (i % 64));  // the last row has no link, so this ends
        while (!x) x = ~link[++k];
        return k * 64 + __builtin_ctzll(x) + 1;
    };
    // First row of the group that row i is in.
    auto group_start = [&](std::size_t i) -> std::size_t {
        if (i == 0) return 0;
        std::size_t k = (i - 1) / 64;
        uint64_t x = ~link[k] & (~uint64_t{0} >> (63 - (i - 1) % 64));
        while (!x) {
            if (k == 0) return 0;
            x = ~link[--k];
        }
        return k * 64 + (63 - __builtin_clzll(x)) + 1;
    };

    // ---- 2. anchors --------------------------------------------------------------
    // The window of W positions reads USED bytes, all inside the H shared ones.
    // W = 1 (only for a tiny H, in tests) makes every position an anchor.
    auto t2 = clk::now();
    const std::size_t W = H < 32 ? 1 : std::min<std::size_t>(256, H / 4);
    const std::size_t USED = W == 1 ? 0 : W + 7;
    const std::size_t STEP = H - USED;
    auto hash = [&](std::size_t p) {
        const uint64_t x = (read_u64(T + p) ^ 0x9E3779B97F4A7C15ull) * 0xD6E8FEB86659FD93ull;
        return x ^ x >> 32;
    };
    // Position of the smallest hash in the window at a, the leftmost if equal.
    auto first_anchor = [&](std::size_t a) {
        if (W == 1) return a;
        uint64_t best = hash(a);
        std::size_t at = a;
        for (std::size_t p = a + 1; p < a + W; ++p) {
            const uint64_t h = hash(p);
            if (h < best) { best = h; at = p; }
        }
        return at;
    };
    AnchorSet anchors(n);
    std::size_t n_anchors = 0;
    if (n_links) {
        const std::size_t n_win = n >= std::max<std::size_t>(USED, 1) ? n - std::max<std::size_t>(USED, 1) + 1 : 0;
        const std::size_t BLOCK = std::size_t{1} << 24;
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t s = 0; s < n_win; s += BLOCK) {
            const std::size_t e = std::min(n_win, s + BLOCK);
            std::size_t at = first_anchor(s);
            anchors.set(at);
            if (W == 1) {
                for (std::size_t a = s + 1; a < e; ++a) anchors.set(a);
                continue;
            }
            uint64_t best = hash(at);
            for (std::size_t a = s + 1; a < e; ++a) {
                const std::size_t p = a + W - 1;  // enters the window
                const uint64_t h = hash(p);
                if (at < a) {  // the smallest one left the window
                    // In a run of one byte the next position has the same hash.
                    if (hash(a) == best && h >= best) at = a;
                    else { at = first_anchor(a); best = hash(at); }
                } else if (h < best) {
                    at = p;
                    best = h;
                } else {
                    continue;
                }
                anchors.set(at);
            }
        }
        n_anchors = anchors.count_up();
    }
    const double anchor_s = secs_since(t2);
    note("anchors:", n_anchors);
    {
        const std::size_t need = n_anchors * 40, ram = (std::size_t)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGE_SIZE);
        if (need > ram / 10 * 6) die("too many anchors (" + std::to_string(n_anchors) + ") for this node's memory");
    }

    // ---- 3. rank the anchors -------------------------------------------------------
    auto t3 = clk::now();
    Array<uint64_t> rank(n_anchors), next(n_anchors);
    int rounds = 0;
    std::size_t n_tied = 0;
    if (n_links) {
        // Row order, so anchors of one group are next to each other.
        std::vector<std::vector<Tied>> lists(n_chunks);
#pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t c = 0; c < n_chunks; ++c) {
            const std::size_t c0 = c * CHUNK, c1 = std::min(m, c0 + CHUNK);
            std::size_t start = group_start(c0);
            auto& out = lists[c];
            for (std::size_t i = c0; i < c1; ++i) {
                if (i + 32 < m) anchors.prefetch(sa_get(i + 32));
                if (i > c0 && !linked(i - 1)) start = i;
                const std::size_t p = sa_get(i);
                if (!anchors.has(p)) continue;
                const std::size_t id = anchors.index(p);
                rank[id] = start;
                if (start == i && !linked(i)) continue;
                next[id] = anchors.index(first_anchor(p + STEP));
                out.push_back({start, id, 0});
            }
            out.shrink_to_fit();
        }
        // Blocks that never split a set of tied anchors; a very big set is a
        // block of its own and is sorted by all threads.
        std::vector<std::size_t> at(n_chunks + 1, 0);
        for (std::size_t c = 0; c < n_chunks; ++c) at[c + 1] = at[c] + lists[c].size();
        std::size_t k = at[n_chunks];
        Array<Tied> tied(k);
#pragma omp parallel for schedule(dynamic, 4)
        for (std::size_t c = 0; c < n_chunks; ++c) {
            std::copy(lists[c].begin(), lists[c].end(), tied.p + at[c]);
            std::vector<Tied>().swap(lists[c]);
        }
        n_tied = k;
        const std::size_t PART = std::size_t{1} << 16;
        while (k) {
            note("tied anchors:", k);
            if (++rounds > 64) die("ranking the anchors does not end; is the text's last byte unique?");
#pragma omp parallel for schedule(static)
            for (std::size_t i = 0; i < k; ++i) {
                if (i + 32 < k) __builtin_prefetch(&next[tied[i + 32].id]);
                if (i + 16 < k) __builtin_prefetch(&rank[next[tied[i + 16].id]]);
                tied[i].key = rank[next[tied[i].id]];
            }
            // A part owns the sets that start inside it.
            const std::size_t n_parts = (k + PART - 1) / PART;
            std::vector<std::pair<std::size_t, std::size_t>> big;
            const auto by_key = [](const Tied& x, const Tied& y) { return x.key < y.key; };
            const auto starts = [&](std::size_t i) { return i == 0 || tied[i].rank != tied[i - 1].rank; };
            std::vector<std::size_t> part_start(n_parts + 1, k);
#pragma omp parallel for schedule(dynamic, 16)
            for (std::size_t q = 0; q < n_parts; ++q) {
                std::size_t i = q * PART;
                const std::size_t e = std::min(k, i + PART);
                while (i < e && !starts(i)) ++i;
                part_start[q] = i < e ? i : k;
            }
            for (std::size_t q = n_parts; q-- > 0;) part_start[q] = std::min(part_start[q], part_start[q + 1]);
#pragma omp parallel for schedule(dynamic, 1)
            for (std::size_t q = 0; q < n_parts; ++q) {
                for (std::size_t i = part_start[q]; i < part_start[q + 1];) {
                    std::size_t j = i + 1;
                    while (j < part_start[q + 1] && tied[j].rank == tied[i].rank) ++j;
                    if (j - i > BIG_GROUP) {
#pragma omp critical
                        big.push_back({i, j});
                    } else {
                        std::sort(tied.p + i, tied.p + j, by_key);
                    }
                    i = j;
                }
            }
            for (auto [i, j] : big) __gnu_parallel::sort(tied.p + i, tied.p + j, by_key, __gnu_parallel::multiway_mergesort_tag());
            // New rank: the set's rank plus the place of the first with this key.
            // Then keep the ones that are still tied. In place: parts write
            // to their own start, and are moved together afterwards.
            std::vector<std::size_t> kept(n_parts, 0);
#pragma omp parallel for schedule(dynamic, 1)
            for (std::size_t q = 0; q < n_parts; ++q) {
                std::size_t w = part_start[q];
                for (std::size_t i = part_start[q]; i < part_start[q + 1];) {
                    const uint64_t r = tied[i].rank;
                    const std::size_t set = i;
                    while (i < part_start[q + 1] && tied[i].rank == r) {
                        const uint64_t key = tied[i].key;
                        const uint64_t new_rank = r + (i - set);
                        const std::size_t first = i;
                        // Entries are only overwritten behind i.
                        while (i < part_start[q + 1] && tied[i].rank == r && tied[i].key == key) ++i;
                        if (i - first == 1) {
                            rank[tied[first].id] = new_rank;
                        } else {
                            for (std::size_t x = first; x < i; ++x) {
                                const uint64_t id = tied[x].id;
                                rank[id] = new_rank;
                                tied[w++] = {new_rank, id, 0};
                            }
                        }
                    }
                }
                kept[q] = w - part_start[q];
            }
            std::size_t w = 0;
            for (std::size_t q = 0; q < n_parts; ++q) {
                if (w != part_start[q] && kept[q]) std::memmove(tied.p + w, tied.p + part_start[q], kept[q] * sizeof(Tied));
                w += kept[q];
            }
            k = w;
            // Double the distance. All reads come before all writes. The target
            // of a tied anchor was tied itself, so it has a next.
#pragma omp parallel for schedule(static)
            for (std::size_t i = 0; i < k; ++i) tied[i].key = next[next[tied[i].id]];
#pragma omp parallel for schedule(static)
            for (std::size_t i = 0; i < k; ++i) next[tied[i].id] = tied[i].key;
        }
    }
    const double rank_s = secs_since(t3);
    note("rounds:", rounds);

    // ---- 4. sort each group, fix SA and BWT -------------------------------------------
    // In suffix-array order, so the SA and BWT pages are read and written front
    // to back (jumping around made the threads wait for page writeback).
    auto t4 = clk::now();
    using Row = std::pair<uint64_t, uint64_t>;  // rank of the first anchor, position
    std::atomic<std::size_t> n_groups{0}, rows_in_groups{0}, groups_changed{0}, rows_changed{0};
    std::size_t max_group = 0;
    std::vector<std::pair<std::size_t, std::size_t>> big_groups;
    // Write a sorted group back. Returns true if the row changed.
    auto put_row = [&](std::size_t row, std::size_t p) {
        const bool moved = sa_get(row) != p;
        if (moved) sa_set(row, p);
        BWT[row] = T[p ? p - 1 : n - 1];
        return moved;
    };
#pragma omp parallel
    {
        std::vector<Row> rows;
        std::size_t my_groups = 0, my_rows = 0, my_max = 0, my_gc = 0, my_rc = 0;
#pragma omp for schedule(dynamic, 1)
        for (std::size_t c = 0; c < n_chunks; ++c) {
            const std::size_t c0 = c * CHUNK, c1 = std::min(m, c0 + CHUNK);
            // A chunk owns the groups that start inside it.
            std::size_t i = c0;
            if (i > 0 && linked(i - 1)) i = group_end(i);
            while (i < c1) {
                if (!link[i / 64] && i % 64 == 0) { i += 64; continue; }
                if (!linked(i)) { ++i; continue; }
                const std::size_t e = group_end(i), len = e - i;
                ++my_groups;
                my_rows += len;
                my_max = std::max(my_max, len);
                if (len > BIG_GROUP) {
#pragma omp critical
                    big_groups.push_back({i, e});
                    i = e;
                    continue;
                }
                rows.resize(len);
                const std::size_t p0 = sa_get(i), d = first_anchor(p0) - p0;
                if (e + 8 < m) __builtin_prefetch(T + sa_get(e + 8));
                for (std::size_t x = 0; x < len; ++x) {
                    rows[x].second = sa_get(i + x);
                    anchors.prefetch(rows[x].second + d);
                }
                for (auto& r : rows) {
                    r.first = anchors.index(r.second + d);
                    __builtin_prefetch(&rank[r.first]);
                }
                bool sorted = true;
                uint64_t last = 0;
                for (auto& r : rows) {
                    r.first = rank[r.first];
                    sorted &= r.first >= last;
                    last = r.first;
                }
                if (!sorted) {
                    std::sort(rows.begin(), rows.end());
                    ++my_gc;
                    for (std::size_t x = 0; x < len; ++x) my_rc += put_row(i + x, rows[x].second);
                }
                i = e;
            }
        }
        n_groups += my_groups;
        rows_in_groups += my_rows;
        groups_changed += my_gc;
        rows_changed += my_rc;
#pragma omp critical
        max_group = std::max(max_group, my_max);
    }
    const auto t_big = clk::now();
    for (auto [s, e] : big_groups) {
        const std::size_t len = e - s, p0 = sa_get(s), d = first_anchor(p0) - p0;
        Array<Row> rows(len);
#pragma omp parallel for schedule(static)
        for (std::size_t x = 0; x < len; ++x) {
            const std::size_t p = sa_get(s + x);
            rows[x] = {rank[anchors.index(p + d)], p};
        }
        __gnu_parallel::sort(rows.p, rows.p + len, __gnu_parallel::multiway_mergesort_tag());
        std::size_t changed = 0;
        // static: every thread writes its own stretch of rows
#pragma omp parallel for schedule(static) reduction(+ : changed)
        for (std::size_t x = 0; x < len; ++x) changed += put_row(s + x, rows[x].second);
        groups_changed += changed > 0;
        rows_changed += changed;
    }
    const double big_s = secs_since(t_big), sort_s = secs_since(t4);

    // ---- 5. check the whole suffix array --------------------------------------------------
    // Row i holds position p; the row of p - 1 is found from the BWT alone (its
    // byte's first row, plus how often that byte occurs before row i). If that
    // holds for every row, and the BWT has the right bytes, the order is right.
    note("rows moved:", rows_changed);
    auto t5 = clk::now();
    std::atomic<std::size_t> bad_order{0}, bad_bwt{0};
    {
        const std::size_t PIECE = std::size_t{1} << 24, n_pieces = (m + PIECE - 1) / PIECE;
        std::vector<std::vector<std::size_t>> before(n_pieces, std::vector<std::size_t>(256, 0));
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t c = 0; c < n_pieces; ++c) {
            std::vector<std::size_t> count(256, 0);
            for (std::size_t i = c * PIECE, e = std::min(m, i + PIECE); i < e; ++i) ++count[BWT[i]];
            before[c] = count;
        }
        std::size_t total = 0;
        for (int b = 0; b < 256; ++b)
            for (auto& x : before) { const std::size_t k = x[b]; x[b] = total; total += k; }
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t c = 0; c < n_pieces; ++c) {
            std::vector<std::size_t> at = before[c];
            std::size_t wrong = 0, wrong_bwt = 0;
            for (std::size_t i = c * PIECE, e = std::min(m, i + PIECE); i < e; ++i) {
                if (i + 32 < m) { const std::size_t q = sa_get(i + 32); __builtin_prefetch(T + (q ? q - 1 : 0)); }
                const std::size_t p = sa_get(i), prev = p ? p - 1 : n - 1;
                wrong_bwt += BWT[i] != T[prev];
                wrong += sa_get(at[BWT[i]]++) != prev;
            }
            bad_order += wrong;
            bad_bwt += wrong_bwt;
        }
    }
    const double check_s = secs_since(t5);
    if (bad_order || bad_bwt)
        die("the suffix array is still wrong: " + std::to_string(bad_order) + " row(s) out of order, " +
            std::to_string(bad_bwt) + " wrong BWT byte(s)");

    std::printf("{\"text_bytes\": %zu, \"min_lcp\": %zu, \"threads\": %d, \"groups\": %zu, "
                "\"rows_in_groups\": %zu, \"max_group_rows\": %zu, \"groups_reordered\": %zu, "
                "\"rows_moved\": %zu, \"anchors\": %zu, \"tied_anchors\": %zu, \"rounds\": %d, "
                "\"big_groups\": %zu, \"find_s\": %.1f, \"anchor_s\": %.1f, \"rank_s\": %.1f, "
                "\"sort_s\": %.1f, \"big_s\": %.1f, \"check_s\": %.1f, \"total_s\": %.1f}\n",
                n, H, omp_get_max_threads(), n_groups.load(), rows_in_groups.load(), max_group,
                groups_changed.load(), rows_changed.load(), n_anchors, n_tied, rounds,
                big_groups.size(), find_s, anchor_s, rank_s, sort_s, big_s, check_s, secs_since(t_start));
    return 0;
}
