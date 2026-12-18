// Co-simulation testbench for the emitted `npu_top` (Verilator --cc --exe).
//
// Closed-loop driver: models the off-chip memory (byte-addressable, 1-cycle
// read latency) and the uop boot ROM exactly like the Rust `Harness`
// (crates/sdac-arch/src/harness.rs), runs the boot segment and then the
// main subroutine (two start entries at `0` / `main_pc`, no reset between,
// mirroring `Harness::run_single_pass`), and compares the final off-chip
// state against the golden-staged expectation bit for bit.
//
// Files (all in the directory given as argv[1]):
//   meta.txt       key=value: bus_bytes, ext_len, uop_count, main_pc, cap
//   uops.bin       uop_count x 24 bytes (6 little-endian u32 words per uop)
//   ext_init.bin   ext_len bytes (initial off-chip memory)
//   ext_expect.bin ext_len bytes (expected off-chip memory after halt)
//   mask.bin       optional, ext_len bytes of 0/1: bytes to compare (1) or
//                  skip (0). The driver masks the beat-padded tails of
//                  narrow region rows, which hold on-chip residue rather
//                  than architectural state.
//
// Exit status: 0 = halt + bit-exact, 1 = mismatch / cap overrun,
// 2 = self-test (MBIST) failure, 3 = bad input files.
//
// Requires a 64-bit DMA bus (bus_bytes == 8): the wide ports map to
// Verilator vluint64_t CAPI members.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "Vnpu_top.h"

namespace {

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  out.resize(n > 0 ? (size_t)n : 0);
  size_t got = n > 0 ? fread(out.data(), 1, out.size(), f) : 0;
  fclose(f);
  return got == out.size();
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <dir-with-meta.txt>\n", argv[0]);
    return 3;
  }
  const std::string dir = argv[1];

  // ---- meta (small key=value header, one key per line) ----
  {
    FILE *f = fopen((dir + "/meta.txt").c_str(), "r");
    if (!f) {
      std::fprintf(stderr, "cannot open %s/meta.txt\n", dir.c_str());
      return 3;
    }
    char line[256];
    uint64_t k_bus = 0, k_ext = 0, k_uops = 0, k_cap = 0, k_main = 0;
    bool have_bus = false, have_ext = false, have_uops = false, have_cap = false,
         have_main = false;
    while (fgets(line, sizeof line, f)) {
      if (strncmp(line, "bus_bytes=", 10) == 0) {
        k_bus = strtoull(line + 10, nullptr, 10);
        have_bus = true;
      } else if (strncmp(line, "ext_len=", 8) == 0) {
        k_ext = strtoull(line + 8, nullptr, 10);
        have_ext = true;
      } else if (strncmp(line, "uop_count=", 10) == 0) {
        k_uops = strtoull(line + 10, nullptr, 10);
        have_uops = true;
      } else if (strncmp(line, "cap=", 4) == 0) {
        k_cap = strtoull(line + 4, nullptr, 10);
        have_cap = true;
      } else if (strncmp(line, "main_pc=", 8) == 0) {
        k_main = strtoull(line + 8, nullptr, 10);
        have_main = true;
      }
    }
    fclose(f);
    if (!have_bus || !have_ext || !have_uops || !have_cap || !have_main) {
      std::fprintf(stderr, "meta.txt missing keys\n");
      return 3;
    }
    if (k_bus != 8) {
      std::fprintf(stderr, "tb supports a 64-bit bus only (bus_bytes=%llu)\n",
                   (unsigned long long)k_bus);
      return 3;
    }
    const size_t ext_len = (size_t)k_ext;
    const size_t uop_count = (size_t)k_uops;
    const uint64_t cap = k_cap;

    std::vector<uint8_t> uops, ext, expect;
    if (!read_file(dir + "/uops.bin", uops) || uops.size() != uop_count * 24) {
      std::fprintf(stderr, "bad uops.bin (want %zu bytes)\n", uop_count * 24);
      return 3;
    }
    if (!read_file(dir + "/ext_init.bin", ext) || ext.size() != ext_len) {
      std::fprintf(stderr, "bad ext_init.bin (want %zu bytes)\n", ext_len);
      return 3;
    }
    if (!read_file(dir + "/ext_expect.bin", expect) || expect.size() != ext_len) {
      std::fprintf(stderr, "bad ext_expect.bin (want %zu bytes)\n", ext_len);
      return 3;
    }

    Vnpu_top *top = new Vnpu_top;

    // ---- reset: rst_n low for 4 cycles, then release (harness parity) ----
    auto cycle = [&top]() {
      top->clk = 0;
      top->eval();
      top->clk = 1;
      top->eval();
    };
    for (int i = 0; i < 4; i++) cycle();
    top->rst_n = 1;
    cycle();

    // ---- boot-load the uop ROM (1 cycle per uop) ----
    // The 192-bit `uop_load_data` port is exposed by Verilator as VlWide<6>
    // (six 32-bit little-endian words, word 0 = bits [31:0]), NOT a byte
    // array: write whole words, never index past word 5.
    for (size_t i = 0; i < uop_count; i++) {
      top->uop_load_valid = 1;
      top->uop_load_addr = (vluint32_t)i;
      const uint8_t *w = uops.data() + i * 24;
      for (int wd = 0; wd < 6; wd++) {
        const uint32_t v = (uint32_t)w[4 * wd] | ((uint32_t)w[4 * wd + 1] << 8) |
                           ((uint32_t)w[4 * wd + 2] << 16) |
                           ((uint32_t)w[4 * wd + 3] << 24);
        top->uop_load_data[wd] = (vluint32_t)v;
      }
      cycle();
      top->uop_load_valid = 0;
    }

    // ---- run the segments to halt, modeling the off-chip interface ----
    // The ROM is `[boot, ...subroutines]`: enter boot at PC 0, run to
    // halt, then enter the main subroutine at `main_pc` (mirroring
    // Harness::run_single_pass) — no reset between segments. `pos_offset`
    // is 0 for the single-pass flow.
    const uint64_t main_pc = k_main;
    uint64_t cycles = 0;
    uint64_t dma_bytes = 0;
    bool pending = false;
    uint32_t pending_addr = 0;
    // 0 = halted, 1 = no halt within cap, 2 = self-test failure.
    auto start_and_run = [&](uint32_t pc) -> int {
      top->pos_offset = 0;
      top->start_pc = pc;
      top->start = 1;
      cycle();
      top->start = 0;
      for (uint64_t c = 0; c < cap; c++) {
        if (pending) {
          uint64_t w = 0;
          for (int i = 0; i < 8; i++) {
            size_t a = (size_t)pending_addr + i;
            uint8_t byte = a < ext_len ? ext[a] : 0;
            w |= (uint64_t)byte << (8 * i);
          }
          top->dma_rdata = (vluint64_t)w;
          pending = false;
        }
        cycle();
        cycles++;
        if (top->selftest_fail) {
          std::fprintf(stderr, "COSIM SELFTEST-FAIL at cycle %llu\n",
                       (unsigned long long)cycles);
          return 2;
        }
        if (top->dma_req_valid) {
          dma_bytes += 8;
          uint32_t addr = (uint32_t)top->dma_req_addr;
          if (top->dma_req_we) {
            uint64_t data = (uint64_t)top->dma_req_data;
            uint8_t be = (uint8_t)top->dma_req_be;
            // Byte enables gate the commit: the store beat is zero-padded
            // past the row's data bytes (doc 4.7), so only enabled bytes
            // land off-chip.
            for (int i = 0; i < 8; i++) {
              if (!((be >> i) & 1)) continue;
              size_t a = (size_t)addr + i;
              if (a < ext_len) ext[a] = (uint8_t)(data >> (8 * i));
            }
          } else {
            pending = true;
            pending_addr = addr;
          }
        }
        if (top->halt) {
          return 0;
        }
      }
      std::fprintf(stderr,
                   "COSIM NO-HALT within %llu cycles entering PC %u "
                   "(last pc=%llu)\n",
                   (unsigned long long)cap, pc, (unsigned long long)top->uop_pc);
      return 1;
    };
    int st = start_and_run(0);
    if (st == 0) {
      st = start_and_run((uint32_t)main_pc);
    }
    if (st != 0) {
      return st;
    }

    // Optional compare mask (see the file list above): every byte compares
    // unless the driver explicitly masked it.
    std::vector<uint8_t> mask(ext_len, 1);
    {
      std::vector<uint8_t> m;
      if (read_file(dir + "/mask.bin", m) && m.size() == ext_len) {
        mask = std::move(m);
      }
    }

    // ---- bit-exact compare of the final off-chip state ----
    size_t mismatch = SIZE_MAX;
    for (size_t i = 0; i < ext_len; i++) {
      if (mask[i] && ext[i] != expect[i]) {
        mismatch = i;
        break;
      }
    }
    if (mismatch != SIZE_MAX) {
      std::fprintf(stderr,
                   "COSIM MISMATCH at ext byte %zu: got 0x%02x want 0x%02x "
                   "(cycles=%llu, macs=%llu, srams=%llu, dma=%llu)\n",
                   mismatch, ext[mismatch], expect[mismatch],
                   (unsigned long long)cycles, (unsigned long long)top->mac_count,
                   (unsigned long long)top->sram_count, (unsigned long long)dma_bytes);
      return 1;
    }
    std::printf(
        "COSIM BIT-EXACT (cycles=%llu, macs=%llu, srams=%llu, dma_bytes=%llu)\n",
        (unsigned long long)cycles, (unsigned long long)top->mac_count,
        (unsigned long long)top->sram_count, (unsigned long long)dma_bytes);
    delete top;
    return 0;
  }
}
