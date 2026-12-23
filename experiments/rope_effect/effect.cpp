// Does the RoPE table's error change a model's output? effect MODEL TEXT N SCORED GAP REPEAT
// Runs the same N tokens with each table, and compares the logits at SCORED places in the second half with the exact table's.
// GAP moves the second half that many positions on. REPEAT=1 makes the second half a copy of the first.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
extern "C" { extern int rope_test_mode; extern float rope_test_gap_at, rope_test_gap; }
int main(int argc, char ** argv) {
    const int n = atoi(argv[3]), scored = atoi(argv[4]), gap = atoi(argv[5]), repeat = atoi(argv[6]);
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    const llama_vocab * vocab = llama_model_get_vocab(model); const int nv = llama_vocab_n_tokens(vocab);
    std::string text; { FILE * f = fopen(argv[2], "rb"); char b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) text.append(b, k); fclose(f); }
    text = text.substr(30000, (size_t) n * 6); // past the licence and the table of contents
    std::vector<llama_token> tok(text.size() + 8);
    int got = llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, false);
    if (got < n) { printf("only %d tokens\n", got); return 1; }
    tok.resize(n); if (repeat) for (int i = n / 2; i < n; i++) tok[i] = tok[i - n / 2];
    std::vector<char> want(n, 0); std::vector<int> at;
    for (int i = 0; i < scored; i++) { int p = n / 2 + 8 + (long) i * (n / 2 - 16) / scored; want[p] = 1; at.push_back(p); }
    std::vector<float> ref; std::vector<int> best_ref;
    struct { const char * name; int mode, ub; } runs[] = { {"exact f64", 1, 512}, {"llama.cpp", 0, 512}, {"direct f32", 2, 512}, {"noise, seed 1", 3, 512}, {"noise, seed 2", 4, 512}, {"noise, seed 3", 5, 512}, {"llama.cpp drift x10", 6, 512}, {"llama.cpp drift x30", 7, 512}, {"llama.cpp drift x100", 8, 512} };
    printf("n=%d scored=%d gap=%d repeat=%d\n%-24s %9s %11s %11s %11s %7s %7s\n", n, scored, gap, repeat, "table", "NLL", "mean KL", "median KL", "rms dlogit", "top-1=", "sec");
    for (auto & r : runs) {
        if (argc > 7 && &r != runs && !strchr(argv[7], '0' + r.mode)) continue;
        rope_test_mode = r.mode; rope_test_gap_at = n / 2; rope_test_gap = gap;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n; cp.n_batch = r.ub; cp.n_ubatch = r.ub; cp.n_threads = cp.n_threads_batch = 4; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
        llama_batch b = llama_batch_init(r.ub, 0, 1);
        std::vector<double> kls; double nll = 0, kl = 0, kmax = 0, d2 = 0; int same = 0, j = 0; int64_t t0 = llama_time_us();
        for (int s = 0; s < n; s += r.ub) {
            b.n_tokens = std::min(r.ub, n - s);
            for (int i = 0; i < b.n_tokens; i++) { b.token[i] = tok[s + i]; b.pos[i] = s + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = want[s + i]; }
            if (llama_decode(ctx, b)) { printf("decode failed\n"); return 1; }
            for (int i = 0; i < b.n_tokens; i++) if (want[s + i]) {
                const float * l = llama_get_logits_ith(ctx, i); int best = std::max_element(l, l + nv) - l;
                auto lse = [&](const float * x) { double m = *std::max_element(x, x + nv), z = 0; for (int v = 0; v < nv; v++) z += exp(x[v] - m); return m + log(z); };
                const double z = lse(l); nll += z - l[tok[s + i + 1]];
                if (&r == runs) { ref.insert(ref.end(), l, l + nv); best_ref.push_back(best); same++; }
                else { const float * e = &ref[(size_t) j * nv]; const double ze = lse(e); double k = 0;
                    for (int v = 0; v < nv; v++) { k += exp(e[v] - ze) * ((e[v] - ze) - (l[v] - z)); d2 += (double) (e[v] - l[v]) * (e[v] - l[v]); }
                    kl += k; kmax = std::max(kmax, k); kls.push_back(k); same += best == best_ref[j]; }
                j++; } }
        printf("%-24s %9.5f %11.3e %11.3e %11.3e %3d/%3d %7.1f\n", r.name, nll / j, kl / j, (std::sort(kls.begin(), kls.end()), kls.empty() ? 0.0 : kls[kls.size() / 2]), sqrt(d2 / j / nv), same, j, (llama_time_us() - t0) / 1e6); fflush(stdout);
        llama_batch_free(b); llama_free(ctx);
    }
}
