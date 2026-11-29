// moe_trace — log the top-k expert ids of every MoE layer SLOT during llama.cpp decode.
//
// Built against a llama.cpp RELEASE (headers from the matching source tag, import libs
// generated from the release DLLs; see build.bat). Written 2026-11-28 for the
// Inkling-2-Mini (inkling2_loop) pass-to-pass overlap question, but nothing in it is
// Inkling-specific: it hooks the graph's "ffn_moe_topk-<il>" tensors by name.
//
// Output, one line per (token, slot):   R <tok> <P|D> <slot> <k ids, comma-separated>
//   tok  = index of the llama_process call (P = prompt batch, every row of it; D = 1-token decode)
//   slot = the graph's il (for inkling2_loop: 0..n_phys-1 physical, then pass 2, pass 3 ...)
// The slot -> physical-layer map is the reader's job (it depends on the arch's loop keys).
//
// usage: moe_trace <model.gguf> <prompt.txt> <out.trace> <out.txt> [n_predict=1000] [n_cpu_moe=8]
//        [temp=0.7] [seed=1234] [n_ctx=8192]
// prompt.txt is the ALREADY-TEMPLATED prompt; special tokens are parsed.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

struct trace_state {
    FILE * f = nullptr;
    int tok = 0;          // llama_process call index
    bool prompt = true;
    std::vector<int32_t> row;
    long n_lines = 0;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (trace_state *) ud;
    const char * nm = t->name;
    const bool want = strncmp(nm, "ffn_moe_topk-", 13) == 0;
    if (ask) return want;
    if (!want) return true;
    const int il = atoi(nm + 13);
    const int64_t k = t->ne[0], n = t->ne[1];
    if (t->type != GGML_TYPE_I32) { fprintf(stderr, "moe_trace: %s is not I32\n", nm); return true; }
    st->row.resize((size_t) k);
    for (int64_t j = 0; j < n; ++j) {   // a view of the argsort: read row by row through nb[1]
        ggml_backend_tensor_get(t, st->row.data(), (size_t) (j * t->nb[1]), (size_t) k * sizeof(int32_t));
        fprintf(st->f, "R %d %c %d ", st->tok + (int) j, st->prompt ? 'P' : 'D', il);
        for (int64_t e = 0; e < k; ++e) fprintf(st->f, e ? ",%d" : "%d", st->row[e]);
        fputc('\n', st->f);
        st->n_lines++;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model.gguf prompt.txt out.trace out.txt [n_predict] [n_cpu_moe] [temp] [seed] [n_ctx]\n", argv[0]); return 2; }
    const char * mpath = argv[1];
    const int n_predict = argc > 5 ? atoi(argv[5]) : 1000;
    const int n_cpu_moe = argc > 6 ? atoi(argv[6]) : 8;
    const float temp    = argc > 7 ? (float) atof(argv[7]) : 0.7f;
    const uint32_t seed = argc > 8 ? (uint32_t) atoi(argv[8]) : 1234;
    const int n_ctx     = argc > 9 ? atoi(argv[9]) : 8192;

    std::string prompt;
    { FILE * pf = fopen(argv[2], "rb"); if (!pf) { perror(argv[2]); return 2; }
      char buf[4096]; size_t r; while ((r = fread(buf, 1, sizeof buf, pf)) > 0) prompt.append(buf, r); fclose(pf); }

    trace_state st;
    st.f = fopen(argv[3], "wb"); if (!st.f) { perror(argv[3]); return 2; }
    FILE * fo = fopen(argv[4], "wb"); if (!fo) { perror(argv[4]); return 2; }

    ggml_backend_load_all();
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));

    // the --n-cpu-moe override: experts of physical blocks 0..n-1 stay in host memory
    std::vector<std::string> pats;
    std::vector<llama_model_tensor_buft_override> ov;
    for (int i = 0; i < n_cpu_moe; ++i) pats.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
    for (auto & p : pats) ov.push_back({ p.c_str(), cpu_buft });
    ov.push_back({ nullptr, nullptr });

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = ov.data();
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(mpath, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks(prompt.size() + 16);
    int np = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), false, true);
    if (np < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    toks.resize(np);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 2048; cp.n_ubatch = 512;
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = &st;
    cp.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    auto set_batch = [&](const llama_token * t, int n, llama_pos p0) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) { int idx = llama_batch_ext_add_token(batch, 0, t[i]); llama_pos p = p0 + i; llama_batch_ext_set_pos(batch, idx, &p); }
        llama_batch_ext_set_output_logits(batch, n - 1, true);
    };

    fprintf(stderr, "moe_trace: prompt %d tokens, n_predict %d, n_cpu_moe %d, temp %.2f seed %u\n", np, n_predict, n_cpu_moe, temp, seed);
    auto t0 = std::chrono::steady_clock::now();
    // prompt in n_batch chunks
    int pos = 0;
    while (pos < np) {
        int n = std::min(2048, np - pos);
        set_batch(toks.data() + pos, n, pos);
        st.prompt = true; st.tok = pos;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "prompt eval failed\n"); return 1; }
        pos += n;
    }
    auto t1 = std::chrono::steady_clock::now();
    int n_dec = 0; bool eog = false;
    for (; n_dec < n_predict; ++n_dec) {
        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        char buf[256]; int n = llama_token_to_piece(vocab, id, buf, sizeof buf, 0, true);
        if (n > 0) fwrite(buf, 1, (size_t) n, fo);
        if (llama_vocab_is_eog(vocab, id)) { eog = true; break; }
        set_batch(&id, 1, pos);
        st.prompt = false; st.tok = pos;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        pos++;
    }
    auto t2 = std::chrono::steady_clock::now();
    double pp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "moe_trace: prefill %d tok %.2fs (%.1f tok/s), decode %d tok %.2fs (%.2f tok/s, traced: hooks force graph splits), eog=%d, lines %ld\n",
            np, pp, np / pp, n_dec, tg, n_dec / tg, (int) eog, st.n_lines);
    fclose(st.f); fclose(fo);
    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
