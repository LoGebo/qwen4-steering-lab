// qwen4_extract.cpp — SOTA 4-stream assistant-only activation extractor for Qwen4 (qwen4exp)
// Implements Anthropic Persona Vectors (arXiv:2507.21509) response-token averaging
// while preserving all hc=4 Hyper-Connection parallel residual streams independently (arXiv:2603.14833).
// Output: raw float32 binary [N_examples, n_layers-1, hc, n_embd] + JSON metadata.

#include "ggml.h"
#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct record_t {
    std::string id;
    std::string label; // "pos" or "neg"
    std::string prompt;
    std::string response;
};

struct extract_cb_data {
    int n_layers = 0;
    int n_embd   = 0;
    int hc       = 4;
    int n_tokens = 0;
    int t_resp_start = 0;

    // [n_layers - 1][hc * n_embd] averaged strictly over t in [t_resp_start, n_tokens)
    std::vector<std::vector<float>> layer_means;
    std::vector<bool> layer_seen;

    void prepare(int nl, int ne, int h, int nt, int trs) {
        n_layers = nl;
        n_embd   = ne;
        hc       = h;
        n_tokens = nt;
        t_resp_start = trs;
        layer_means.assign(n_layers - 1, std::vector<float>(hc * n_embd, 0.0f));
        layer_seen.assign(n_layers - 1, false);
    }
};

static bool extract_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (extract_cb_data *) user_data;
    const bool is_l_last = strncmp(t->name, "l_last-", 7) == 0;
    const bool is_l_out  = strncmp(t->name, "l_out-",  6) == 0;

    if (ask) {
        if (is_l_last) {
            int il = -1, nchars = 0;
            return sscanf(t->name, "l_last-%d%n", &il, &nchars) == 1
                && t->name[nchars] == '\0'
                && il >= 0 && il < d->n_layers - 1;
        }
        if (is_l_out) {
            int il = -1, nchars = 0;
            return sscanf(t->name, "l_out-%d%n", &il, &nchars) == 1
                && t->name[nchars] == '\0'
                && il >= 0 && il < d->n_layers - 1;
        }
        return false;
    }

    int il = -1, nchars = 0;
    if (is_l_last && sscanf(t->name, "l_last-%d%n", &il, &nchars) == 1 && t->name[nchars] == '\0') {
        if (il < 0 || il >= d->n_layers - 1) return true;
        if (t->ne[0] != d->n_embd || t->ne[2] != d->n_tokens) return true;
        const int64_t ne0 = t->ne[0];
        const int64_t hc  = t->ne[1];
        const int64_t nt  = t->ne[2];
        if ((int) hc != d->hc) return true;

        std::vector<float> tmp(ne0 * hc * nt);
        ggml_backend_tensor_get(t, tmp.data(), 0, ggml_nbytes(t));

        const int t0 = std::max(0, std::min(d->t_resp_start, (int) nt - 1));
        const int n_resp = (int) nt - t0;
        const float inv = 1.0f / (float) n_resp;
        auto & dst = d->layer_means[il];
        std::fill(dst.begin(), dst.end(), 0.0f);

        for (int tok = t0; tok < (int) nt; ++tok) {
            for (int s = 0; s < (int) hc; ++s) {
                const float * src = tmp.data() + ((int64_t) tok * hc + s) * ne0;
                float * out = dst.data() + (int64_t) s * ne0;
                for (int i = 0; i < (int) ne0; ++i) {
                    out[i] += src[i];
                }
            }
        }
        for (float & v : dst) v *= inv;
        d->layer_seen[il] = true;
        return true;
    }

    // Fallback for standard 1-stream dense models (hc = 1)
    if (is_l_out && sscanf(t->name, "l_out-%d%n", &il, &nchars) == 1 && t->name[nchars] == '\0') {
        if (il < 0 || il >= d->n_layers - 1) return true;
        if (t->ne[0] != d->n_embd || t->ne[1] != d->n_tokens) return true;
        const int64_t ne0 = t->ne[0];
        const int64_t nt  = t->ne[1];
        std::vector<float> tmp(ne0 * nt);
        ggml_backend_tensor_get(t, tmp.data(), 0, ggml_nbytes(t));
        const int t0 = std::max(0, std::min(d->t_resp_start, (int) nt - 1));
        const int n_resp = (int) nt - t0;
        const float inv = 1.0f / (float) n_resp;
        auto & dst = d->layer_means[il];
        std::fill(dst.begin(), dst.end(), 0.0f);
        for (int tok = t0; tok < (int) nt; ++tok) {
            const float * src = tmp.data() + (int64_t) tok * ne0;
            for (int i = 0; i < (int) ne0; ++i) dst[i] += src[i];
        }
        for (float & v : dst) v *= inv;
        d->layer_seen[il] = true;
        return true;
    }

    return true;
}

static std::string unescape_tsv(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char c = s[++i];
            if (c == 'n') out.push_back('\n');
            else if (c == 't') out.push_back('\t');
            else if (c == 'r') out.push_back('\r');
            else if (c == '\\') out.push_back('\\');
            else { out.push_back('\\'); out.push_back(c); }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

static std::vector<record_t> load_tsv(const std::string & path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
        exit(1);
    }
    std::vector<record_t> recs;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string id, label, pr, resp;
        if (!std::getline(ss, id, '\t')) continue;
        if (!std::getline(ss, label, '\t')) continue;
        if (!std::getline(ss, pr, '\t')) continue;
        if (!std::getline(ss, resp)) continue;
        recs.push_back({id, label, unescape_tsv(pr), unescape_tsv(resp)});
    }
    return recs;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // Extract custom flags --records-tsv and --out-dir before passing rest to common_params_parse
    std::string tsv_path;
    std::string out_dir;
    int hc_streams = 4;
    std::vector<char *> filtered_argv;
    filtered_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--records-tsv") == 0 && i + 1 < argc) {
            tsv_path = argv[++i];
        } else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (strcmp(argv[i], "--hc-streams") == 0 && i + 1 < argc) {
            hc_streams = atoi(argv[++i]);
        } else {
            filtered_argv.push_back(argv[i]);
        }
    }

    if (tsv_path.empty() || out_dir.empty()) {
        fprintf(stderr, "Usage: %s --records-tsv FILE --out-dir DIR [--hc-streams 4] -m MODEL ...\n", argv[0]);
        return 1;
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) filtered_argv.size(), filtered_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    extract_cb_data cb_data;
    params.cb_eval = extract_cb;
    params.cb_eval_user_data = &cb_data;
    params.warmup = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    const auto * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    const int n_layers = llama_model_n_layer(model);
    const int n_embd   = llama_model_n_embd(model);
    char arch[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));

    auto recs = load_tsv(tsv_path);
    printf("Loaded %zu records | arch=%s n_layers=%d n_embd=%d hc=%d\n",
           recs.size(), arch, n_layers, n_embd, hc_streams);

    std::string bin_path  = out_dir + "/activations.bin";
    std::string meta_path = out_dir + "/activations_meta.json";
    std::ofstream bin_out(bin_path, std::ios::binary);
    if (!bin_out.is_open()) {
        fprintf(stderr, "ERROR: cannot write %s\n", bin_path.c_str());
        return 1;
    }

    std::vector<std::string> meta_entries;
    for (size_t idx = 0; idx < recs.size(); ++idx) {
        const auto & r = recs[idx];
        auto prompt_toks = common_tokenize(ctx, r.prompt, add_bos, true);
        auto full_toks   = common_tokenize(ctx, r.prompt + r.response, add_bos, true);
        int t_resp_start = (int) prompt_toks.size();
        if (t_resp_start >= (int) full_toks.size()) {
            t_resp_start = std::max(0, (int) full_toks.size() - 1);
        }
        int n_resp = (int) full_toks.size() - t_resp_start;

        cb_data.prepare(n_layers, n_embd, hc_streams, (int) full_toks.size(), t_resp_start);
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch = common_batch_get_one(ctx, full_toks);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(stderr, "ERROR: llama_process failed on %s\n", r.id.c_str());
            return 1;
        }

        int seen_count = 0;
        for (int il = 0; il < n_layers - 1; ++il) {
            if (cb_data.layer_seen[il]) seen_count++;
            bin_out.write((const char *) cb_data.layer_means[il].data(),
                          cb_data.layer_means[il].size() * sizeof(float));
        }
        if (seen_count != n_layers - 1) {
            fprintf(stderr, "WARNING: record %s only captured %d/%d layers!\n",
                    r.id.c_str(), seen_count, n_layers - 1);
        }

        char buf[512];
        snprintf(buf, sizeof(buf),
                 "{\"id\":\"%s\",\"label\":\"%s\",\"n_prompt_tok\":%d,\"n_resp_tok\":%d,\"n_total_tok\":%d,\"layers_seen\":%d}",
                 r.id.c_str(), r.label.c_str(), t_resp_start, n_resp, (int) full_toks.size(), seen_count);
        meta_entries.push_back(buf);

        if ((idx + 1) % 10 == 0 || idx == 0 || idx + 1 == recs.size()) {
            printf("[%zu/%zu] %s (%s) prompt=%d resp=%d layers=%d/%d\n",
                   idx + 1, recs.size(), r.id.c_str(), r.label.c_str(),
                   t_resp_start, n_resp, seen_count, n_layers - 1);
            fflush(stdout);
        }
    }
    bin_out.close();

    std::ofstream meta_out(meta_path);
    meta_out << "{\n"
             << "  \"arch\": \"" << arch << "\",\n"
             << "  \"n_examples\": " << recs.size() << ",\n"
             << "  \"n_layers_saved\": " << (n_layers - 1) << ",\n"
             << "  \"n_layers_total\": " << n_layers << ",\n"
             << "  \"hc_streams\": " << hc_streams << ",\n"
             << "  \"n_embd\": " << n_embd << ",\n"
             << "  \"dtype\": \"float32\",\n"
             << "  \"records\": [\n";
    for (size_t i = 0; i < meta_entries.size(); ++i) {
        meta_out << "    " << meta_entries[i] << (i + 1 < meta_entries.size() ? "," : "") << "\n";
    }
    meta_out << "  ]\n}\n";
    meta_out.close();

    printf("SUCCESS: wrote %s and %s\n", bin_path.c_str(), meta_path.c_str());
    llama_backend_free();
    return 0;
}
