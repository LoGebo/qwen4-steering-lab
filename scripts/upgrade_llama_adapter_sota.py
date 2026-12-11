#!/usr/bin/env python3
"""
Upgrades ~/src/llama.cpp/src/llama-adapter.{h,cpp} on the Mac mini to support:
  1. QWEN4_STEER_DECODE_ONLY=1  -> steers ONLY autoregressive decode tokens (cur->ne[2] == 1),
     leaving prompt prefill and Gated DeltaNet recurrent prompt state 100% undistorted!
  2. QWEN4_STEER_BW_FILE=<path> + QWEN4_STEER_KAPPA=<float>
     -> Bandwidth-Proportional Geodesic Steering:
        theta_{l, s} = kappa * Delta_phi_{l, s}
        where Delta_phi_{l, s} = angle(mu_pos, mu_neg) is the natural semantic angular
        bandwidth of stream s at layer l (automatically attenuating narrow-bandwidth S3
        and concentrating angular displacement at peak semantic layers!).
"""
import os

H_PATH = os.path.expanduser("~/src/llama.cpp/src/llama-adapter.h")
CPP_PATH = os.path.expanduser("~/src/llama.cpp/src/llama-adapter.cpp")

h_txt = open(H_PATH).read()
if "decode_only" not in h_txt:
    old = "    bool         all_streams_active = true;"
    new = """    bool         all_streams_active = true;
    bool         decode_only        = false;
    bool         has_bw_schedule    = false;"""
    assert old in h_txt
    open(H_PATH, "w").write(h_txt.replace(old, new, 1))
    print("Upgraded llama-adapter.h")

cpp_txt = open(CPP_PATH).read()
if "QWEN4_STEER_DECODE_ONLY" not in cpp_txt:
    # 1. Add decode_only early return in apply_to
    old_apply_to = """    if (!cur_is_hc) {
        return ggml_add(ctx, cur, layer_dir);
    }"""
    new_apply_to = """    if (decode_only && cur->ne[2] > 1) {
        return cur;
    }

    if (!cur_is_hc) {
        return ggml_add(ctx, cur, layer_dir);
    }"""
    assert old_apply_to in cpp_txt
    cpp_txt = cpp_txt.replace(old_apply_to, new_apply_to, 1)

    # 2. Allow norm_rot when has_bw_schedule is true even if rot_theta == 0
    old_rot_guard = """    if (steer_mode == STEER_MODE_NORM_ROT) {
        if (std::fabs(rot_theta) < 1e-8f) {
            return cur;
        }"""
    new_rot_guard = """    if (steer_mode == STEER_MODE_NORM_ROT) {
        if (!has_bw_schedule && std::fabs(rot_theta) < 1e-8f) {
            return cur;
        }"""
    assert old_rot_guard in cpp_txt
    cpp_txt = cpp_txt.replace(old_rot_guard, new_rot_guard, 1)

    # 3. Parse QWEN4_STEER_DECODE_ONLY, QWEN4_STEER_BW_FILE, QWEN4_STEER_KAPPA in apply()
    old_env = """    const char * env_alpha   = std::getenv("QWEN4_STEER_ALPHA");
    const char * env_scale   = std::getenv("QWEN4_STEER_SCALE");"""
    new_env = """    const char * env_alpha   = std::getenv("QWEN4_STEER_ALPHA");
    const char * env_scale   = std::getenv("QWEN4_STEER_SCALE");
    const char * env_deconly = std::getenv("QWEN4_STEER_DECODE_ONLY");
    const char * env_bw_path = std::getenv("QWEN4_STEER_BW_FILE");
    const char * env_kappa   = std::getenv("QWEN4_STEER_KAPPA");"""
    assert old_env in cpp_txt
    cpp_txt = cpp_txt.replace(old_env, new_env, 1)

    old_use = """    use_hc_ops = (hc_mult > 1) && (steer_mode != STEER_MODE_ADD || !all_streams_active || has_4s_file);"""
    new_use = """    decode_only = (env_deconly && std::strcmp(env_deconly, "1") == 0);

    // Optional Bandwidth-Proportional schedule [n_layer, hc_mult] float32 (radians)
    std::vector<float> bw_4s;
    has_bw_schedule = false;
    const float kappa = (env_kappa && env_kappa[0] != '\\0') ? std::strtof(env_kappa, nullptr) : 0.0f;
    if (env_bw_path && env_bw_path[0] != '\\0' && hc_mult > 1 && std::fabs(kappa) > 1e-8f) {
        std::ifstream bfs(env_bw_path, std::ios::binary);
        if (!bfs) {
            LLAMA_LOG_ERROR("%s: failed to open QWEN4_STEER_BW_FILE: %s\\n", __func__, env_bw_path);
            return false;
        }
        const size_t exp_bw = (size_t) hparams.n_layer() * (size_t) hc_mult;
        bw_4s.resize(exp_bw);
        bfs.read((char *) bw_4s.data(), exp_bw * sizeof(float));
        if (!bfs) {
            LLAMA_LOG_ERROR("%s: short read from QWEN4_STEER_BW_FILE: %s\\n", __func__, env_bw_path);
            return false;
        }
        has_bw_schedule = true;
    }

    use_hc_ops = (hc_mult > 1) && (steer_mode != STEER_MODE_ADD || !all_streams_active || has_4s_file || decode_only || has_bw_schedule);"""
    assert old_use in cpp_txt
    cpp_txt = cpp_txt.replace(old_use, new_use, 1)

    old_cs = """                        cos_buf[s] = std::cos(rot_theta);
                        sin_buf[s] = std::sin(rot_theta);
                        msk_buf[s] = 1.0f;"""
    new_cs = """                        const float theta_ls = has_bw_schedule ? (kappa * bw_4s[il * (size_t) hc_mult + (size_t) s]) : rot_theta;
                        cos_buf[s] = std::cos(theta_ls);
                        sin_buf[s] = std::sin(theta_ls);
                        msk_buf[s] = (std::fabs(theta_ls) > 1e-8f) ? 1.0f : 0.0f;"""
    assert old_cs in cpp_txt
    cpp_txt = cpp_txt.replace(old_cs, new_cs, 1)

    old_log = """        LLAMA_LOG_INFO("%s: [Qwen4 Steering] mode=%s hc=%d layers=[%d..%d] custom_layers=%zu streams=[%.0f,%.0f,%.0f,%.0f] 4s_native=%d theta_deg=%.2f alpha=%.4f add_scale=%.4f\\n","""
    new_log = """        LLAMA_LOG_INFO("%s: [Qwen4 Steering] mode=%s hc=%d layers=[%d..%d] custom_layers=%zu streams=[%.0f,%.0f,%.0f,%.0f] 4s_native=%d decode_only=%d bw_sched=%d kappa=%.4f theta_deg=%.2f alpha=%.4f add_scale=%.4f\\n","""
    old_log_args = """                (int) has_4s_file, rot_theta * 180.0f / 3.14159265358979323846f, norm_alpha, cli_add_scale);"""
    new_log_args = """                (int) has_4s_file, (int) decode_only, (int) has_bw_schedule, kappa, rot_theta * 180.0f / 3.14159265358979323846f, norm_alpha, cli_add_scale);"""
    assert old_log in cpp_txt and old_log_args in cpp_txt
    cpp_txt = cpp_txt.replace(old_log, new_log, 1).replace(old_log_args, new_log_args, 1)

    open(CPP_PATH, "w").write(cpp_txt)
    print("Upgraded llama-adapter.cpp with decode_only & bandwidth-proportional theta_{l,s} = kappa * Delta_phi_{l,s}")
else:
    print("Already upgraded")
