cmake_minimum_required(VERSION 3.24)

find_program(TPC_COMPILER tpc-clang REQUIRED)
set(TPC_INCLUDE_DIR "/usr/lib/habanatools/include" CACHE PATH "TPC compiler include directory")

set(HY4_TPC_HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/hy4_math_gaudi2.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/bf16_sig_lut_gaudi2.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/m5_math_gaudi2.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_math_gaudi2.h")

set(HY4_TPC_OBJECTS)
foreach(KERNEL
        hy4_argmax_f32_gaudi2
        hy4_ctx_transpose_gaudi2
        hy4_dfly_add_argmax_gaudi2
        hy4_dfly_cat_norm_gaudi2
        hy4_dfly_embed_lookup_gaudi2
        hy4_dfly_fuse012_gaudi2
        hy4_dfly_kv_build_gaudi2
        hy4_dfly_lc_scale_gaudi2
        hy4_dfly_rmsnorm_resid_gaudi2
        hy4_dfly_vec_add_gaudi2
        hy4_embed_broadcast4_gaudi2
        hy4_engram_apply_gaudi2
        hy4_hc_dequant_g256_i8_gaudi2
        hy4_hc_head_norm_gaudi2
        hy4_hc_post_norm_gaudi2
        hy4_hc_pre_norm_gaudi2
        hy4_idx_k_pool_gaudi2
        hy4_idx_q_rope_gaudi2
        hy4_idx_score_reduce_gaudi2
        hy4_idx_tail_rollback_gaudi2
        hy4_idx_tk_prep_gaudi2
        hy4_idx_topk511_gaudi2
        hy4_mla_gate_o_gaudi2
        hy4_mla_gather_kv_gaudi2
        hy4_mla_kv_commit_gaudi2
        hy4_mla_q_concat_gaudi2
        hy4_mla_q_prep_gaudi2
        hy4_mla_softmax_sink_gaudi2
        hy4_moe_combine_gaudi2
        hy4_moe_dn_f8_gaudi2
        hy4_moe_plan_dec_gaudi2
        hy4_moe_up_f8_gaudi2
        hy4_norm_q8_gaudi2
        hy4_pf_mla_softmax_sink_gaudi2
        hy4_pf_moe_gather_q8_gaudi2
        hy4_pf_moe_hist_gaudi2
        hy4_pf_moe_scatter_add_gaudi2
        hy4_pf_moe_swiglu_q8_gaudi2
        hy4_pf_spa_softmax_gaudi2
        hy4_pf_swa_softmax_gaudi2
        hy4_quant_f8_gaudi2
        hy4_route512_top16_gaudi2
        hy4_softmax_sample_f32_gaudi2
        hy4_swiglu_gaudi2
        hy4_vit_bias_act_resid_gaudi2
        hy4_vit_flash_attn_acc_gaudi2
        hy4_vit_layernorm_gaudi2
        hy4_vit_perceive_gather_gaudi2
        hy4_vit_qkv_unpack_gaudi2
        m5_logits_topk_f32_gaudi2)
    set(TPC_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c")
    set(TPC_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
    add_custom_command(
        OUTPUT "${TPC_OBJ}"
        COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2
                -I"${TPC_INCLUDE_DIR}" "${TPC_SRC}" -c -o "${TPC_OBJ}"
        DEPENDS "${TPC_SRC}" ${HY4_TPC_HEADERS}
        COMMENT "Compiling Gaudi2 TPC kernel ${KERNEL}.o"
        VERBATIM)
    list(APPEND HY4_TPC_OBJECTS "${TPC_OBJ}")
endforeach()

add_custom_target(g2e_tpc_hy4_objs ALL DEPENDS ${HY4_TPC_OBJECTS})
