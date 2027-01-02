"""Bundle real KART-9000 experiment JSONs into dashboard/data.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_json(rel: str) -> dict | None:
    p = ROOT / rel
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main() -> None:
    payload = {
        "tournament": load_json("experiments/baseline_tournament.json"),
        "full_eval": load_json("experiments/full_eval_report.json"),
        "kaggle_gpu_v2": load_json("experiments/kaggle_gpu_alpha_v2/kart_alpha_metrics.json"),
        "kaggle_gpu_v3": load_json("experiments/kaggle_gpu_alpha_v3/kart_alpha_metrics.json"),
        "kaggle_tpu_nahiwin": load_json("experiments/kaggle_tpu_nahiwin/kart_alpha_metrics.json"),
        "recovery_tournament": load_json("experiments/recovery_tournament.json"),
        "continual_loop": load_json("experiments/continual_loop_report.json"),
        "agentic_vllm": load_json("experiments/agentic_vllm_eval.json"),
        "plateau_alpha": load_json("experiments/alpha_plateau_loop.json"),
        "plateau_idm": load_json("experiments/idm_plateau_loop.json"),
        "plateau_evo": load_json("experiments/evo_plateau_loop.json"),
        "kaggle_ppo_gpu": load_json("experiments/kaggle_ppo_gpu/kart_ppo_metrics.json"),
        "kaggle_alpha_torch_gpu": load_json("experiments/kaggle_alpha_torch_gpu/kart_alpha_torch_metrics.json"),
        "generalization_eval": load_json("experiments/generalization_eval.json"),
        "ffa_4p_before": load_json("experiments/ffa_4p_benchmark.json"),
        "ffa_4p_after": load_json("experiments/ffa_4p_after_train.json"),
        "kaggle_ffa_gpu_v2": load_json("experiments/kaggle_ffa_gpu_v2/kart_alpha_torch_metrics.json"),
        "roboflow_summary": load_json("datasets/roboflow_smashkart/summary.json"),
        "obstacle_avoidance": load_json("experiments/obstacle_avoidance_eval.json"),
        "alpha_v5_ffa": load_json("experiments/alpha_v5_ffa_eval.json"),
        "final_all_bots": load_json("experiments/final_all_bots_leaderboard.json"),
        "rtx3060_autolabel": load_json("experiments/rtx3060_autolabel_summary.json"),
        "action_labels_shortdt": load_json("experiments/action_labels_shortdt_summary.json"),
        "pixel_bc_gpu": load_json("experiments/pixel_bc_gpu/pixel_bc_metrics.json"),
        "rtx3060_ppo_10m": load_json("experiments/rtx3060_ppo_10m/kart_ppo_metrics.json"),
        "omega_b1_b4_baseline": load_json("experiments/omega_b1_b4_baseline.json"),
        "recovery_avoid_v2_eval": load_json("experiments/recovery_avoid_v2_eval.json"),
        "ffa_4p_v2_vs_v1": load_json("experiments/ffa_4p_v2_vs_v1.json"),
        "omega_b5_transfer_and_8p": load_json("experiments/omega_b5_transfer_and_8p.json"),
        "legacy_ppo_10m_compat": load_json("experiments/legacy_ppo_10m_compat_eval.json"),
        "legacy_ppo_65k_compat": load_json("experiments/legacy_ppo_65k_compat_eval.json"),
        "vec_ppo_sim2sim": load_json("experiments/vec_ppo_sim2sim_eval.json"),
        "bc_lidar_ablation": load_json("experiments/bc_lidar_ablation.json"),
        "bc_lidar30_factored": load_json("experiments/bc_lidar30_factored_eval.json"),
        "dagger_lidar30": load_json("experiments/dagger_lidar30_eval.json"),
        "live_qwen_agents": load_json("experiments/live_qwen_agents_eval.json"),
        "dagger_r2_b5_and_8p": load_json("experiments/dagger_r2_b5_and_8p.json"),
        "kaggle_vec_ppo_50m_v1": load_json("experiments/kaggle_vec_ppo_50m_v1/vec_ppo_metrics.json"),
        "vec_ppo_50m_v1_sim2sim": load_json("experiments/vec_ppo_50m_v1_sim2sim_eval.json"),
        "kaggle_multimap_yolo_v2": load_json("experiments/kaggle_multimap_yolo_v2/multimap_yolo_summary.json"),
        "kaggle_vec_ppo_50m_v2": load_json("experiments/kaggle_vec_ppo_50m_v2/vec_ppo_50m_v2/vec_ppo_50m_v2_metrics.json"),
        "vec_ppo_50m_v2_canonical": load_json("experiments/vec_ppo_50m_v2_canonical_eval.json"),
        "vec_ppo_v2_8p_and_latency": load_json("experiments/vec_ppo_v2_8p_and_latency.json"),
        "yolo_n_vs_s_unseen40": load_json("experiments/yolo_n_vs_s_unseen40.json"),
        "kaggle_pixel_bc_v2": load_json("experiments/kaggle_pixel_bc_v2/pixel_bc_v2/pixel_bc_v2_metrics.json"),
        "kaggle_vec_ppo_ffa_v1": load_json("experiments/kaggle_vec_ppo_ffa_v1/vec_ppo_ffa/vec_ppo_ffa_metrics.json"),
        "ffa_v1_vs_v2_champ": load_json("experiments/ffa_v1_vs_v2_champ_eval.json"),
        "kaggle_live_qwen_fewshot": load_json("experiments/kaggle_live_qwen_fewshot/live_qwen_agents_eval.json"),
        "kaggle_vec_ppo_ffa_v2": load_json("experiments/kaggle_vec_ppo_ffa_v2/vec_ppo_ffa_v2/vec_ppo_ffa_v2_metrics.json"),
        "grand_champ_ffa_v2_vs_vec_v2": load_json("experiments/grand_champ_ffa_v2_vs_vec_v2.json"),
        "kaggle_vec_ppo_8p_ffa": load_json("experiments/kaggle_vec_ppo_8p_ffa/vec_ppo_8p_ffa/vec_ppo_8p_ffa_metrics.json"),
        "three_way_finals": load_json("experiments/three_way_finals_eval.json"),
        "champs_b5_hard_and_endurance": load_json("experiments/champs_b5_hard_and_endurance.json"),
        "mpc_plus_ppo_pilot": load_json("experiments/mpc_plus_ppo_pilot.json"),
        "moc_and_ensemble_eval": load_json("experiments/moc_and_ensemble_eval.json"),
        "ensemble_v2_eval": load_json("experiments/ensemble_v2_eval.json"),
        "distilled_vh_eval": load_json("experiments/distilled_vh_eval.json"),
        "distilled_vh_full": load_json("experiments/distilled_vh_b5_and_endurance.json"),
        "distilled_gru_eval": load_json("experiments/distilled_gru_eval.json"),
        "polished_vh_eval": load_json("experiments/polished_vh_eval.json"),
        "mixed_polish_eval": load_json("experiments/mixed_polish_eval.json"),
        "super4_vh_eval": load_json("experiments/super4_vh_eval.json"),
        "pixel_bc_v3": load_json("experiments/pixel_bc_v3/pixel_bc_v3_metrics.json"),
        "v01_v06_and_stuck_diag": load_json("experiments/v01_v06_and_stuck_diag.json"),
        "m06_ddqn_and_world_models": load_json("experiments/m06_ddqn_and_world_models.json"),
        "omega_championship_1080g": load_json("experiments/omega_championship_1080g.json"),
        "lidar_gated_recovery_eval": load_json("experiments/lidar_gated_recovery_eval.json"),
        "agent_lightning_e2e": load_json("experiments/agent_lightning_qwen05b_eval.json"),
        "agl_grpo_pure": load_json("experiments/agl_grpo_qwen05b_eval.json"),
        "agl_sft_grpo": load_json("experiments/agl_sft_grpo_qwen05b_eval.json"),
        "kaggle_multimap_yolo_v3": load_json("experiments/kaggle_multimap_yolo_v3/yolo_v3/multimap_yolo_v3_summary.json"),
        "yolo_v8s_vs_11s_unseen40": load_json("experiments/yolo_v8s_vs_11s_unseen40.json"),
        "kaggle_gru_ppo_8p": load_json("experiments/kaggle_gru_ppo_8p/gru_ppo_8p/gru_ppo_8p_metrics.json"),
        "gru_ppo_8p_canonical": load_json("experiments/gru_ppo_8p_canonical_eval.json"),
        "gru_mlp_ensemble_and_occlusion": load_json("experiments/gru_mlp_ensemble_and_occlusion.json"),
        "agl_multiobj": load_json("experiments/agl_multiobj_qwen05b_eval.json"),
        "robust_gru_eval": load_json("experiments/robust_gru_mix4arch_eval.json"),
        "robust_gru_confirm": load_json("experiments/robust_gru_b5_and_confirm.json"),
        "e2e_screen_stack": load_json("experiments/e2e_screen_stack_bench.json"),
        "m22_m23_t4": load_json("experiments/kaggle_m22_vlm_m23_lora/m22_m23/m22_m23_summary.json"),
        "arena_v25_maps": load_json("experiments/arena_v25_unseen_maps.json"),
        "freespace_bench": load_json("experiments/freespace_real40_bench.json"),
        "m18_rssm": load_json("experiments/kaggle_m18_rssm/m18_rssm/m18_rssm_metrics.json"),
        "league_gru_4p_eval": load_json("experiments/league_gru_4p_canonical_eval.json"),
        "grand_trinity_eval": load_json("experiments/grand_trinity_eval.json"),
        "trinity_gru_eval": load_json("experiments/trinity_gru_eval.json"),
        "m17_mappo_metrics": load_json("experiments/kaggle_m17_mappo_3seed/m17_mappo_3seed/m17_mappo_3seed_metrics.json"),
        "m17_mappo_canonical": load_json("experiments/m17_mappo_3seed_canonical_eval.json"),
        "apex_mix_canonical": load_json("experiments/apex_mix_canonical_eval.json"),
        "m17_mappo_8p_metrics": load_json("experiments/kaggle_m17_mappo_8p/m17_mappo_8p/m17_mappo_8p_metrics.json"),
        "m17_mappo_8p_canonical": load_json("experiments/m17_mappo_8p_canonical_eval.json"),
        "omega_v2_metrics": load_json("experiments/kaggle_omega_v2_mappo_gru/omega_v2_mappo_gru/omega_v2_mappo_gru_metrics.json"),
        "omega_v2_canonical": load_json("experiments/omega_v2_mappo_gru_canonical_eval.json"),
        "m23_v2_continuous": load_json("experiments/kaggle_m23_v2_continuous_lora/m23_v2/m23_v2_summary.json"),
        "apex_saferouter_v2": load_json("experiments/apex_saferouter_v2_eval.json"),
        "jax_ctde_league_metrics": load_json("experiments/colab_jax_ctde_league/jax_ctde_league_metrics.json"),
        "jax_ctde_league_canonical": load_json("experiments/jax_ctde_league_100m_canonical_eval.json"),
        "jax_ctde_k2_metrics": load_json("experiments/kaggle_kart-9000-jax-ctde-league-100m-gpu/jax_ctde_league/jax_ctde_league_metrics.json"),
        "jax_ctde_8p_metrics": load_json("experiments/kaggle_kart-9000-jax-ctde-8p-80m-gpu/jax_ctde_8p_league/jax_ctde_8p_league_metrics.json"),
        "omega_v3_metrics": load_json("experiments/rtx3060_omega_v3/omega_v3_mappo_gru_metrics.json"),
        "omega_v3_canonical": load_json("experiments/omega_v3_rtx3060_canonical_eval.json"),
        "omega_v4_metrics": load_json("experiments/kaggle_omega_v4_mappo_gru/omega_v4_mappo_gru/omega_v4_mappo_gru_metrics.json"),
        "arena25_v1_metrics": load_json("experiments/kaggle_arena25_mappo/arena25_mappo/arena25_mappo_metrics.json"),
        "arena25_v2_metrics": load_json("experiments/kaggle_arena25_v2_mappo/arena25_v2_mappo/arena25_v2_mappo_metrics.json"),
        "arena25_v3_gru_metrics": load_json("experiments/kaggle_arena25_v3_gru/arena25_v3_gru/arena25_v3_gru_metrics.json"),
        "jax_8p_pro_80m": load_json("experiments/colab_jax_8p_proleague/jax_ctde_8p_proleague_metrics.json"),
        "jax_8p_pro_200m": load_json("experiments/colab_jax_8p_proleague/jax_ctde_8p_proleague_200m_metrics.json"),
        "jax_apex_drop50_150m": load_json("experiments/colab_jax_8p_proleague/jax_ctde_apex_drop50_150m_metrics.json"),
        "tpu_shootout_1024": load_json("experiments/colab_jax_8p_proleague/tpu_shootout_1024.json"),
        "apex_drop50_shootout_1024": load_json("experiments/colab_jax_8p_proleague/apex_drop50_shootout_1024.json"),
    }
    out = ROOT / "dashboard" / "data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
