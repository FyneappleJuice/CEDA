"""Main training loop."""
import json
import math
import numpy as np
import platform
import pygame
import random
import signal
import sys
import time
import torch
import tracemalloc
from datetime import datetime
from pathlib import Path

from . import config
from .config import (
    ACTION_DIM,
    ACTION_NAMES,
    AGENT_ID_EMBED_DIM,
    AGENT_MIX_CONTEXT_DIM,
    ATTENTION_HEADS,
    BATTERY_DRAIN_AT_LANDING_ZONE,
    BATTERY_DRAIN_IN_WIND,
    BATTERY_DRAIN_PER_STEP,
    CENTRAL_GRID_EMBED_DIM,
    CURRICULUM_CURRENT_PROBABILITY,
    CURRICULUM_EPSILON_DECAY_EPISODES,
    CURRICULUM_EPSILON_FLOOR,
    CURRICULUM_EPSILON_RESET,
    CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM,
    CURRICULUM_FULL_PROBABILITY,
    CURRICULUM_PREVIOUS_PROBABILITY,
    CURRICULUM_REQUIRED_PASSES,
    CURRICULUM_STAGES,
    DEAD_LANDING_PENALTY,
    DRONE_STATE_DIM,
    ENERGY_MARGIN_SHAPING_FACTOR,
    ENERGY_RETURN_TRIGGER_MARGIN,
    ENERGY_STANDBY_HOVER_PENALTY,
    ENERGY_USAGE_PENALTY_PER_UNIT,
    ENTITY_EMBED_DIM,
    EVALUATION_TRACE_EPISODES,
    EVALUATION_TRACE_MAX_RECORDS,
    FAIRNESS_OUTCOME_REWARD,
    GAMMA,
    GRID_SIZE,
    HEADLESS_MODE,
    LEARNING_RATE,
    LOCAL_GRID_RADIUS,
    LOCAL_GRID_SIZE,
    LOCAL_TD_LOSS_WEIGHT,
    LOW_BATTERY_THRESHOLD,
    LOW_SIGNAL_APPEAR_INTERVAL,
    LOW_SIGNAL_DOMINATED_SELECTION_PENALTY,
    LOW_SIGNAL_ENTRY_PENALTY,
    LOW_SIGNAL_FAILURE_PROB,
    LOW_SIGNAL_PENALTY,
    LOW_SIGNAL_SHORTCUT_SELECTION_PENALTY,
    MAX_BATTERY,
    MAX_PATIENTS,
    MAX_PATIENT_TIMER,
    MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE,
    MAX_STEPS,
    MISSION_STATE_DIM,
    MIXER_EMBED_DIM,
    MIXER_MIN_RAW_WEIGHT,
    MODEL_VERSION,
    NEW_PATIENT_SPAWN_INTERVAL,
    NUM_AGENTS,
    NUM_EPISODES,
    NUM_INITIAL_PATIENTS,
    NUM_LOW_SIGNAL_ZONE_RECTANGLES,
    NUM_OBSTACLES,
    NUM_WIND_ZONE_RECTANGLES,
    N_STEP,
    PATIENT_STATE_DIM,
    PER_ALPHA,
    PER_PRIORITY_MAX,
    POST_DEPLETION_REMINDER_PENALTY,
    POST_DEPLETION_REMINDER_STEPS,
    PRIORITY_SERVICE_POTENTIAL_SCALE,
    REPLAY_LANDING_FRACTION,
    REPLAY_RESCUE_FRACTION,
    REPLAY_UNIFORM_FRACTION,
    RESPONSE_TIME_DELIVERY_REWARD,
    RESPONSE_WAIT_PENALTY_PER_PATIENT,
    RETURN_ENERGY_RISK_MULTIPLIER,
    ROLLOUT_WORKERS,
    SAFE_RETURN_BATTERY_BUFFER,
    SAFE_RETURN_RESERVE_PENALTY,
    SET_ATTENTION_BLOCKS,
    TD_REWARD_SCALE,
    TRAIN_EVERY_STEPS,
    TRIAGE_CLASS_DELIVERY_TARGETS,
    TRIAGE_ORDERING_OUTCOME_REWARD,
    TRIAGE_RESPONSE_OUTCOME_REWARD,
    UPDATES_PER_TRAIN,
    WINDOW_SIZE,
    WIND_APPEAR_INTERVAL,
    WIND_DOMINATED_SELECTION_PENALTY,
    WIND_ENTRY_PENALTY,
    WIND_PENALTY,
    WIND_SHORTCUT_SELECTION_PENALTY,
)
from .agent import CTDEAgent
from .curriculum import CurriculumManager, training_epsilon_at_step
from .environment import Environment
from .evaluation import evaluate_policy
from .metrics import Data_Collection, TrainingEpisodeTracker
from .utils import get_peak_rss_mb, resolve_device


def train(headless=HEADLESS_MODE, output_dir=".", episodes=NUM_EPISODES,
          max_steps=MAX_STEPS, seed=7, checkpoint_every=250,
          device_name="auto", fast_math=False, mixed_precision=True,
          profile_memory=False,
          evaluation_every=config.EVALUATION_EVERY_EPISODES,
          evaluation_episodes=config.EVALUATION_EPISODES,
          rollout_workers=ROLLOUT_WORKERS, resume_checkpoint=None):
    if episodes < 1 or max_steps < 1 or checkpoint_every < 1:
        raise ValueError("episodes, max_steps, and checkpoint_every must be positive")
    if evaluation_every < 0 or evaluation_episodes < 1:
        raise ValueError(
            "evaluation_every must be non-negative and "
            "evaluation_episodes must be positive"
        )
    if rollout_workers < 1:
        raise ValueError('rollout_workers must be positive')
    for stage_index, stage in enumerate(CURRICULUM_STAGES):
        if stage['stage'] != stage_index:
            raise ValueError('Curriculum stage identifiers must be contiguous')
        if not 1 <= stage['initial_patients'] <= stage['max_patients'] \
                <= MAX_PATIENTS:
            raise ValueError(f'Invalid patient scale in curriculum stage {stage_index}')
        if not 0.0 <= stage['hazard_fraction'] <= 1.0:
            raise ValueError(f'Invalid hazard fraction in stage {stage_index}')
        if not 1 <= int(stage['patient_timer']) <= MAX_PATIENT_TIMER:
            raise ValueError(
                f'Invalid patient timer in curriculum stage {stage_index}'
            )
        if int(stage['spawn_interval']) < 1 or int(stage['spawn_jitter']) < 0:
            raise ValueError(
                f'Invalid spawn timing in curriculum stage {stage_index}'
            )
        if not (
                1 <= int(stage['spawn_batch_min'])
                <= int(stage['spawn_batch_max'])):
            raise ValueError(
                f'Invalid spawn batch in curriculum stage {stage_index}'
            )
        if int(stage['final_spawn_step']) < 1:
            raise ValueError(
                f'Invalid final spawn step in curriculum stage {stage_index}'
            )
        if (stage['max_patients'] > stage['initial_patients']
                and not stage['dynamic_spawning']):
            raise ValueError(
                f'Stage {stage_index} cannot spawn its configured patients'
            )
        for gate_name in (
                'delivery_gate', 'triage_gate', 'landing_gate',
                'lower_triage_gate', 'collision_rate_gate',
                'acuity_priority_gate', 'priority_fairness_gate',
                'triage_ordering_gate', 'wind_avoidance_gate',
                'low_signal_avoidance_gate'):
            if not 0.0 <= stage[gate_name] <= 1.0:
                raise ValueError(
                    f'Invalid {gate_name} in curriculum stage {stage_index}'
                )
        if stage['minimum_hazard_opportunities'] < 0:
            raise ValueError(
                'Minimum hazard opportunities cannot be negative in '
                f'curriculum stage {stage_index}'
            )

    output_dir_path = Path(output_dir).expanduser().resolve()
    output_dir_path.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = resolve_device(device_name)
    tensor_core_math = False
    if device.type == "cuda":
        tensor_core_math = fast_math or mixed_precision
        torch.backends.cuda.matmul.allow_tf32 = tensor_core_math
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = tensor_core_math
            torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision(
            "high" if tensor_core_math else "highest"
        )

    training_start = time.perf_counter()
    if profile_memory:
        tracemalloc.start()
    print("\n" + "="*60)
    print("MARL TRAINING")
    print("="*60)
    print(f"Grid Size:            {GRID_SIZE}x{GRID_SIZE}")
    print(f"Episodes:             {episodes}")
    print(f"Max Steps:            {max_steps}")
    print(f"Initial Patients:     {NUM_INITIAL_PATIENTS}")
    print(f"Max Patients:         {MAX_PATIENTS}")
    print(f"Baseline Spawn Int.:  {NEW_PATIENT_SPAWN_INTERVAL} steps")
    print(f"Maximum Patient Timer:{MAX_PATIENT_TIMER:>5} steps")
    print(f"Learning Rate:        {LEARNING_RATE}")
    print(f"Discount / N-step:    {GAMMA} / {N_STEP}")
    print(f"TD Reward Scale:      {TD_REWARD_SCALE}")
    print(f"Batch / Replay:       {config.BATCH_SIZE} / {config.BUFFER_CAPACITY}")
    print(f"Replay Warm-up:       {config.REPLAY_WARMUP} transitions")
    print(f"PER Alpha / Cap:      {PER_ALPHA} / {PER_PRIORITY_MAX}")
    print(f"Attention:            {SET_ATTENTION_BLOCKS} blocks, {ATTENTION_HEADS} heads")
    print(f"Obstacles:            {NUM_OBSTACLES}")
    print(f"Battery Capacity:     {MAX_BATTERY:.0f}%")
    print(f"Clean Endurance:      "
          f"{MAX_BATTERY / BATTERY_DRAIN_PER_STEP:.0f} steps")
    print(f"Battery Drain:        {BATTERY_DRAIN_PER_STEP}/step")
    print(f"Wind Extra Drain:     {BATTERY_DRAIN_IN_WIND}/step")
    print(f"Pad Standby Drain:    {BATTERY_DRAIN_AT_LANDING_ZONE}/step")
    print(f"Return Safety Buffer: {SAFE_RETURN_BATTERY_BUFFER:>5.1f}%")
    print("Return Cost Map:      obstacle + wind + signal + failures")
    print(f"Wind Rectangles:      {NUM_WIND_ZONE_RECTANGLES}")
    print(f"Low-Signal Rectangles: {NUM_LOW_SIGNAL_ZONE_RECTANGLES}")
    print(f"Hazard Refresh:       {WIND_APPEAR_INTERVAL}/"
          f"{LOW_SIGNAL_APPEAR_INTERVAL} steps (wind/low-signal)")
    print(f"Local Hazard View:    {LOCAL_GRID_SIZE}x{LOCAL_GRID_SIZE}")
    print(f"Low Signal Fail Prob: {LOW_SIGNAL_FAILURE_PROB}")
    print(f"Training Device:      {device}")
    if device.type == 'cuda':
        print(f"CUDA GPU:             {torch.cuda.get_device_name(device)}")
    print(f"Random Seed:          {seed}")
    print(f"TF32 Tensor Cores:    {tensor_core_math}")
    print(f"Training Cadence:     {UPDATES_PER_TRAIN} update / {TRAIN_EVERY_STEPS} steps")
    print(f"Stage Epsilon Reset:  {CURRICULUM_EPSILON_RESET:.2f} -> "
          f"{CURRICULUM_EPSILON_FLOOR:.2f} over "
          f"{CURRICULUM_EPSILON_DECAY_EPISODES} stage episodes")
    print(f"Parallel Rollouts:    {rollout_workers}")
    print(f"Replay Samples/Step:  "
          f"{config.BATCH_SIZE * UPDATES_PER_TRAIN / TRAIN_EVERY_STEPS:.1f}")
    print("Mission Curriculum:   " + " -> ".join(
        f"S{stage['stage']}:{stage['max_patients']}P"
        for stage in CURRICULUM_STAGES
    ))
    print("Triage Scarcity:      " + " -> ".join(
        f"S{stage['stage']}:{stage['patient_timer']}T/"
        f"{stage['spawn_interval']}I"
        for stage in CURRICULUM_STAGES
    ))
    if evaluation_every:
        print(f"Greedy Evaluation:    {evaluation_episodes} episodes every "
              f"{evaluation_every} training episodes")
    else:
        print("Greedy Evaluation:    disabled")
    print(f"Memory Profiling:     {profile_memory}")
    print("="*60 + "\n")

    print(f"Using device: {device}\n")
    print(f"Headless mode: {headless}")
    print(f"Output directory: {output_dir_path}\n")

    env = Environment(fixed_layout=False, episode_max_steps=max_steps)
    curriculum = CurriculumManager()
    data = Data_Collection()
    cuda_device_data = None
    if device.type == 'cuda':
        cuda_properties = torch.cuda.get_device_properties(device)
        cuda_device_data = {
            'name': cuda_properties.name,
            'total_memory_mb': float(
                cuda_properties.total_memory / (1024.0 ** 2)
            ),
            'compute_capability': [
                int(cuda_properties.major), int(cuda_properties.minor)
            ],
        }
    data.run_configuration = {
        'started_at': datetime.now().isoformat(),
        'episodes_requested': int(episodes),
        'max_steps_per_episode': int(max_steps),
        'seed': int(seed),
        'checkpoint_every': int(checkpoint_every),
        'evaluation_every': int(evaluation_every),
        'evaluation_episodes': int(evaluation_episodes),
        'rollout_workers': int(rollout_workers),
        'headless': bool(headless),
        'output_directory': str(output_dir_path),
        'requested_device': device_name,
        'resolved_device': str(device),
        'cuda_device': cuda_device_data,
        'fast_math_requested': bool(fast_math),
        'mixed_precision_requested': bool(mixed_precision),
        'python_memory_profiling_enabled': bool(profile_memory),
        'competence_gated_full_curriculum': True,
        'hard_stage_budget_curriculum_promotion': (
            CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM
        ),
        'guaranteed_final_stage_exposure': True,
        'battery_units': 'percentage_points',
        'maximum_battery': MAX_BATTERY,
        'clean_endurance_steps': float(
            MAX_BATTERY / BATTERY_DRAIN_PER_STEP
        ),
        'episode_continues_after_drone_death': True,
        'dead_drones_remain_physically_inactive': True,
        'pre_resolution_energy_return_landing': True,
        'per_drone_died_observation': True,
        'post_depletion_reminder_steps': int(
            POST_DEPLETION_REMINDER_STEPS
        ),
        'post_depletion_reminder_penalty': float(
            POST_DEPLETION_REMINDER_PENALTY
        ),
        'dead_landing_penalty': float(DEAD_LANDING_PENALTY),
        'curriculum_epsilon_reset': CURRICULUM_EPSILON_RESET,
        'curriculum_epsilon_floor': CURRICULUM_EPSILON_FLOOR,
        'curriculum_epsilon_decay_episodes': (
            CURRICULUM_EPSILON_DECAY_EPISODES
        ),
        'triage_response_time_tie_breaking': True,
        'patient_response_age_observation': True,
        'priority_weighted_response_reward': True,
        'progressive_hazard_penalty_curriculum': True,
        'candidate_rescue_energy_feasibility': True,
        'stage_specific_scarcity_curriculum': True,
        'constrained_energy_budget': True,
        'obstacle_aware_energy_return_reserve': True,
        'return_energy_risk_multiplier': RETURN_ENERGY_RISK_MULTIPLIER,
        'wind_signal_expected_cost_return_map': True,
        'single_return_safety_reserve': True,
        'pre_resolution_energy_return_shaping': True,
        'low_power_landing_zone_standby': True,
        'route_intercepting_hazards': True,
        'dense_priority_service_debt_reward': True,
        'counterfactual_collision_selection_penalties': True,
        'evaluation_trace_episode_limit': EVALUATION_TRACE_EPISODES,
        'evaluation_trace_record_limit': EVALUATION_TRACE_MAX_RECORDS,
        'obstacle_event_record_limit': (
            MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE
        ),
        'curriculum_stages': [dict(stage) for stage in CURRICULUM_STAGES],
        'curriculum_required_passes': int(CURRICULUM_REQUIRED_PASSES),
        'curriculum_episode_mix': {
            'current': CURRICULUM_CURRENT_PROBABILITY,
            'previous': CURRICULUM_PREVIOUS_PROBABILITY,
            'full': CURRICULUM_FULL_PROBABILITY,
        },
        'host': {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'processor': platform.processor(),
        },
        
        
        'training_obstacles': [
            list(position) for position in sorted(env.obstacles)
        ],
    }

    def save_training_data():
        data.run_configuration['episodes_completed_this_process'] = len(
            data.episodes
        )
        data.run_configuration['episodes_completed'] = (
            resumed_completed_episodes + len(data.episodes)
        )
        data.run_configuration['last_saved_at'] = datetime.now().isoformat()
        filename = output_dir_path / "training_metrics.json"
        return data.save_to_json(str(filename))

    metrics_journal_path = output_dir_path / 'training_metrics.jsonl'
    data.run_configuration['metrics_journal'] = str(metrics_journal_path)

    def append_metrics_journal(learning_data):

        index = -1
        diagnostic = data.episode_diagnostics[index]
        record = {
            'episode': int(data.episodes[index]),
            'timestamp': datetime.now().isoformat(),
            'curriculum_stage': int(diagnostic['curriculum_stage']),
            'curriculum_controller_stage': int(
                diagnostic['curriculum_controller_stage']
            ),
            'episode_mode': data.episode_modes[index],
            'reward': float(data.total_rewards[index]),
            'steps': int(data.steps_per_episode[index]),
            'delivered': int(data.patients_delivered_counts[index]),
            'died': int(data.patients_died_counts[index]),
            'spawned': int(data.patients_spawned_counts[index]),
            'landed': int(sum(
                getattr(data, f'agent_{agent_index}_landed')[index]
                for agent_index in range(NUM_AGENTS)
            )),
            'episode_patient_timer': int(
                diagnostic['episode_patient_timer']
            ),
            'patient_spawn_interval': int(
                diagnostic['patient_spawn_interval']
            ),
            'final_patient_spawn_step': int(
                diagnostic['final_patient_spawn_step']
            ),
            'hazard_penalty_scale': float(
                diagnostic['hazard_penalty_scale']
            ),
            'triage_efficiency': float(data.triage_efficiency[index]),
            'triage_delivery_ordering_score': float(
                data.triage_delivery_ordering_score[index]
            ),
            'triage_delivery_rate_ordering_score': float(
                data.triage_delivery_rate_ordering_score[index]
            ),
            'triage_response_time_ordering_score': float(
                data.triage_response_time_ordering_score[index]
            ),
            'high_vs_low_response_advantage': float(
                data.high_vs_low_response_advantage[index]
            ),
            'w3_vs_w1_response_advantage_steps': float(
                data.w3_vs_w1_response_advantage_steps[index]
            ),
            'w3_before_w1_response_fraction': float(
                data.w3_before_w1_response_fraction[index]
            ),
            'mean_delivered_response_time': float(
                data.mean_delivered_response_time[index]
            ),
            'obstacle_collisions': int(data.collisions_obstacles[index]),
            'agent_collisions': int(data.collisions_agents[index]),
            'wind_entries': int(sum(diagnostic['wind_entries_by_agent'])),
            'wind_exposure_steps': int(sum(
                diagnostic['wind_exposure_steps_by_agent']
            )),
            'wind_avoidance_rate': float(
                diagnostic['wind_avoidance_rate']
            ),
            'wind_dominated_avoidance_rate': float(
                diagnostic['wind_dominated_avoidance_rate']
            ),
            'wind_rational_entry_fraction': float(
                diagnostic['wind_rational_entry_fraction']
            ),
            'low_signal_entries': int(sum(
                diagnostic['low_signal_entries_by_agent']
            )),
            'low_signal_exposure_steps': int(sum(
                diagnostic['low_signal_exposure_steps_by_agent']
            )),
            'low_signal_avoidance_rate': float(
                diagnostic['low_signal_avoidance_rate']
            ),
            'low_signal_dominated_avoidance_rate': float(
                diagnostic['low_signal_dominated_avoidance_rate']
            ),
            'low_signal_rational_entry_fraction': float(
                diagnostic['low_signal_rational_entry_fraction']
            ),
            'termination_reason': diagnostic['termination_reason'],
            'mission_outcome': diagnostic['mission_outcome'],
            'rescue_success': bool(diagnostic['rescue_success']),
            'perfect_rescue': bool(diagnostic.get('perfect_rescue', False)),
            'safe_return_complete': bool(
                diagnostic['safe_return_complete']
            ),
            'local_reward_sum_error': float(
                diagnostic['local_reward_sum_error']
            ),
            'reward_components': {
                name: float(data.reward_components[name][index])
                for name in data.reward_component_names
            },
            'learning': {
                name: (
                    float(value) if isinstance(
                        value, (int, float, np.integer, np.floating)
                    ) else value
                )
                for name, value in learning_data.items()
            },
            'curriculum_state': curriculum.state_dict(),
        }
        for optional_name in (
            'unconstrained_obstacle_preferences_by_agent',
            'unconstrained_boundary_preferences_by_agent',
            'unconstrained_occupied_cell_preferences_by_agent',
            'obstacle_collision_rate_per_operational_step',
            'agent_collision_rate_per_operational_step',
            'wind_exposure_rate',
            'low_signal_exposure_rate',
            'wind_avoidance_rate',
            'low_signal_avoidance_rate',
            'wind_dominated_avoidance_rate',
            'low_signal_dominated_avoidance_rate',
            'wind_rational_entry_fraction',
            'low_signal_rational_entry_fraction',
            'low_signal_failure_rate',
            'wind_failure_rate',
            'battery_drain_by_agent',
            'wind_battery_drain_by_agent',
            'landing_standby_steps_by_agent',
            'energy_return_mode_steps_by_agent',
            'energy_return_progress_steps_by_agent',
            'energy_return_regress_steps_by_agent',
            'energy_return_activations_by_agent',
            'energy_margin_delta_by_agent',
            'reserve_violation_steps_by_agent',
            'minimum_safe_return_margin_by_agent',
            'total_battery_drain',
            'total_wind_battery_drain',
            'wind_energy_fraction',
            'battery_units_per_delivery',
            'weighted_deliveries_per_battery_unit',
            'energy_return_mode_fraction',
            'energy_return_progress_rate',
            'energy_return_regress_rate',
            'energy_return_success_rate',
            'mean_landing_battery',
            'minimum_landing_battery',
            'reserve_violation_rate',
        ):
            if optional_name in diagnostic:
                record[optional_name] = diagnostic[optional_name]
        with metrics_journal_path.open('a', encoding='utf-8') as journal:
            journal.write(json.dumps(record, separators=(',', ':')) + '\n')

    state_example = env.get_state()
    action_dim = ACTION_DIM
    print(f"Drone entity table:     {state_example['drones'].shape}")
    print(f"Patient entity table:   {state_example['patients'].shape}")
    print(f"Local grid table:       {state_example['local_grids'].shape}")
    print(f"Action dimension:       {action_dim}\n")
    print(f"Actions:                {', '.join(ACTION_NAMES)}\n")

    ctde_agent = CTDEAgent(
        action_dim,
        LEARNING_RATE,
        GAMMA,
        device,
        mixed_precision=mixed_precision
    )
    print(f"BF16 Mixed Precision: {ctde_agent.use_mixed_precision}")
    print(f"Fused Adam Optimizer: {ctde_agent.uses_fused_optimizer}\n")
    if sys.platform.startswith('linux') and device.type != 'cuda':
        print(
            "WARNING: Linux cloud training is not using CUDA. "
            "Verify the CUDA PyTorch build and run with --device cuda:0.\n",
            flush=True
        )

    resumed_completed_episodes = 0
    resumed_global_step = 0
    if resume_checkpoint is not None:
        checkpoint_path = Path(resume_checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f'Resume checkpoint does not exist: {checkpoint_path}'
            )
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=device, weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        architecture = checkpoint.get('architecture', {})
        for name, expected in {
            'grid_size': GRID_SIZE,
            'num_agents': NUM_AGENTS,
            'max_patients': MAX_PATIENTS,
            'action_dim': ACTION_DIM,
            'drone_state_dim': DRONE_STATE_DIM,
            'patient_state_dim': PATIENT_STATE_DIM,
            'local_grid_radius': LOCAL_GRID_RADIUS,
            'local_grid_size': LOCAL_GRID_SIZE,
        }.items():
            if int(architecture.get(name, -1)) != int(expected):
                raise ValueError(
                    f'Resume checkpoint {name} is incompatible: '
                    f"{architecture.get(name)} != {expected}"
                )
        ctde_agent.policy_net.load_state_dict(checkpoint['policy_state_dict'])
        ctde_agent.target_net.load_state_dict(checkpoint['target_state_dict'])
        ctde_agent.mixer.load_state_dict(checkpoint['mixer_state_dict'])
        ctde_agent.target_mixer.load_state_dict(
            checkpoint['target_mixer_state_dict']
        )
        ctde_agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        ctde_agent.learner_steps = int(checkpoint.get('learner_steps', 0))
        if 'curriculum_state' in checkpoint:
            curriculum.load_state_dict(checkpoint['curriculum_state'])
        resumed_completed_episodes = int(
            checkpoint.get('completed_episodes', 0)
        )
        resumed_global_step = int(checkpoint.get('global_step', 0))
        if resumed_completed_episodes >= episodes:
            raise ValueError(
                f'Checkpoint already completed {resumed_completed_episodes} '
                f'episodes, but --episodes is {episodes}'
            )
        data.run_configuration.update({
            'resumed_from_checkpoint': str(checkpoint_path),
            'resumed_completed_episodes': resumed_completed_episodes,
            'resumed_global_step': resumed_global_step,
            'resume_replay_restored': False,
        })
        print(
            f"Resumed checkpoint: {checkpoint_path}\n"
            f"  completed episodes: {resumed_completed_episodes}\n"
            f"  global/learner steps: {resumed_global_step}/"
            f"{ctde_agent.learner_steps}\n"
            "  replay: rebuilt with the normal warm-up\n",
            flush=True,
        )

    def save_checkpoint(completed_episodes, current_epsilon, current_global_step):
        checkpoint_path = output_dir_path / f"checkpoint_ep{completed_episodes}.pt"
        temporary_checkpoint_path = checkpoint_path.with_suffix(".pt.tmp")
        torch.save({
            "model_version": MODEL_VERSION,
            "completed_episodes": completed_episodes,
            "epsilon": current_epsilon,
            "global_step": current_global_step,
            "learner_steps": ctde_agent.learner_steps,
            "seed": seed,
            "device": str(device),
            "policy_state_dict": ctde_agent.policy_net.state_dict(),
            "target_state_dict": ctde_agent.target_net.state_dict(),
            "mixer_state_dict": ctde_agent.mixer.state_dict(),
            "target_mixer_state_dict": ctde_agent.target_mixer.state_dict(),
            "optimizer_state_dict": ctde_agent.optimizer.state_dict(),
            "replay_size": len(ctde_agent.joint_buffer),
            "replay_position": ctde_agent.joint_buffer.position,
            "replay_max_priority": ctde_agent.joint_buffer.max_priority,
            "train_every_steps": TRAIN_EVERY_STEPS,
            "updates_per_train": UPDATES_PER_TRAIN,
            "battery_units": "percentage_points",
            "maximum_battery": MAX_BATTERY,
            "battery_drain_per_step": BATTERY_DRAIN_PER_STEP,
            "battery_drain_in_wind": BATTERY_DRAIN_IN_WIND,
            "battery_drain_at_landing_zone": (
                BATTERY_DRAIN_AT_LANDING_ZONE
            ),
            "low_battery_threshold": LOW_BATTERY_THRESHOLD,
            "safe_return_battery_buffer": SAFE_RETURN_BATTERY_BUFFER,
            "energy_return_trigger_margin": ENERGY_RETURN_TRIGGER_MARGIN,
            "return_energy_risk_multiplier": (
                RETURN_ENERGY_RISK_MULTIPLIER
            ),
            "wind_signal_expected_cost_return_map": True,
            "single_return_safety_reserve": True,
            "route_intercepting_hazards": True,
            "dense_priority_service_debt_reward": True,
            "priority_service_potential_scale": (
                PRIORITY_SERVICE_POTENTIAL_SCALE
            ),
            "counterfactual_collision_selection_penalties": True,
            "post_depletion_reminder_steps": (
                POST_DEPLETION_REMINDER_STEPS
            ),
            "post_depletion_reminder_penalty": (
                POST_DEPLETION_REMINDER_PENALTY
            ),
            "dead_landing_penalty": DEAD_LANDING_PENALTY,
            "episode_continues_after_drone_death": True,
            "pre_resolution_energy_return_landing": True,
            "per_drone_died_observation": True,
            "curriculum_epsilon_reset": CURRICULUM_EPSILON_RESET,
            "curriculum_epsilon_floor": CURRICULUM_EPSILON_FLOOR,
            "curriculum_epsilon_decay_episodes": (
                CURRICULUM_EPSILON_DECAY_EPISODES
            ),
            "energy_usage_penalty_per_unit": (
                ENERGY_USAGE_PENALTY_PER_UNIT
            ),
            "safe_return_reserve_penalty": SAFE_RETURN_RESERVE_PENALTY,
            "energy_margin_shaping_factor": ENERGY_MARGIN_SHAPING_FACTOR,
            "response_wait_penalty_per_patient": (
                RESPONSE_WAIT_PENALTY_PER_PATIENT
            ),
            "response_time_delivery_reward": RESPONSE_TIME_DELIVERY_REWARD,
            "energy_standby_hover_penalty": (
                ENERGY_STANDBY_HOVER_PENALTY
            ),
            "mixed_precision": ctde_agent.use_mixed_precision,
            "fused_optimizer": ctde_agent.uses_fused_optimizer,
            "tensor_core_math": tensor_core_math,
            "evaluation_every": evaluation_every,
            "evaluation_episodes": evaluation_episodes,
            "architecture": {
                "grid_size": GRID_SIZE,
                "num_agents": NUM_AGENTS,
                "max_patients": MAX_PATIENTS,
                "action_dim": ACTION_DIM,
                "action_names": ACTION_NAMES,
                "drone_state_dim": DRONE_STATE_DIM,
                "patient_state_dim": PATIENT_STATE_DIM,
                "local_grid_radius": LOCAL_GRID_RADIUS,
                "local_grid_size": LOCAL_GRID_SIZE,
                "entity_embed_dim": ENTITY_EMBED_DIM,
                "attention_heads": ATTENTION_HEADS,
                "set_attention_blocks": SET_ATTENTION_BLOCKS,
                "mixer_embed_dim": MIXER_EMBED_DIM,
                "agent_id_embed_dim": AGENT_ID_EMBED_DIM,
                "central_grid_embed_dim": CENTRAL_GRID_EMBED_DIM,
                "agent_mix_context_dim": AGENT_MIX_CONTEXT_DIM,
                "mission_state_dim": MISSION_STATE_DIM,
            },
            "td_reward_scale": TD_REWARD_SCALE,
            "local_td_loss_weight": LOCAL_TD_LOSS_WEIGHT,
            "per_alpha": PER_ALPHA,
            "per_priority_max": PER_PRIORITY_MAX,
            "replay_uniform_fraction": REPLAY_UNIFORM_FRACTION,
            "replay_rescue_fraction": REPLAY_RESCUE_FRACTION,
            "replay_landing_fraction": REPLAY_LANDING_FRACTION,
            "mixer_min_raw_weight": MIXER_MIN_RAW_WEIGHT,
            "epsilon_is_per_agent": True,
            "safe_patient_spawn_deadline": True,
            "boundary_invalid_action_masking": False,
            "obstacle_action_masking": False,
            "occupied_cell_action_masking": False,
            "learned_obstacle_and_agent_avoidance": True,
            "action_conditioned_entity_attention": True,
            "phase_specific_dueling_heads": True,
            "fp32_action_value_heads": True,
            "phase_balanced_replay": True,
            "stage_and_phase_balanced_replay": True,
            "obstacle_aware_landing_distance": True,
            "constrained_energy_budget": True,
            "obstacle_aware_energy_return_reserve": True,
            "pre_resolution_energy_return_shaping": True,
            "candidate_rescue_energy_feasibility": True,
            "low_power_landing_zone_standby": True,
            "connected_random_mission_layout": True,
            "competence_gated_full_curriculum": True,
            "hard_stage_budget_curriculum_promotion": (
                CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM
            ),
            "guaranteed_final_stage_exposure": True,
            "curriculum_stages": CURRICULUM_STAGES,
            "curriculum_state": curriculum.state_dict(),
            "pending_only_local_patient_attention": True,
            "explicit_hover_action": True,
            "terminal_land_only_action_masking": True,
            "landing_zone_relative_direction_features": True,
            "irrecoverable_failure_termination": False,
            "post_resolution_landing_phase": True,
            "landing_after_patient_deaths": True,
            "reward_derived_local_td_credit": True,
            "agent_attributed_navigation_potential": True,
            "priority_neutral_unique_coverage_shaping": True,
            "individual_logistic_survival_dynamics": True,
            "expanded_decentralized_hazard_observation": True,
            "directional_hazard_corridor_features": True,
            "decision_aware_hazard_routing_reward": True,
            "triage_response_time_tie_breaking": True,
            "patient_response_age_observation": True,
            "priority_weighted_response_reward": True,
            "progressive_hazard_penalty_curriculum": True,
            "stage_specific_scarcity_curriculum": True,
            "wind_zone_refresh_interval_steps": WIND_APPEAR_INTERVAL,
            "low_signal_zone_refresh_interval_steps": (
                LOW_SIGNAL_APPEAR_INTERVAL
            ),
            "wind_penalty": WIND_PENALTY,
            "low_signal_penalty": LOW_SIGNAL_PENALTY,
            "wind_entry_penalty": WIND_ENTRY_PENALTY,
            "low_signal_entry_penalty": LOW_SIGNAL_ENTRY_PENALTY,
            "wind_dominated_selection_penalty": (
                WIND_DOMINATED_SELECTION_PENALTY
            ),
            "wind_shortcut_selection_penalty": (
                WIND_SHORTCUT_SELECTION_PENALTY
            ),
            "low_signal_dominated_selection_penalty": (
                LOW_SIGNAL_DOMINATED_SELECTION_PENALTY
            ),
            "low_signal_shortcut_selection_penalty": (
                LOW_SIGNAL_SHORTCUT_SELECTION_PENALTY
            ),
            "triage_class_delivery_targets": TRIAGE_CLASS_DELIVERY_TARGETS,
            "priority_fairness_outcome_reward": FAIRNESS_OUTCOME_REWARD,
            "triage_ordering_outcome_reward": (
                TRIAGE_ORDERING_OUTCOME_REWARD
            ),
            "triage_response_outcome_reward": (
                TRIAGE_RESPONSE_OUTCOME_REWARD
            ),
            "hazard_rectangles_may_overlap_obstacles": True,
            "supervised_targets_or_demonstrations": False,
        }, temporary_checkpoint_path)
        temporary_checkpoint_path.replace(checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
        return checkpoint_path

    
    
    online_parameters = (
        list(ctde_agent.policy_net.parameters())
        + list(ctde_agent.mixer.parameters())
    )
    model_parameters = sum(p.numel() for p in online_parameters)
    model_size_mb = sum(
        p.numel() * p.element_size() for p in online_parameters
    ) / (1024.0 ** 2)

    global_step = resumed_global_step
    epsilon = training_epsilon_at_step(
        global_step, curriculum.current_stage_episodes
    )

    print(
        f"Allocated joint replay: "
        f"{ctde_agent.joint_buffer.allocated_mb():.2f} MiB\n"
    )

    stop_requested = False

    def request_stop(signum, _frame):
        nonlocal stop_requested
        print(f"\nReceived signal {signum}; saving after the current episode.", flush=True)
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    screen = None
    clock = None
    if not headless:
        pygame.init()
        screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("MARL — Medical Supply Delivery")
        clock = pygame.time.Clock()

    if rollout_workers > 1:
        rollout_slots = []
        started_episodes = resumed_completed_episodes
        completed_episodes = resumed_completed_episodes
        next_evaluation_episode = (
            (
                (completed_episodes // evaluation_every + 1)
                * evaluation_every
            ) if evaluation_every > 0 else episodes + 1
        )
        next_checkpoint_episode = (
            (completed_episodes // checkpoint_every + 1) * checkpoint_every
        )
        next_train_step = (
            (global_step // TRAIN_EVERY_STEPS + 1) * TRAIN_EVERY_STEPS
        )

        def curriculum_selection_probability(selected_stage):
            if curriculum.current_stage == len(CURRICULUM_STAGES) - 1:
                return 1.0
            if selected_stage == curriculum.current_stage:
                return (
                    CURRICULUM_CURRENT_PROBABILITY
                    + (
                        CURRICULUM_PREVIOUS_PROBABILITY
                        if curriculum.current_stage == 0 else 0.0
                    )
                )
            if selected_stage == max(0, curriculum.current_stage - 1):
                return CURRICULUM_PREVIOUS_PROBABILITY
            return CURRICULUM_FULL_PROBABILITY

        def create_rollout_slot(stream_id):
            nonlocal started_episodes
            stage_index = curriculum.select_training_stage()
            rollout_env = Environment(
                fixed_layout=False, episode_max_steps=max_steps
            )
            rollout_state = rollout_env.reset(curriculum_stage=stage_index)
            tracker = TrainingEpisodeTracker(
                rollout_env,
                stage_index,
                curriculum_selection_probability(stage_index),
            )
            started_episodes += 1
            return {
                'stream_id': int(stream_id),
                'env': rollout_env,
                'state': rollout_state,
                'stage': stage_index,
                'tracker': tracker,
            }

        for stream_id in range(min(
                rollout_workers, episodes - started_episodes)):
            rollout_slots.append(create_rollout_slot(stream_id))

        while rollout_slots and completed_episodes < episodes:
            inference_start_ns = time.perf_counter_ns()
            batched_actions, batch_policy_diagnostics = (
                ctde_agent.select_actions_batch(
                    [slot['state'] for slot in rollout_slots],
                    epsilon,
                    return_diagnostics=True,
                )
            )
            batch_inference_ms = (
                time.perf_counter_ns() - inference_start_ns
            ) / 1_000_000.0
            inference_per_environment_ms = (
                batch_inference_ms / max(1, len(rollout_slots))
            )
            finished_slots = []
            for slot_index, (slot, actions) in enumerate(zip(
                    rollout_slots, batched_actions)):
                state_before = slot['state']
                next_state, _, done, step_data = slot['env'].step(actions)
                slot['tracker'].record_step(
                    state_before,
                    actions,
                    step_data,
                    inference_per_environment_ms,
                    unconstrained_actions=batch_policy_diagnostics[
                        'unconstrained_actions'
                    ][slot_index],
                )
                global_step += 1
                transition_done = bool(
                    done or slot['tracker'].steps >= (
                        max_steps + slot['env'].landing_grace_steps
                    )
                )
                ctde_agent.push(
                    state_before,
                    actions,
                    step_data['team_reward'],
                    step_data['local_rewards'],
                    step_data['event_flags'],
                    next_state,
                    transition_done,
                    curriculum_stage=slot['stage'],
                    stream_id=slot['stream_id'],
                )
                slot['state'] = next_state
                if transition_done:
                    finished_slots.append(slot)

            update_latency_ms = 0.0
            while global_step >= next_train_step:
                update_start_ns = time.perf_counter_ns()
                for _ in range(UPDATES_PER_TRAIN):
                    ctde_agent.train_step(
                        config.BATCH_SIZE,
                        global_step,
                        current_stage=curriculum.current_stage,
                    )
                update_latency_ms += (
                    time.perf_counter_ns() - update_start_ns
                ) / 1_000_000.0
                next_train_step += TRAIN_EVERY_STEPS
            if update_latency_ms > 0.0:
                for slot in rollout_slots:
                    slot['tracker'].training_update_latency_ms.append(
                        update_latency_ms
                    )
            epsilon = training_epsilon_at_step(
                global_step, curriculum.current_stage_episodes
            )

            if finished_slots:
                learning_data = ctde_agent.get_metrics()
                learning_data['per_beta'] = ctde_agent.beta_at_step(global_step)
                for slot in finished_slots:
                    curriculum.record_training_episode(slot['stage'])
                    result = slot['tracker'].finish(
                        slot['env'], global_step, ctde_agent.learner_steps, device
                    )
                    result['episode_diagnostics'][
                        'curriculum_controller_stage'
                    ] = int(curriculum.current_stage)
                    data.log_episode(
                        episode=completed_episodes,
                        total_reward=result['total_reward'],
                        success=result['success'],
                        agent_delivered=result['agent_delivered'],
                        patients_delivered_count=(
                            result['patients_delivered_count']
                        ),
                        patients_died_count=result['patients_died_count'],
                        patients_spawned_count=result['patients_spawned_count'],
                        landed=slot['env'].landed,
                        steps=slot['tracker'].steps,
                        collisions_obs=slot['tracker'].obstacle_collisions,
                        collisions_ag=slot['tracker'].agent_collisions,
                        wind_entries=slot['tracker'].wind_entries.tolist(),
                        low_signal_entries=(
                            slot['tracker'].low_signal_entries.tolist()
                        ),
                        epsilon=epsilon,
                        batteries=slot['env'].batteries,
                        triage_data=result['triage_data'],
                        complexity_data=result['complexity_data'],
                        learning_data=learning_data,
                        reward_component_totals=(
                            slot['tracker'].reward_components
                        ),
                        episode_diagnostics=result['episode_diagnostics'],
                        episode_mode=slot['env'].episode_mode,
                        curriculum_max_distance=(
                            slot['env'].curriculum_max_distance
                        ),
                        curriculum_max_landing_distance=(
                            slot['env'].curriculum_max_landing_distance
                        ),
                        curriculum_initial_distances=(
                            slot['env'].curriculum_initial_distances
                        ),
                        curriculum_success=result['curriculum_success'],
                        curriculum_start_step=0,
                    )
                    append_metrics_journal(learning_data)
                    completed_episodes += 1
                    print(
                        f"Ep {completed_episodes:>5} | "
                        f"Reward: {result['total_reward']:>8.2f} | "
                        f"Stage: S{slot['stage']} | ε: {epsilon:.3f} | "
                        f"Delivered: {result['patients_delivered_count']}/"
                        f"{result['patients_spawned_count']} | "
                        f"Died: {result['patients_died_count']} | "
                        f"Landed: {sum(slot['env'].landed)}/{NUM_AGENTS} | "
                        f"Steps: {slot['tracker'].steps} | "
                        f"End: {slot['env'].termination_reason} | "
                        f"Collisions(obs/ag): "
                        f"{slot['tracker'].obstacle_collisions}/"
                        f"{slot['tracker'].agent_collisions}",
                        flush=True,
                    )

                rollout_slots = [
                    slot for slot in rollout_slots
                    if slot not in finished_slots
                ]

                evaluation_due = bool(
                    evaluation_every > 0
                    and (
                        completed_episodes >= next_evaluation_episode
                        or completed_episodes >= episodes
                    )
                )
                if evaluation_due:
                    evaluated_stage = curriculum.current_stage
                    evaluation_data = evaluate_policy(
                        ctde_agent,
                        max_steps=max_steps,
                        seed=seed + 100000,
                        num_episodes=evaluation_episodes,
                        curriculum_stage=evaluated_stage,
                    )
                    if evaluated_stage < len(CURRICULUM_STAGES) - 1:
                        evaluation_data['full_mission_evaluation'] = (
                            evaluate_policy(
                                ctde_agent,
                                max_steps=max_steps,
                                seed=seed + 200000,
                                num_episodes=evaluation_episodes,
                                curriculum_stage=(
                                    len(CURRICULUM_STAGES) - 1
                                ),
                            )
                        )
                    gate_record = curriculum.record_evaluation(
                        evaluation_data, completed_episodes
                    )
                    epsilon = training_epsilon_at_step(
                        global_step, curriculum.current_stage_episodes
                    )
                    evaluation_data['curriculum_gate'] = gate_record
                    evaluation_data['training_episode'] = completed_episodes
                    evaluation_data['global_step'] = global_step
                    data.evaluation_history.append(evaluation_data)
                    print(
                        f"  Greedy S{evaluated_stage} | delivered "
                        f"{evaluation_data['mean_delivered']:.2f}/"
                        f"{CURRICULUM_STAGES[evaluated_stage]['max_patients']} | "
                        f"triage "
                        f"{evaluation_data['mean_triage_efficiency']:.3f} | "
                        f"lower-floor "
                        f"{evaluation_data['mean_lower_triage_delivery_floor']:.3f} | "
                        f"priority "
                        f"{evaluation_data['mean_acuity_priority_score']:.3f} | "
                        f"priority-fairness "
                        f"{evaluation_data['mean_priority_fairness_attainment']:.3f} | "
                        f"ordering(rate/response/combined) "
                        f"{evaluation_data['mean_triage_delivery_rate_ordering_score']:.3f}/"
                        f"{evaluation_data['mean_triage_response_time_ordering_score']:.3f}/"
                        f"{evaluation_data['mean_triage_delivery_ordering_score']:.3f} | "
                        f"response W3/W1 "
                        f"{evaluation_data['mean_response_time_w3']:.1f}/"
                        f"{evaluation_data['mean_response_time_w1']:.1f} | "
                        f"avoidance(w/ls) "
                        f"{evaluation_data['aggregate_wind_avoidance_rate']:.3f}/"
                        f"{evaluation_data['aggregate_low_signal_avoidance_rate']:.3f} | "
                        f"rational-entry(w/ls) "
                        f"{evaluation_data['aggregate_wind_rational_entry_fraction']:.3f}/"
                        f"{evaluation_data['aggregate_low_signal_rational_entry_fraction']:.3f} | "
                        f"collision-rate "
                        f"{max(evaluation_data['mean_obstacle_collision_rate_per_operational_step'], evaluation_data['mean_agent_collision_rate_per_operational_step']):.4f} | "
                        f"landed {evaluation_data['mean_landed']:.2f}/"
                        f"{NUM_AGENTS} | energy-free/progress "
                        f"{evaluation_data['battery_depletion_free_rate']:.3f}/"
                        f"{evaluation_data['mean_energy_return_progress_rate']:.3f} | "
                        f"gate pass="
                        f"{gate_record['passed']} | promoted="
                        f"{gate_record['promoted']}",
                        flush=True,
                    )
                    while next_evaluation_episode <= completed_episodes:
                        next_evaluation_episode += evaluation_every

                checkpoint_due = bool(
                    completed_episodes >= next_checkpoint_episode
                    or completed_episodes >= episodes
                    or stop_requested
                )
                if checkpoint_due:
                    save_training_data()
                    save_checkpoint(completed_episodes, epsilon, global_step)
                    while next_checkpoint_episode <= completed_episodes:
                        next_checkpoint_episode += checkpoint_every

                while (not stop_requested
                       and started_episodes < episodes
                       and len(rollout_slots) < rollout_workers):
                    used_stream_ids = {
                        slot['stream_id'] for slot in rollout_slots
                    }
                    stream_id = next(
                        candidate for candidate in range(rollout_workers)
                        if candidate not in used_stream_ids
                    )
                    rollout_slots.append(create_rollout_slot(stream_id))

            if stop_requested:
                save_training_data()
                save_checkpoint(completed_episodes, epsilon, global_step)
                print("Graceful stop requested; saved completed episodes.")
                break

    serial_episode_start = (
        episodes if rollout_workers > 1 else resumed_completed_episodes
    )
    for episode in range(serial_episode_start, episodes):
        episode_curriculum_stage = curriculum.select_training_stage()
        curriculum_probability = (
            1.0 if curriculum.current_stage == len(CURRICULUM_STAGES) - 1
            else (
                CURRICULUM_CURRENT_PROBABILITY
                + (
                    CURRICULUM_PREVIOUS_PROBABILITY
                    if curriculum.current_stage == 0 else 0.0
                )
                if episode_curriculum_stage == curriculum.current_stage
                else CURRICULUM_PREVIOUS_PROBABILITY
                if episode_curriculum_stage == max(0, curriculum.current_stage - 1)
                else CURRICULUM_FULL_PROBABILITY
            )
        )
        states = env.reset(curriculum_stage=episode_curriculum_stage)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        episode_local_reward_totals = np.zeros(NUM_AGENTS, dtype=np.float64)
        episode_local_potential_rewards = np.zeros(NUM_AGENTS, dtype=np.float64)
        total_reward = 0.0
        steps = 0
        episode_wind_entries = [0] * NUM_AGENTS
        episode_wind_exposure_steps = [0] * NUM_AGENTS
        episode_wind_exits = [0] * NUM_AGENTS
        episode_wind_failures = [0] * NUM_AGENTS
        episode_low_signal_entries = [0] * NUM_AGENTS
        episode_low_signal_exposure_steps = [0] * NUM_AGENTS
        episode_low_signal_exits = [0] * NUM_AGENTS
        episode_low_signal_failures = [0] * NUM_AGENTS
        episode_operational_steps = [0] * NUM_AGENTS
        episode_movement_actions = 0
        episode_wind_command_attempts = 0
        episode_low_signal_command_attempts = 0
        episode_wind_avoidance_opportunities = 0
        episode_wind_hazard_selections = 0
        episode_wind_dominated_hazard_selections = 0
        episode_wind_shortcut_hazard_selections = 0
        episode_low_signal_avoidance_opportunities = 0
        episode_low_signal_hazard_selections = 0
        episode_low_signal_dominated_hazard_selections = 0
        episode_low_signal_shortcut_hazard_selections = 0
        episode_wind_entry_progress_cells = 0.0
        episode_low_signal_entry_progress_cells = 0.0
        episode_wind_zone_refreshes = 0
        episode_low_signal_zone_refreshes = 0
        episode_wind_refresh_onsets = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_low_signal_refresh_onsets = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_agent_delivered = [False] * NUM_AGENTS
        episode_deliveries_by_agent = [0] * NUM_AGENTS
        episode_obstacle_collisions = 0
        episode_obstacle_collision_steps = 0
        episode_obstacle_opportunities = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_obstacle_actions_selected = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_dominated_obstacle_selections = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_dominated_agent_conflict_selections = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_obstacle_collisions_by_agent = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_obstacle_collision_events = []
        episode_agent_collisions = 0
        episode_same_destination_collisions = 0
        episode_head_on_collisions = 0
        episode_collision_steps = 0
        episode_rescue_collisions = 0
        episode_landing_collisions = 0
        episode_collision_pair_matrix = np.zeros(
            (NUM_AGENTS, NUM_AGENTS), dtype=np.int64
        )
        episode_collisions_by_agent = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_action_counts = np.zeros(
            (NUM_AGENTS, ACTION_DIM), dtype=np.int64
        )
        episode_collision_recovery_actions = np.zeros(
            (NUM_AGENTS, ACTION_DIM), dtype=np.int64
        )
        episode_obstacle_recovery_actions = np.zeros(
            (NUM_AGENTS, ACTION_DIM), dtype=np.int64
        )
        previous_step_collision_flags = [0] * NUM_AGENTS
        previous_step_obstacle_flags = [0] * NUM_AGENTS
        episode_action_histories = [[] for _ in range(NUM_AGENTS)]
        episode_valid_action_counts = []
        episode_minimum_agent_distance = 2 * GRID_SIZE
        episode_maximum_collision_streak = 0
        episode_maximum_agent_collision_streak = 0
        episode_maximum_obstacle_collision_streak = 0
        episode_phase_steps = {'rescue': 0, 'landing': 0, 'irrecoverable': 0}
        episode_phase_action_counts = {
            phase: np.zeros((NUM_AGENTS, ACTION_DIM), dtype=np.int64)
            for phase in ('rescue', 'landing', 'irrecoverable')
        }
        episode_phase_obstacle_opportunities = {
            phase: np.zeros(NUM_AGENTS, dtype=np.int64)
            for phase in ('rescue', 'landing', 'irrecoverable')
        }
        episode_phase_obstacle_actions_selected = {
            phase: np.zeros(NUM_AGENTS, dtype=np.int64)
            for phase in ('rescue', 'landing', 'irrecoverable')
        }
        episode_phase_obstacle_collisions = {
            phase: np.zeros(NUM_AGENTS, dtype=np.int64)
            for phase in ('rescue', 'landing', 'irrecoverable')
        }
        episode_landing_progress_available = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_landing_distance_reduced = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_landing_distance_increased = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_landing_distance_unchanged = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_landing_hover_with_progress = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_patient_events = []
        episode_landing_events = []
        episode_landing_zone_arrival_events = []
        episode_landing_zone_departure_events = []
        episode_landing_only_action_states = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_forced_terminal_landing_actions = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_landing_time_from_zone_arrival = [-1] * NUM_AGENTS
        episode_battery_depletion_events = []
        episode_dead_landing_events = []
        episode_death_penalty_applications = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_death_reminder_penalty_applications = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_battery_drain = np.zeros(NUM_AGENTS, dtype=np.float64)
        episode_wind_battery_drain = np.zeros(NUM_AGENTS, dtype=np.float64)
        episode_landing_standby_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_energy_return_mode_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_energy_return_progress_steps = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_energy_return_regress_steps = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_energy_return_activations = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        previous_episode_energy_return_flags = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        episode_energy_margin_delta = np.zeros(
            NUM_AGENTS, dtype=np.float64
        )
        episode_reserve_violation_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        episode_minimum_safe_return_margin = np.full(
            NUM_AGENTS, np.inf, dtype=np.float64
        )
        episode_death_shaping_guards = 0
        episode_potential_deltas = []
        episode_raw_potential_changes = []
        episode_reward_components = {
            name: 0.0 for name in data.reward_component_names
        }
        episode_phase_reward_components = {
            phase: {
                name: 0.0 for name in data.reward_component_names
            }
            for phase in ('rescue', 'landing', 'irrecoverable')
        }
        episode_inference_ms = []
        episode_environment_ms = []
        episode_update_ms = []

        for step in range(max_steps + env.landing_grace_steps):
            steps += 1

            inference_start_ns = time.perf_counter_ns()
            actions = ctde_agent.select_actions(states, epsilon)
            episode_valid_action_counts.extend(
                states['action_masks'].sum(axis=1).tolist()
            )
            for agent_index in range(NUM_AGENTS):
                if not states['drones'][agent_index, 3] \
                        and not states['drones'][agent_index, 4]:
                    episode_operational_steps[agent_index] += 1
            for agent_index, action in enumerate(actions):
                episode_action_counts[agent_index, action] += 1
                episode_action_histories[agent_index].append(action)
                if previous_step_collision_flags[agent_index]:
                    episode_collision_recovery_actions[
                        agent_index, action
                    ] += 1
                if previous_step_obstacle_flags[agent_index]:
                    episode_obstacle_recovery_actions[
                        agent_index, action
                    ] += 1
            
            
            
            episode_inference_ms.append(
                (time.perf_counter_ns() - inference_start_ns) / 1_000_000.0
            )

            next_states, rewards, done, step_data = env.step(actions)
            episode_environment_ms.append(step_data['environment_step_latency_ms'])

            for delivery_event in step_data['patient_delivery_events']:
                agent_index = delivery_event['agent']
                episode_agent_delivered[agent_index] = True
                episode_deliveries_by_agent[agent_index] += 1
                episode_patient_events.append({
                    'type': 'delivery', **delivery_event
                })
            for death_event in step_data['patient_death_events']:
                episode_patient_events.append({'type': 'death', **death_event})
            for escalation_event in step_data[
                    'patient_weight_escalation_events']:
                episode_patient_events.append({
                    'type': 'triage_escalation', **escalation_event
                })
            for patient_index in step_data['patient_spawn_events']:
                episode_patient_events.append({
                    'type': 'spawn',
                    'patient': patient_index,
                    'step': env.episode_step,
                })
            episode_landing_events.extend(step_data['landing_events'])
            episode_landing_zone_arrival_events.extend(
                step_data['landing_zone_arrival_events']
            )
            episode_landing_zone_departure_events.extend(
                step_data['landing_zone_departure_events']
            )
            episode_landing_only_action_states += np.asarray(
                step_data['landing_only_action_flags'], dtype=np.int64
            )
            episode_forced_terminal_landing_actions += np.asarray(
                step_data['forced_terminal_landing_actions'], dtype=np.int64
            )
            for landing_event in step_data['landing_events']:
                if landing_event['successful']:
                    episode_landing_time_from_zone_arrival[
                        landing_event['agent']
                    ] = landing_event['steps_from_zone_arrival']
            episode_battery_depletion_events.extend(
                step_data['battery_depletion_events']
            )
            episode_dead_landing_events.extend(
                step_data['dead_landing_events']
            )
            episode_death_penalty_applications += np.asarray(
                step_data['death_penalty_applications'], dtype=np.int64
            )
            episode_death_reminder_penalty_applications += np.asarray(
                step_data[
                    'death_reminder_penalty_applications'
                ], dtype=np.int64
            )
            step_battery_drain = np.asarray(
                step_data['battery_drain_by_agent'], dtype=np.float64
            )
            episode_battery_drain += step_battery_drain
            episode_wind_battery_drain += np.asarray(
                step_data['wind_battery_drain_by_agent'], dtype=np.float64
            )
            episode_landing_standby_steps += np.asarray(
                step_data['landing_standby_steps'], dtype=np.int64
            )
            episode_energy_return_flags = np.asarray(
                step_data['energy_return_mode_flags'], dtype=np.int64
            )
            episode_energy_return_mode_steps += episode_energy_return_flags
            episode_energy_return_progress_steps += np.asarray(
                step_data['energy_return_progress_flags'], dtype=np.int64
            )
            episode_energy_return_regress_steps += np.asarray(
                step_data['energy_return_regress_flags'], dtype=np.int64
            )
            episode_energy_return_activations += (
                (episode_energy_return_flags > 0)
                & (previous_episode_energy_return_flags == 0)
            ).astype(np.int64)
            previous_episode_energy_return_flags = (
                episode_energy_return_flags
            )
            episode_energy_margin_delta += np.asarray(
                step_data['energy_margin_delta_by_agent'], dtype=np.float64
            )
            episode_reserve_violation_steps += np.asarray(
                step_data['reserve_violation_flags'], dtype=np.int64
            )
            operational_battery_mask = step_battery_drain > 0.0
            step_safe_return_margins = np.asarray(
                step_data['safe_return_margin_after'], dtype=np.float64
            )
            episode_minimum_safe_return_margin[
                operational_battery_mask
            ] = np.minimum(
                episode_minimum_safe_return_margin[operational_battery_mask],
                step_safe_return_margins[operational_battery_mask],
            )
            
            for i in range(NUM_AGENTS):
                episode_local_reward_totals[i] += step_data['local_rewards'][i]
                episode_local_potential_rewards[i] += step_data[
                    'local_potential_rewards'
                ][i]
                episode_wind_entries[i] += step_data['wind_entries'][i]
                episode_wind_exposure_steps[i] += step_data[
                    'wind_exposure_steps'
                ][i]
                episode_wind_exits[i] += step_data['wind_exits'][i]
                episode_wind_failures[i] += step_data['wind_failures'][i]
                episode_low_signal_entries[i] += step_data['low_signal_entries'][i]
                episode_low_signal_exposure_steps[i] += step_data[
                    'low_signal_exposure_steps'
                ][i]
                episode_low_signal_exits[i] += step_data[
                    'low_signal_exits'
                ][i]
                episode_low_signal_failures[i] += step_data[
                    'low_signal_failures'
                ][i]
            episode_movement_actions += int(step_data['movement_actions'])
            episode_wind_command_attempts += int(
                step_data['wind_command_attempts']
            )
            episode_low_signal_command_attempts += int(
                step_data['low_signal_command_attempts']
            )
            episode_wind_avoidance_opportunities += int(
                step_data['wind_avoidance_opportunities']
            )
            episode_wind_hazard_selections += int(
                step_data['wind_hazard_selections']
            )
            episode_wind_dominated_hazard_selections += int(
                step_data['wind_dominated_hazard_selections']
            )
            episode_wind_shortcut_hazard_selections += int(
                step_data['wind_shortcut_hazard_selections']
            )
            episode_low_signal_avoidance_opportunities += int(
                step_data['low_signal_avoidance_opportunities']
            )
            episode_low_signal_hazard_selections += int(
                step_data['low_signal_hazard_selections']
            )
            episode_low_signal_dominated_hazard_selections += int(
                step_data['low_signal_dominated_hazard_selections']
            )
            episode_low_signal_shortcut_hazard_selections += int(
                step_data['low_signal_shortcut_hazard_selections']
            )
            episode_wind_entry_progress_cells += float(
                step_data['wind_entry_progress_cells']
            )
            episode_low_signal_entry_progress_cells += float(
                step_data['low_signal_entry_progress_cells']
            )
            episode_wind_zone_refreshes += int(
                step_data['wind_zone_refreshed']
            )
            episode_low_signal_zone_refreshes += int(
                step_data['low_signal_zone_refreshed']
            )
            episode_wind_refresh_onsets += np.asarray(
                step_data['wind_refresh_onset_agents'], dtype=np.int64
            )
            episode_low_signal_refresh_onsets += np.asarray(
                step_data['low_signal_refresh_onset_agents'], dtype=np.int64
            )
            episode_obstacle_collisions += step_data['obstacle_collisions']
            episode_obstacle_collision_steps += int(
                step_data['obstacle_collisions'] > 0
            )
            episode_obstacle_opportunities += np.asarray(
                step_data['obstacle_action_opportunities'], dtype=np.int64
            )
            episode_obstacle_actions_selected += np.asarray(
                step_data['obstacle_action_selected'], dtype=np.int64
            )
            episode_dominated_obstacle_selections += np.asarray(
                step_data['dominated_obstacle_selections'], dtype=np.int64
            )
            episode_dominated_agent_conflict_selections += np.asarray(
                step_data['dominated_agent_conflict_selections'],
                dtype=np.int64,
            )
            episode_obstacle_collisions_by_agent += np.asarray(
                step_data['obstacle_collision_flags'], dtype=np.int64
            )
            remaining_obstacle_event_slots = max(
                0,
                MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE
                - len(episode_obstacle_collision_events),
            )
            if remaining_obstacle_event_slots:
                episode_obstacle_collision_events.extend(
                    step_data['obstacle_collision_events'][
                        :remaining_obstacle_event_slots
                    ]
                )
            episode_agent_collisions += step_data['agent_collisions']
            episode_same_destination_collisions += step_data[
                'same_destination_collisions'
            ]
            episode_head_on_collisions += step_data['head_on_collisions']
            episode_collision_steps += int(step_data['agent_collisions'] > 0)
            episode_maximum_collision_streak = max(
                episode_maximum_collision_streak,
                step_data['max_collision_streak']
            )
            episode_maximum_agent_collision_streak = max(
                episode_maximum_agent_collision_streak,
                step_data['max_agent_collision_streak']
            )
            episode_maximum_obstacle_collision_streak = max(
                episode_maximum_obstacle_collision_streak,
                step_data['max_obstacle_collision_streak']
            )
            episode_phase_steps[step_data['phase_before']] += 1
            phase_before = step_data['phase_before']
            for agent_index, action in enumerate(actions):
                episode_phase_action_counts[
                    phase_before
                ][agent_index, action] += 1
            episode_phase_obstacle_opportunities[phase_before] += np.asarray(
                step_data['obstacle_action_opportunities'], dtype=np.int64
            )
            episode_phase_obstacle_actions_selected[phase_before] += np.asarray(
                step_data['obstacle_action_selected'], dtype=np.int64
            )
            episode_phase_obstacle_collisions[phase_before] += np.asarray(
                step_data['obstacle_collision_flags'], dtype=np.int64
            )
            episode_landing_progress_available += np.asarray(
                step_data['landing_progress_actions_available'], dtype=np.int64
            )
            episode_landing_distance_reduced += np.asarray(
                step_data['landing_distance_reduced'], dtype=np.int64
            )
            episode_landing_distance_increased += np.asarray(
                step_data['landing_distance_increased'], dtype=np.int64
            )
            episode_landing_distance_unchanged += np.asarray(
                step_data['landing_distance_unchanged'], dtype=np.int64
            )
            episode_landing_hover_with_progress += np.asarray(
                step_data['landing_hover_with_progress_available'], dtype=np.int64
            )
            if step_data['phase_before'] == 'rescue':
                episode_rescue_collisions += step_data['agent_collisions']
            elif step_data['phase_before'] == 'landing':
                episode_landing_collisions += step_data['agent_collisions']
            if step_data['minimum_agent_distance'] >= 0:
                episode_minimum_agent_distance = min(
                    episode_minimum_agent_distance,
                    step_data['minimum_agent_distance']
                )
            for pair in step_data['collision_pairs']:
                episode_collision_pair_matrix[pair[0], pair[1]] += 1
                episode_collision_pair_matrix[pair[1], pair[0]] += 1
            episode_collisions_by_agent += np.asarray(
                step_data['agent_collision_flags'], dtype=np.int64
            )
            previous_step_collision_flags = step_data['agent_collision_flags']
            previous_step_obstacle_flags = step_data[
                'obstacle_collision_flags'
            ]
            episode_death_shaping_guards += step_data[
                'death_positive_shaping_prevented'
            ]
            episode_potential_deltas.append(step_data['potential_delta'])
            episode_raw_potential_changes.append(
                step_data['raw_potential_change']
            )
            for component_name, component_value in step_data['reward_components'].items():
                episode_reward_components[component_name] += component_value
                episode_phase_reward_components[phase_before][
                    component_name
                ] += component_value

            global_step += 1
            transition_done = bool(
                done or step == max_steps + env.landing_grace_steps - 1
            )
            ctde_agent.push(
                states,
                actions,
                step_data['team_reward'],
                step_data['local_rewards'],
                step_data['event_flags'],
                next_states,
                transition_done,
                curriculum_stage=episode_curriculum_stage,
                stream_id=0,
            )
            total_reward += step_data['team_reward']

            if global_step % TRAIN_EVERY_STEPS == 0:
                update_start_ns = time.perf_counter_ns()
                for _ in range(UPDATES_PER_TRAIN):
                    ctde_agent.train_step(
                        config.BATCH_SIZE,
                        global_step,
                        current_stage=curriculum.current_stage,
                    )
                
                
                episode_update_ms.append(
                    (time.perf_counter_ns() - update_start_ns) / 1_000_000.0
                )

            states = next_states
            epsilon = training_epsilon_at_step(
                global_step, curriculum.current_stage_episodes
            )

            if not headless and episode % 1000 == 0:
                
                clock.tick(60)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        save_training_data()
                        return

            if done:
                break

        patients_delivered_count = sum(env.patients_actually_delivered)
        patients_died_count      = sum(env.patients_died)
        patients_spawned_count = sum(env.patient_active)

        triage_data = TrainingEpisodeTracker.triage_metrics(env)

        curriculum.record_training_episode(episode_curriculum_stage)
        curriculum_success = bool(
            episode_curriculum_stage < len(CURRICULUM_STAGES) - 1
            and env.mission_success()
        )
        
        
        success = (
            env.episode_mode == "full_mission"
            and env.mission_success()
        )
        learning_data = ctde_agent.get_metrics()
        learning_data['per_beta'] = ctde_agent.beta_at_step(global_step)

        
        
        
        complexity_data = {
            'inference_latency_ms': float(np.mean(episode_inference_ms)),
            'environment_step_latency_ms': float(np.mean(episode_environment_ms)),
            'training_update_latency_ms': (
                float(np.mean(episode_update_ms)) if episode_update_ms else 0.0
            ),
            'total_decision_latency_ms': float(np.mean(episode_inference_ms) +
                                               np.mean(episode_environment_ms)),
            'process_rss_mb': float(get_peak_rss_mb()),
        }
        action_switches = []
        two_action_oscillations = []
        for action_history in episode_action_histories:
            action_switches.append(sum(
                action_history[index] != action_history[index - 1]
                for index in range(1, len(action_history))
            ))
            two_action_oscillations.append(sum(
                action_history[index] == action_history[index - 2]
                and action_history[index] != action_history[index - 1]
                for index in range(2, len(action_history))
            ))
        episode_diagnostics = {
            'episode_mode': env.episode_mode,
            'curriculum_stage': int(episode_curriculum_stage),
            'curriculum_stage_name': env.curriculum_stage_name,
            'hazard_penalty_scale': float(env.hazard_penalty_scale),
            'episode_patient_timer': int(env.episode_patient_timer),
            'patient_spawn_interval': int(env.patient_spawn_interval),
            'patient_spawn_jitter': int(env.patient_spawn_jitter),
            'patient_spawn_batch_range': [
                int(env.minimum_patient_spawn_batch),
                int(env.maximum_patient_spawn_batch),
            ],
            'final_patient_spawn_step': int(
                env.final_patient_spawn_step
            ),
            'curriculum_controller_stage': int(curriculum.current_stage),
            'full_mission_success': bool(success),
            'curriculum_success': bool(curriculum_success),
            'curriculum_probability': float(curriculum_probability),
            'curriculum_max_distance': int(env.curriculum_max_distance),
            'curriculum_max_landing_distance': int(
                env.curriculum_max_landing_distance
            ),
            'curriculum_start_step': int(env.curriculum_start_step),
            'curriculum_initial_distances': list(
                env.curriculum_initial_distances
            ),
            'termination_reason': env.termination_reason,
            'mission_outcome': env.mission_outcome_metrics(),
            'rescue_success': bool(env.rescue_success()),
            'perfect_rescue': bool(env.perfect_rescue()),
            'safe_return_complete': bool(env.safe_return_complete()),
            'landing_deadline_step': int(env.landing_deadline),
            'landing_completion_step': int(env.landing_completion_step),
            'start_positions': [list(position) for position in env.start_positions],
            'patient_positions': [
                list(position) for position in env.patient_positions
            ],
            'landing_zones': [list(position) for position in env.landing_zones],
            'deliveries_by_agent': episode_deliveries_by_agent,
            'local_reward_totals': episode_local_reward_totals.tolist(),
            'local_potential_reward_totals': (
                episode_local_potential_rewards.tolist()
            ),
            'local_reward_sum_error': float(
                episode_local_reward_totals.sum() - total_reward
            ),
            'collisions_by_agent': episode_collisions_by_agent.tolist(),
            'obstacle_collision_steps': episode_obstacle_collision_steps,
            'obstacle_action_opportunities_by_agent': (
                episode_obstacle_opportunities.tolist()
            ),
            'obstacle_actions_selected_by_agent': (
                episode_obstacle_actions_selected.tolist()
            ),
            'dominated_obstacle_selections_by_agent': (
                episode_dominated_obstacle_selections.tolist()
            ),
            'dominated_agent_conflict_selections_by_agent': (
                episode_dominated_agent_conflict_selections.tolist()
            ),
            'obstacle_collisions_by_agent': (
                episode_obstacle_collisions_by_agent.tolist()
            ),
            'obstacle_collision_events': episode_obstacle_collision_events,
            'collision_pair_matrix': episode_collision_pair_matrix.tolist(),
            'same_destination_collisions': episode_same_destination_collisions,
            'head_on_collisions': episode_head_on_collisions,
            'collision_steps': episode_collision_steps,
            'rescue_collisions': episode_rescue_collisions,
            'landing_collisions': episode_landing_collisions,
            'maximum_collision_streak': episode_maximum_collision_streak,
            'maximum_agent_collision_streak': (
                episode_maximum_agent_collision_streak
            ),
            'maximum_obstacle_collision_streak': (
                episode_maximum_obstacle_collision_streak
            ),
            'minimum_agent_distance': (
                episode_minimum_agent_distance
                if episode_minimum_agent_distance < 2 * GRID_SIZE else -1
            ),
            'action_counts': episode_action_counts.tolist(),
            'collision_recovery_action_counts': (
                episode_collision_recovery_actions.tolist()
            ),
            'obstacle_recovery_action_counts': (
                episode_obstacle_recovery_actions.tolist()
            ),
            'phase_action_counts': {
                phase: counts.tolist()
                for phase, counts in episode_phase_action_counts.items()
            },
            'phase_obstacle_action_opportunities_by_agent': {
                phase: counts.tolist()
                for phase, counts in (
                    episode_phase_obstacle_opportunities.items()
                )
            },
            'phase_obstacle_actions_selected_by_agent': {
                phase: counts.tolist()
                for phase, counts in (
                    episode_phase_obstacle_actions_selected.items()
                )
            },
            'phase_obstacle_collisions_by_agent': {
                phase: counts.tolist()
                for phase, counts in episode_phase_obstacle_collisions.items()
            },
            'phase_reward_components': episode_phase_reward_components,
            'action_switches': action_switches,
            'two_action_oscillations': two_action_oscillations,
            'operational_steps_by_agent': episode_operational_steps,
            'operational_agent_steps': int(sum(episode_operational_steps)),
            'movement_actions': int(episode_movement_actions),
            'wind_command_attempts': int(episode_wind_command_attempts),
            'low_signal_command_attempts': int(
                episode_low_signal_command_attempts
            ),
            'obstacle_collision_rate_per_operational_step': float(
                episode_obstacle_collisions
                / max(1, sum(episode_operational_steps))
            ),
            'agent_collision_rate_per_operational_step': float(
                episode_agent_collisions
                / max(1, sum(episode_operational_steps))
            ),
            'mean_valid_actions': float(np.mean(episode_valid_action_counts)),
            'minimum_valid_actions': int(min(episode_valid_action_counts)),
            'wind_entries_by_agent': episode_wind_entries,
            'wind_exposure_steps_by_agent': episode_wind_exposure_steps,
            'wind_exits_by_agent': episode_wind_exits,
            'wind_failures_by_agent': episode_wind_failures,
            'low_signal_entries_by_agent': episode_low_signal_entries,
            'low_signal_exposure_steps_by_agent': (
                episode_low_signal_exposure_steps
            ),
            'low_signal_exits_by_agent': episode_low_signal_exits,
            'low_signal_failures_by_agent': episode_low_signal_failures,
            'wind_exposure_rate': float(
                sum(episode_wind_exposure_steps)
                / max(1, sum(episode_operational_steps))
            ),
            'wind_failure_rate': float(
                sum(episode_wind_failures)
                / max(1, episode_wind_command_attempts)
            ),
            'low_signal_exposure_rate': float(
                sum(episode_low_signal_exposure_steps)
                / max(1, sum(episode_operational_steps))
            ),
            'low_signal_failure_rate': float(
                sum(episode_low_signal_failures)
                / max(1, episode_low_signal_command_attempts)
            ),
            'wind_avoidance_opportunities': int(
                episode_wind_avoidance_opportunities
            ),
            'wind_hazard_selections': int(episode_wind_hazard_selections),
            'wind_dominated_hazard_selections': int(
                episode_wind_dominated_hazard_selections
            ),
            'wind_shortcut_hazard_selections': int(
                episode_wind_shortcut_hazard_selections
            ),
            'wind_avoidance_rate': float(
                1.0 - episode_wind_hazard_selections
                / max(1, episode_wind_avoidance_opportunities)
            ),
            'wind_dominated_avoidance_rate': float(
                1.0 - episode_wind_dominated_hazard_selections
                / max(1, episode_wind_avoidance_opportunities)
            ),
            'wind_rational_entry_fraction': float(
                episode_wind_shortcut_hazard_selections
                / max(1, episode_wind_hazard_selections)
            ),
            'low_signal_avoidance_opportunities': int(
                episode_low_signal_avoidance_opportunities
            ),
            'low_signal_hazard_selections': int(
                episode_low_signal_hazard_selections
            ),
            'low_signal_dominated_hazard_selections': int(
                episode_low_signal_dominated_hazard_selections
            ),
            'low_signal_shortcut_hazard_selections': int(
                episode_low_signal_shortcut_hazard_selections
            ),
            'low_signal_avoidance_rate': float(
                1.0 - episode_low_signal_hazard_selections
                / max(1, episode_low_signal_avoidance_opportunities)
            ),
            'low_signal_dominated_avoidance_rate': float(
                1.0 - episode_low_signal_dominated_hazard_selections
                / max(1, episode_low_signal_avoidance_opportunities)
            ),
            'low_signal_rational_entry_fraction': float(
                episode_low_signal_shortcut_hazard_selections
                / max(1, episode_low_signal_hazard_selections)
            ),
            'wind_entry_progress_cells': float(
                episode_wind_entry_progress_cells
            ),
            'low_signal_entry_progress_cells': float(
                episode_low_signal_entry_progress_cells
            ),
            'wind_progress_cells_per_entry': float(
                episode_wind_entry_progress_cells
                / max(1, sum(episode_wind_entries))
            ),
            'low_signal_progress_cells_per_entry': float(
                episode_low_signal_entry_progress_cells
                / max(1, sum(episode_low_signal_entries))
            ),
            'wind_zone_refreshes': int(episode_wind_zone_refreshes),
            'low_signal_zone_refreshes': int(
                episode_low_signal_zone_refreshes
            ),
            'wind_refresh_onsets_by_agent': (
                episode_wind_refresh_onsets.tolist()
            ),
            'low_signal_refresh_onsets_by_agent': (
                episode_low_signal_refresh_onsets.tolist()
            ),
            'phase_steps': episode_phase_steps,
            'landing_progress_actions_available_by_agent': (
                episode_landing_progress_available.tolist()
            ),
            'landing_distance_reduced_by_agent': (
                episode_landing_distance_reduced.tolist()
            ),
            'landing_distance_increased_by_agent': (
                episode_landing_distance_increased.tolist()
            ),
            'landing_distance_unchanged_by_agent': (
                episode_landing_distance_unchanged.tolist()
            ),
            'landing_hover_with_progress_available_by_agent': (
                episode_landing_hover_with_progress.tolist()
            ),
            'first_delivery_step': env.first_delivery_step,
            'last_delivery_step': env.last_delivery_step,
            'all_patients_resolved_step': env.all_patients_resolved_step,
            'irrecoverable_step': env.irrecoverable_step,
            'agent_path_lengths': env.agent_path_lengths,
            'agent_unique_cells': [
                len(positions) for positions in env.agent_unique_positions
            ],
            'patient_spawn_steps': env.patient_spawn_steps,
            'patient_resolution_steps': env.patient_resolution_steps,
            'patient_initial_timers': env.patient_initial_timers,
            'patient_time_to_resolution_ratio': [
                (
                    (env.patient_resolution_steps[patient_index]
                     - env.patient_spawn_steps[patient_index])
                    / max(1, env.patient_initial_timers[patient_index])
                    if env.patient_spawn_steps[patient_index] >= 0
                    and env.patient_resolution_steps[patient_index] >= 0
                    else -1.0
                )
                for patient_index in range(MAX_PATIENTS)
            ],
            'patient_delivery_agents': env.patient_delivery_agents,
            'initial_patient_weights': env.initial_patient_weights,
            'final_patient_weights': env.patient_weights,
            'patient_survival_probabilities': (
                env.patient_survival_probabilities
            ),
            'patient_decay_rates': env.patient_decay_rates,
            'patient_survival_offsets': env.patient_survival_offsets,
            'patient_serious_thresholds': env.patient_serious_thresholds,
            'patient_critical_thresholds': env.patient_critical_thresholds,
            'wind_rectangles': [list(value) for value in env.wind_rectangles],
            'low_signal_rectangles': [
                list(value) for value in env.low_signal_rectangles
            ],
            'hazard_route_challenges': [
                dict(value) for value in env.hazard_route_challenges
            ],
            'triage_service_state': env.triage_service_state(),
            'patient_time_to_resolution': [
                (
                    env.patient_resolution_steps[patient_index]
                    - env.patient_spawn_steps[patient_index]
                    if env.patient_spawn_steps[patient_index] >= 0
                    and env.patient_resolution_steps[patient_index] >= 0
                    else -1
                )
                for patient_index in range(MAX_PATIENTS)
            ],
            'patient_events': episode_patient_events,
            'landing_events': episode_landing_events,
            'landing_zone_arrival_events': (
                episode_landing_zone_arrival_events
            ),
            'landing_zone_departure_events': (
                episode_landing_zone_departure_events
            ),
            'landing_only_action_states_by_agent': (
                episode_landing_only_action_states.tolist()
            ),
            'forced_terminal_landing_actions_by_agent': (
                episode_forced_terminal_landing_actions.tolist()
            ),
            'landing_time_from_zone_arrival_by_agent': (
                episode_landing_time_from_zone_arrival
            ),
            'battery_depletion_events': episode_battery_depletion_events,
            'dead_landing_events': episode_dead_landing_events,
            'death_penalty_applications_by_agent': (
                episode_death_penalty_applications.tolist()
            ),
            'death_reminder_penalty_applications_by_agent': (
                episode_death_reminder_penalty_applications.tolist()
            ),
            'battery_drain_by_agent': episode_battery_drain.tolist(),
            'wind_battery_drain_by_agent': (
                episode_wind_battery_drain.tolist()
            ),
            'landing_standby_steps_by_agent': (
                episode_landing_standby_steps.tolist()
            ),
            'energy_return_mode_steps_by_agent': (
                episode_energy_return_mode_steps.tolist()
            ),
            'energy_return_progress_steps_by_agent': (
                episode_energy_return_progress_steps.tolist()
            ),
            'energy_return_regress_steps_by_agent': (
                episode_energy_return_regress_steps.tolist()
            ),
            'energy_return_activations_by_agent': (
                episode_energy_return_activations.tolist()
            ),
            'energy_margin_delta_by_agent': (
                episode_energy_margin_delta.tolist()
            ),
            'reserve_violation_steps_by_agent': (
                episode_reserve_violation_steps.tolist()
            ),
            'minimum_safe_return_margin_by_agent': [
                float(value) if math.isfinite(value) else 0.0
                for value in episode_minimum_safe_return_margin
            ],
            'total_battery_drain': float(episode_battery_drain.sum()),
            'total_wind_battery_drain': float(
                episode_wind_battery_drain.sum()
            ),
            'wind_energy_fraction': float(
                episode_wind_battery_drain.sum()
                / max(1e-8, episode_battery_drain.sum())
            ),
            'battery_units_per_delivery': float(
                episode_battery_drain.sum()
                / max(1, patients_delivered_count)
            ),
            'weighted_deliveries_per_battery_unit': float(
                triage_data['weighted_delivered']
                / max(1e-8, episode_battery_drain.sum())
            ),
            'energy_return_mode_fraction': float(
                episode_energy_return_mode_steps.sum()
                / max(1, sum(episode_operational_steps))
            ),
            'energy_return_progress_rate': float(
                episode_energy_return_progress_steps.sum()
                / max(1, episode_energy_return_mode_steps.sum())
            ),
            'energy_return_regress_rate': float(
                episode_energy_return_regress_steps.sum()
                / max(1, episode_energy_return_mode_steps.sum())
            ),
            'energy_return_success_rate': float(
                sum(
                    episode_energy_return_activations[agent_index] > 0
                    and env.landed[agent_index]
                    for agent_index in range(NUM_AGENTS)
                ) / max(
                    1,
                    sum(episode_energy_return_activations > 0),
                )
            ),
            'mean_landing_battery': float(np.mean([
                env.batteries[agent_index]
                for agent_index in range(NUM_AGENTS)
                if env.landed[agent_index]
            ])) if any(env.landed) else 0.0,
            'minimum_landing_battery': float(min([
                env.batteries[agent_index]
                for agent_index in range(NUM_AGENTS)
                if env.landed[agent_index]
            ])) if any(env.landed) else 0.0,
            'reserve_violation_rate': float(
                episode_reserve_violation_steps.sum()
                / max(1, sum(episode_operational_steps))
            ),
            'death_positive_shaping_prevented': episode_death_shaping_guards,
            'potential_delta_mean': float(np.mean(episode_potential_deltas)),
            'potential_delta_min': float(np.min(episode_potential_deltas)),
            'potential_delta_max': float(np.max(episode_potential_deltas)),
            'positive_potential_steps': int(sum(
                delta > 0.0 for delta in episode_potential_deltas
            )),
            'negative_potential_steps': int(sum(
                delta < 0.0 for delta in episode_potential_deltas
            )),
            'raw_potential_change_mean': float(np.mean(
                episode_raw_potential_changes
            )),
            'raw_potential_change_min': float(np.min(
                episode_raw_potential_changes
            )),
            'raw_potential_change_max': float(np.max(
                episode_raw_potential_changes
            )),
            'raw_progress_steps': int(sum(
                delta > 1e-8 for delta in episode_raw_potential_changes
            )),
            'final_potential_components': env.fleet_potential_components(),
            'final_batteries': [float(battery) for battery in env.batteries],
            'final_landed': [bool(value) for value in env.landed],
            'final_battery_depleted': [
                bool(value) for value in env.battery_depleted
            ],
            'final_drone_died': [
                bool(value) for value in env.drone_died
            ],
            'global_step': global_step,
            'learner_steps': ctde_agent.learner_steps,
            'gpu_memory_allocated_mb': (
                float(torch.cuda.memory_allocated(device) / (1024.0 ** 2))
                if device.type == 'cuda' else 0.0
            ),
            'gpu_memory_reserved_mb': (
                float(torch.cuda.memory_reserved(device) / (1024.0 ** 2))
                if device.type == 'cuda' else 0.0
            ),
            'gpu_peak_memory_allocated_mb': (
                float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                if device.type == 'cuda' else 0.0
            ),
        }

        data.log_episode(
            episode                  = episode,
            total_reward             = total_reward,
            success                  = success,
            agent_delivered          = episode_agent_delivered,
            patients_delivered_count = patients_delivered_count,
            patients_died_count      = patients_died_count,
            patients_spawned_count   = patients_spawned_count,
            landed                   = env.landed,
            steps                    = steps,
            collisions_obs           = episode_obstacle_collisions,
            collisions_ag            = episode_agent_collisions,
            wind_entries             = episode_wind_entries,
            low_signal_entries       = episode_low_signal_entries,
            epsilon                  = epsilon,
            batteries                = env.batteries,
            triage_data              = triage_data,
            complexity_data          = complexity_data,
            learning_data            = learning_data,
            reward_component_totals  = episode_reward_components,
            episode_diagnostics      = episode_diagnostics,
            episode_mode             = env.episode_mode,
            curriculum_max_distance  = env.curriculum_max_distance,
            curriculum_max_landing_distance = (
                env.curriculum_max_landing_distance
            ),
            curriculum_initial_distances = env.curriculum_initial_distances,
            curriculum_success       = curriculum_success,
            curriculum_start_step    = env.curriculum_start_step,
        )
        append_metrics_journal(learning_data)

        print(
            f"Ep {episode+1:>5} | Reward: {total_reward:>8.2f} | "
            f"Mode: {env.episode_mode:>18} | "
            f"ε: {epsilon:.3f} | Landed: {env.landed} | "
            f"Spawned: {patients_spawned_count}/{MAX_PATIENTS} | "
            f"Delivered: {patients_delivered_count}/{patients_spawned_count} | "
            f"Died: {patients_died_count}/{patients_spawned_count} | "
            f"Steps: {steps} | "
            f"End: {env.termination_reason} | "
            f"Loss/Qtot: {learning_data['loss']:.4f}/{learning_data['q_total']:.2f} | "
            f"Wind: {episode_wind_entries} | LS: {episode_low_signal_entries} | "
            f"Collisions(obs/ag): {episode_obstacle_collisions}/{episode_agent_collisions}"
        )

        completed_episodes = episode + 1
        if (evaluation_every > 0
                and (completed_episodes % evaluation_every == 0
                     or completed_episodes == episodes)):
            evaluated_stage = curriculum.current_stage
            evaluation_data = evaluate_policy(
                ctde_agent,
                max_steps=max_steps,
                seed=seed + 100000,
                num_episodes=evaluation_episodes,
                curriculum_stage=evaluated_stage,
            )
            if evaluated_stage < len(CURRICULUM_STAGES) - 1:
                evaluation_data['full_mission_evaluation'] = evaluate_policy(
                    ctde_agent,
                    max_steps=max_steps,
                    seed=seed + 200000,
                    num_episodes=evaluation_episodes,
                    curriculum_stage=len(CURRICULUM_STAGES) - 1,
                )
            gate_record = curriculum.record_evaluation(
                evaluation_data, completed_episodes
            )
            epsilon = training_epsilon_at_step(
                global_step, curriculum.current_stage_episodes
            )
            evaluation_data['curriculum_gate'] = gate_record
            evaluation_data['training_episode'] = completed_episodes
            evaluation_data['global_step'] = global_step
            previous_evaluation = (
                data.evaluation_history[-1]
                if data.evaluation_history else None
            )
            data.evaluation_history.append(evaluation_data)
            evaluated_patient_count = CURRICULUM_STAGES[
                evaluated_stage
            ]['max_patients']
            print(
                f"  Greedy Eval S{evaluated_stage} | Delivered: "
                f"{evaluation_data['mean_delivered']:.2f}/"
                f"{evaluated_patient_count} | "
                f"Died: {evaluation_data['mean_died']:.2f} | "
                f"Triage: {evaluation_data['mean_triage_efficiency']:.3f} | "
                f"Priority Fairness: "
                f"{evaluation_data['mean_priority_fairness_attainment']:.3f} | "
                f"Ordering(rate/response/combined): "
                f"{evaluation_data['mean_triage_delivery_rate_ordering_score']:.3f}/"
                f"{evaluation_data['mean_triage_response_time_ordering_score']:.3f}/"
                f"{evaluation_data['mean_triage_delivery_ordering_score']:.3f} | "
                f"Response W3/W1: "
                f"{evaluation_data['mean_response_time_w3']:.1f}/"
                f"{evaluation_data['mean_response_time_w1']:.1f} | "
                f"Hazard Avoid(w/ls): "
                f"{evaluation_data['aggregate_wind_avoidance_rate']:.3f}/"
                f"{evaluation_data['aggregate_low_signal_avoidance_rate']:.3f} | "
                f"Rational Entry(w/ls): "
                f"{evaluation_data['aggregate_wind_rational_entry_fraction']:.3f}/"
                f"{evaluation_data['aggregate_low_signal_rational_entry_fraction']:.3f} | "
                f"Landed: {evaluation_data['mean_landed']:.2f}/{NUM_AGENTS} | "
                f"Energy Free/Progress: "
                f"{evaluation_data['battery_depletion_free_rate']:.3f}/"
                f"{evaluation_data['mean_energy_return_progress_rate']:.3f} | "
                f"Success: {100.0 * evaluation_data['success_rate']:.1f}% | "
                f"Collisions(obs/ag): "
                f"{evaluation_data['mean_obstacle_collisions']:.2f}/"
                f"{evaluation_data['mean_agent_collisions']:.2f}"
            )
            print(
                f"  Curriculum Gate | delivery "
                f"{gate_record['delivery_rate']:.3f}/"
                f"{gate_record['delivery_gate']:.3f}, triage "
                f"{gate_record['triage_rate']:.3f}/"
                f"{gate_record['triage_gate']:.3f}, return "
                f"{gate_record['landing_rate']:.3f}/"
                f"{gate_record['landing_gate']:.3f}, response "
                f"{gate_record['response_ordering']:.3f}/"
                f"{gate_record['response_ordering_gate']:.3f}, energy-free "
                f"{gate_record['battery_depletion_free_rate']:.3f}/"
                f"{gate_record['battery_depletion_free_gate']:.3f}, passes "
                f"{gate_record['consecutive_passes']}/"
                f"{CURRICULUM_REQUIRED_PASSES}, promoted="
                f"{gate_record['promoted']}"
            )
            if (previous_evaluation is not None
                    and previous_evaluation.get('curriculum_stage')
                    == evaluation_data.get('curriculum_stage')):
                print(
                    f"  Eval Change | Delivered: "
                    f"{evaluation_data['mean_delivered'] - previous_evaluation['mean_delivered']:+.2f} | "
                    f"Triage: "
                    f"{evaluation_data['mean_triage_efficiency'] - previous_evaluation['mean_triage_efficiency']:+.3f} | "
                    f"Agent Collisions: "
                    f"{evaluation_data['mean_agent_collisions'] - previous_evaluation['mean_agent_collisions']:+.2f}"
                )
            if (curriculum.current_stage_episodes >=
                    CURRICULUM_STAGES[curriculum.current_stage][
                        'maximum_episodes'
                    ] and not gate_record['passed']):
                print(
                    "  CONVERGENCE WARNING: the current curriculum stage has "
                    "exceeded its expected episode budget without passing "
                    "the competence gate. Inspect evaluation_history.",
                    flush=True
                )
        if (completed_episodes % checkpoint_every == 0
                or completed_episodes == episodes or stop_requested):
            save_training_data()
            save_checkpoint(completed_episodes, epsilon, global_step)
        if stop_requested:
            print("Graceful stop requested; finalizing saved results.", flush=True)
            break

    pygame.quit()

    
    print("\nFINAL STATISTICS")
    print("="*60)
    total_ep      = len(data.episodes)
    full_mission_indices = [
        index for index, mode in enumerate(data.episode_modes)
        if mode == "full_mission"
    ]
    full_mission_successes = [
        data.success_rate[index] for index in full_mission_indices
    ]
    final_full_mission_successes = full_mission_successes[-100:]
    overall_succ = (
        100.0 * sum(full_mission_successes) / len(full_mission_successes)
        if full_mission_successes else 0.0
    )
    final_succ = (
        100.0 * sum(final_full_mission_successes)
        / len(final_full_mission_successes)
        if final_full_mission_successes else 0.0
    )
    avg_rew_all   = np.mean(data.total_rewards)
    avg_rew_final = np.mean(data.total_rewards[-100:])
    avg_patients = (
        np.mean([
            data.patients_delivered_counts[index]
            for index in full_mission_indices
        ]) if full_mission_indices else 0.0
    )
    avg_died = (
        np.mean([
            data.patients_died_counts[index]
            for index in full_mission_indices
        ]) if full_mission_indices else 0.0
    )

    
    
    total_training_seconds = time.perf_counter() - training_start
    if profile_memory:
        python_current_bytes, python_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    else:
        python_current_bytes, python_peak_bytes = 0, 0
    data.complexity_summary = {
        'device': str(device),
        'total_training_time_seconds': float(total_training_seconds),
        'training_time_per_episode_seconds': float(total_training_seconds / total_ep),
        'average_inference_latency_ms': float(np.mean(data.inference_latency_ms)),
        'p95_inference_latency_ms': float(np.percentile(data.inference_latency_ms, 95)),
        'average_environment_step_latency_ms': float(np.mean(data.environment_step_latency_ms)),
        'average_training_update_latency_ms': float(np.mean(data.training_update_latency_ms)),
        'average_total_decision_latency_ms': float(np.mean(data.total_decision_latency_ms)),
        'peak_process_rss_mb': float(max(data.process_rss_mb)),
        'peak_python_allocated_mb': float(python_peak_bytes / (1024.0 ** 2)),
        'policy_parameter_count': int(model_parameters),
        'policy_tensor_size_mb': float(model_size_mb),
        'replay_allocated_mb': float(ctde_agent.joint_buffer.allocated_mb()),
        'replay_final_size': int(len(ctde_agent.joint_buffer)),
        'learner_steps': int(ctde_agent.learner_steps),
        'environment_steps': int(global_step),
        'train_every_steps': int(TRAIN_EVERY_STEPS),
        'updates_per_train': int(UPDATES_PER_TRAIN),
        'replay_samples_per_environment_step': float(
            config.BATCH_SIZE * UPDATES_PER_TRAIN / TRAIN_EVERY_STEPS
        ),
        'full_mission_episode_count': int(len(full_mission_indices)),
        'landing_curriculum_episode_count': int(
            total_ep - len(full_mission_indices)
        ),
        'mixed_precision': bool(ctde_agent.use_mixed_precision),
        'fused_optimizer': bool(ctde_agent.uses_fused_optimizer),
        'tensor_core_math': bool(tensor_core_math),
        'evaluation_every': int(evaluation_every),
        'evaluation_episodes': int(evaluation_episodes),
        'evaluation_checkpoints': int(len(data.evaluation_history)),
        'python_memory_profiling_enabled': bool(profile_memory),
    }
    data.run_configuration['finished_at'] = datetime.now().isoformat()
    data.run_configuration['stopped_by_signal'] = bool(stop_requested)
    data.run_configuration['environment_steps_completed'] = int(global_step)
    data.run_configuration['learner_steps_completed'] = int(
        ctde_agent.learner_steps
    )

    print(f"Total Episodes:                {total_ep}")
    print(f"Full-Mission/Curriculum Eps:   "
          f"{len(full_mission_indices)}/{total_ep - len(full_mission_indices)}")
    print(f"Overall Mission Success Rate:  {overall_succ:.2f}%")
    print(f"Final 100 Mission Success:     {final_succ:.2f}%")
    print(f"Average Reward (All):          {avg_rew_all:.2f}")
    print(f"Average Reward (Final 100):    {avg_rew_final:.2f}")
    print(f"Avg Patients Delivered/Ep:     {avg_patients:.2f}")
    print(f"Avg Patients Died/Ep:          {avg_died:.2f}")
    total_wind_entries = sum(
        sum(getattr(data, f'wind_entries_agent{agent_index}'))
        for agent_index in range(NUM_AGENTS)
    )
    total_low_signal_entries = sum(
        sum(getattr(data, f'low_signal_entries_agent{agent_index}'))
        for agent_index in range(NUM_AGENTS)
    )
    print(f"Total Wind Entries:            {total_wind_entries}")
    print(f"Total Low Signal Entries:      {total_low_signal_entries}")
    print(f"Total Collisions (obs/ag):     {sum(data.collisions_obstacles)}/{sum(data.collisions_agents)}")
    print("-"*60)
    print(f"COMPUTATIONAL FEASIBILITY (joint {NUM_AGENTS}-agent decision)")
    print(f"Total Training Time:           {total_training_seconds:.2f} s")
    print(f"Training Time/Episode:         {total_training_seconds/total_ep:.4f} s")
    print(f"Average Inference Latency:     {np.mean(data.inference_latency_ms):.4f} ms")
    print(f"P95 Inference Latency:         {np.percentile(data.inference_latency_ms, 95):.4f} ms")
    print(f"Environment Step Overhead:     {np.mean(data.environment_step_latency_ms):.4f} ms")
    print(f"Training Update Overhead:      {np.mean(data.training_update_latency_ms):.4f} ms")
    print(f"Online Decision Overhead:      {np.mean(data.total_decision_latency_ms):.4f} ms")
    print(f"Peak Process Memory (RSS):     {max(data.process_rss_mb):.2f} MiB")
    print(f"Peak Python Allocations:       {python_peak_bytes/(1024.0**2):.2f} MiB")
    print(f"Policy Parameters:             {model_parameters:,}")
    print(f"Policy Tensor Size:            {model_size_mb:.3f} MiB")
    print(f"Replay Allocation:             {ctde_agent.joint_buffer.allocated_mb():.2f} MiB")
    print("="*60)

    
    
    save_training_data()

    model_path = output_dir_path / "ctde_agent_marl_FGCS.pth"
    temporary_model_path = model_path.with_suffix(".pth.tmp")
  
    torch.save({
        'model_version': MODEL_VERSION,
        'policy_state_dict': ctde_agent.policy_net.state_dict(),
        'mixer_state_dict': ctde_agent.mixer.state_dict(),
        'target_state_dict': ctde_agent.target_net.state_dict(),
        'target_mixer_state_dict': ctde_agent.target_mixer.state_dict(),
        'optimizer_state_dict': ctde_agent.optimizer.state_dict(),
        'global_step': global_step,
        'learner_steps': ctde_agent.learner_steps,
        'num_agents': NUM_AGENTS,
        'grid_size': GRID_SIZE,
        'max_patients': MAX_PATIENTS,
        'action_dim': action_dim,
        'action_names': ACTION_NAMES,
        'drone_state_dim': DRONE_STATE_DIM,
        'patient_state_dim': PATIENT_STATE_DIM,
        'local_grid_radius': LOCAL_GRID_RADIUS,
        'local_grid_size': LOCAL_GRID_SIZE,
        'gamma': GAMMA,
        'n_step': N_STEP,
        'battery_units': 'percentage_points',
        'maximum_battery': MAX_BATTERY,
        'battery_drain_per_step': BATTERY_DRAIN_PER_STEP,
        'battery_drain_in_wind': BATTERY_DRAIN_IN_WIND,
        'battery_drain_at_landing_zone': BATTERY_DRAIN_AT_LANDING_ZONE,
        'clean_endurance_steps': (
            MAX_BATTERY / BATTERY_DRAIN_PER_STEP
        ),
        'post_depletion_reminder_steps': POST_DEPLETION_REMINDER_STEPS,
        'post_depletion_reminder_penalty': (
            POST_DEPLETION_REMINDER_PENALTY
        ),
        'dead_landing_penalty': DEAD_LANDING_PENALTY,
        'episode_continues_after_drone_death': True,
        'pre_resolution_energy_return_landing': True,
        'per_drone_died_observation': True,
        'low_battery_threshold': LOW_BATTERY_THRESHOLD,
        'safe_return_battery_buffer': SAFE_RETURN_BATTERY_BUFFER,
        'energy_return_trigger_margin': ENERGY_RETURN_TRIGGER_MARGIN,
        'return_energy_risk_multiplier': RETURN_ENERGY_RISK_MULTIPLIER,
        'wind_signal_expected_cost_return_map': True,
        'single_return_safety_reserve': True,
        'route_intercepting_hazards': True,
        'dense_priority_service_debt_reward': True,
        'priority_service_potential_scale': (
            PRIORITY_SERVICE_POTENTIAL_SCALE
        ),
        'counterfactual_collision_selection_penalties': True,
        'curriculum_epsilon_reset': CURRICULUM_EPSILON_RESET,
        'curriculum_epsilon_floor': CURRICULUM_EPSILON_FLOOR,
        'curriculum_epsilon_decay_episodes': (
            CURRICULUM_EPSILON_DECAY_EPISODES
        ),
        'energy_usage_penalty_per_unit': ENERGY_USAGE_PENALTY_PER_UNIT,
        'safe_return_reserve_penalty': SAFE_RETURN_RESERVE_PENALTY,
        'energy_margin_shaping_factor': ENERGY_MARGIN_SHAPING_FACTOR,
        'response_wait_penalty_per_patient': (
            RESPONSE_WAIT_PENALTY_PER_PATIENT
        ),
        'response_time_delivery_reward': RESPONSE_TIME_DELIVERY_REWARD,
        'energy_standby_hover_penalty': ENERGY_STANDBY_HOVER_PENALTY,
        'entity_embed_dim': ENTITY_EMBED_DIM,
        'attention_heads': ATTENTION_HEADS,
        'set_attention_blocks': SET_ATTENTION_BLOCKS,
        'mixer_embed_dim': MIXER_EMBED_DIM,
        'agent_id_embed_dim': AGENT_ID_EMBED_DIM,
        'central_grid_embed_dim': CENTRAL_GRID_EMBED_DIM,
        'agent_mix_context_dim': AGENT_MIX_CONTEXT_DIM,
        'mission_state_dim': MISSION_STATE_DIM,
        'batch_size': config.BATCH_SIZE,
        'train_every_steps': TRAIN_EVERY_STEPS,
        'updates_per_train': UPDATES_PER_TRAIN,
        'mixed_precision': ctde_agent.use_mixed_precision,
        'fused_optimizer': ctde_agent.uses_fused_optimizer,
        'tensor_core_math': tensor_core_math,
        'td_reward_scale': TD_REWARD_SCALE,
        'local_td_loss_weight': LOCAL_TD_LOSS_WEIGHT,
        'per_alpha': PER_ALPHA,
        'per_priority_max': PER_PRIORITY_MAX,
        'replay_uniform_fraction': REPLAY_UNIFORM_FRACTION,
        'replay_rescue_fraction': REPLAY_RESCUE_FRACTION,
        'replay_landing_fraction': REPLAY_LANDING_FRACTION,
        'mixer_min_raw_weight': MIXER_MIN_RAW_WEIGHT,
        'epsilon_is_per_agent': True,
        'safe_patient_spawn_deadline': True,
        'boundary_invalid_action_masking': False,
        'obstacle_action_masking': False,
        'occupied_cell_action_masking': False,
        'learned_obstacle_and_agent_avoidance': True,
        'action_conditioned_entity_attention': True,
        'phase_specific_dueling_heads': True,
        'fp32_action_value_heads': True,
        'phase_balanced_replay': True,
        'stage_and_phase_balanced_replay': True,
        'obstacle_aware_landing_distance': True,
        'constrained_energy_budget': True,
        'obstacle_aware_energy_return_reserve': True,
        'pre_resolution_energy_return_shaping': True,
        'candidate_rescue_energy_feasibility': True,
        'low_power_landing_zone_standby': True,
        'connected_random_mission_layout': True,
        'competence_gated_full_curriculum': True,
        'hard_stage_budget_curriculum_promotion': (
            CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM
        ),
        'guaranteed_final_stage_exposure': True,
        'curriculum_stages': CURRICULUM_STAGES,
        'curriculum_state': curriculum.state_dict(),
        'pending_only_local_patient_attention': True,
        'explicit_hover_action': True,
        'terminal_land_only_action_masking': True,
        'energy_return_land_only_action_masking': True,
        'post_death_motion_allowed': False,
        'fleet_death_immediate_termination': False,
        'landing_zone_relative_direction_features': True,
        'irrecoverable_failure_termination': False,
        'post_resolution_landing_phase': True,
        'landing_after_patient_deaths': True,
        'reward_derived_local_td_credit': True,
        'agent_attributed_navigation_potential': True,
        'priority_neutral_unique_coverage_shaping': True,
        'individual_logistic_survival_dynamics': True,
        'expanded_decentralized_hazard_observation': True,
        'directional_hazard_corridor_features': True,
        'decision_aware_hazard_routing_reward': True,
        'triage_response_time_tie_breaking': True,
        'patient_response_age_observation': True,
        'priority_weighted_response_reward': True,
        'progressive_hazard_penalty_curriculum': True,
        'stage_specific_scarcity_curriculum': True,
        'wind_zone_refresh_interval_steps': WIND_APPEAR_INTERVAL,
        'low_signal_zone_refresh_interval_steps': (
            LOW_SIGNAL_APPEAR_INTERVAL
        ),
        'wind_penalty': WIND_PENALTY,
        'low_signal_penalty': LOW_SIGNAL_PENALTY,
        'wind_entry_penalty': WIND_ENTRY_PENALTY,
        'low_signal_entry_penalty': LOW_SIGNAL_ENTRY_PENALTY,
        'wind_dominated_selection_penalty': (
            WIND_DOMINATED_SELECTION_PENALTY
        ),
        'wind_shortcut_selection_penalty': (
            WIND_SHORTCUT_SELECTION_PENALTY
        ),
        'low_signal_dominated_selection_penalty': (
            LOW_SIGNAL_DOMINATED_SELECTION_PENALTY
        ),
        'low_signal_shortcut_selection_penalty': (
            LOW_SIGNAL_SHORTCUT_SELECTION_PENALTY
        ),
        'triage_class_delivery_targets': TRIAGE_CLASS_DELIVERY_TARGETS,
        'priority_fairness_outcome_reward': FAIRNESS_OUTCOME_REWARD,
        'triage_ordering_outcome_reward': (
            TRIAGE_ORDERING_OUTCOME_REWARD
        ),
        'triage_response_outcome_reward': TRIAGE_RESPONSE_OUTCOME_REWARD,
        'hazard_rectangles_may_overlap_obstacles': True,
        'supervised_targets_or_demonstrations': False,
        'evaluation_every': evaluation_every,
        'evaluation_episodes': evaluation_episodes,
    }, temporary_model_path)
    temporary_model_path.replace(model_path)
    print(f"\nCEDA-QMIX model saved: {model_path}")
    print("="*60 + "\n")
