"""Greedy (epsilon-zero) policy evaluation."""
import math
import numpy as np
import random

from .config import (
    ACTION_DIM,
    ACTION_NAMES,
    CURRICULUM_STAGES,
    DEFAULT_LANDING_GRACE_STEPS,
    EVALUATION_TRACE_EPISODES,
    EVALUATION_TRACE_MAX_RECORDS,
    GRID_SIZE,
    MAX_PATIENTS,
    MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE,
    NUM_AGENTS,
    REWARD_COMPONENT_NAMES,
)
from .environment import Environment


def evaluate_policy(ctde_agent, max_steps, seed, num_episodes,
                    curriculum_stage=None):

    if num_episodes < 1:
        raise ValueError("num_episodes must be positive")

    python_random_state = random.getstate()
    numpy_random_state = np.random.get_state()
    was_training = ctde_agent.policy_net.training
    try:
        random.seed(seed)
        np.random.seed(seed)
        ctde_agent.policy_net.eval()
        rewards, delivered, died, landed, successes = [], [], [], [], []
        triage_efficiencies = []
        lower_triage_floors = []
        acuity_priority_scores = []
        delivery_jain_scores = []
        priority_fairness_scores = []
        triage_ordering_scores = []
        triage_rate_ordering_scores = []
        triage_response_ordering_scores = []
        class_response_ratios = {weight: [] for weight in (1, 2, 3)}
        class_response_times = {weight: [] for weight in (1, 2, 3)}
        w3_before_w1_response_fractions = []
        obstacle_collisions, agent_collisions, episode_lengths = [], [], []
        per_episode = []
        diagnostic_traces = []
        patient_attention_entropy = []
        patient_attention_max = []
        patient_attention_mass_by_weight = {
            weight: [] for weight in (1, 2, 3)
        }
        patient_attention_enrichment_by_weight = {
            weight: [] for weight in (1, 2, 3)
        }
        patient_attention_weighted_response_age = []
        drone_attention_entropy = []
        drone_attention_max = []
        action_query_similarity = []
        exact_q_tie_fractions = []
        q_action_gaps_by_phase = {'rescue': [], 'landing': []}

        for evaluation_index in range(num_episodes):
            
            
            
            evaluation_env = Environment(
                fixed_layout=False,
                episode_max_steps=max_steps
            )
            state = evaluation_env.reset(curriculum_stage=curriculum_stage)
            total_reward = 0.0
            collisions_obstacles = 0
            collisions_agents = 0
            steps = 0
            action_counts = np.zeros((NUM_AGENTS, ACTION_DIM), dtype=np.int64)
            collision_pair_matrix = np.zeros(
                (NUM_AGENTS, NUM_AGENTS), dtype=np.int64
            )
            collisions_by_agent = np.zeros(NUM_AGENTS, dtype=np.int64)
            obstacle_collisions_by_agent = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            obstacle_opportunities = np.zeros(NUM_AGENTS, dtype=np.int64)
            obstacle_actions_selected = np.zeros(NUM_AGENTS, dtype=np.int64)
            dominated_obstacle_selections = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            dominated_agent_conflict_selections = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            obstacle_recovery_action_counts = np.zeros(
                (NUM_AGENTS, ACTION_DIM), dtype=np.int64
            )
            previous_obstacle_flags = np.zeros(NUM_AGENTS, dtype=np.int64)
            obstacle_collision_events = []
            deliveries_by_agent = np.zeros(NUM_AGENTS, dtype=np.int64)
            local_reward_totals = np.zeros(NUM_AGENTS, dtype=np.float64)
            local_potential_reward_totals = np.zeros(
                NUM_AGENTS, dtype=np.float64
            )
            low_signal_failures = np.zeros(NUM_AGENTS, dtype=np.int64)
            wind_entries = np.zeros(NUM_AGENTS, dtype=np.int64)
            wind_exposure_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
            wind_exits = np.zeros(NUM_AGENTS, dtype=np.int64)
            wind_failures = np.zeros(NUM_AGENTS, dtype=np.int64)
            low_signal_entries = np.zeros(NUM_AGENTS, dtype=np.int64)
            low_signal_exposure_steps = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            low_signal_exits = np.zeros(NUM_AGENTS, dtype=np.int64)
            movement_actions = 0
            wind_command_attempts = 0
            low_signal_command_attempts = 0
            wind_avoidance_opportunities = 0
            wind_hazard_selections = 0
            wind_dominated_hazard_selections = 0
            wind_shortcut_hazard_selections = 0
            low_signal_avoidance_opportunities = 0
            low_signal_hazard_selections = 0
            low_signal_dominated_hazard_selections = 0
            low_signal_shortcut_hazard_selections = 0
            wind_entry_progress_cells = 0.0
            low_signal_entry_progress_cells = 0.0
            wind_zone_refreshes = 0
            low_signal_zone_refreshes = 0
            wind_refresh_onsets = np.zeros(NUM_AGENTS, dtype=np.int64)
            low_signal_refresh_onsets = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            operational_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
            reward_totals = {
                name: 0.0 for name in REWARD_COMPONENT_NAMES
            }
            phase_reward_totals = {
                phase: {
                    name: 0.0 for name in REWARD_COMPONENT_NAMES
                }
                for phase in ('rescue', 'landing', 'irrecoverable')
            }
            same_destination_collisions = 0
            head_on_collisions = 0
            collision_steps = 0
            obstacle_collision_steps = 0
            rescue_collisions = 0
            landing_collisions = 0
            maximum_collision_streak = 0
            maximum_agent_collision_streak = 0
            maximum_obstacle_collision_streak = 0
            minimum_agent_distance = 2 * GRID_SIZE
            valid_action_counts = []
            action_histories = [[] for _ in range(NUM_AGENTS)]
            phase_action_counts = {
                phase: np.zeros((NUM_AGENTS, ACTION_DIM), dtype=np.int64)
                for phase in ('rescue', 'landing', 'irrecoverable')
            }
            phase_obstacle_opportunities = {
                phase: np.zeros(NUM_AGENTS, dtype=np.int64)
                for phase in ('rescue', 'landing', 'irrecoverable')
            }
            phase_obstacle_actions_selected = {
                phase: np.zeros(NUM_AGENTS, dtype=np.int64)
                for phase in ('rescue', 'landing', 'irrecoverable')
            }
            phase_obstacle_collisions = {
                phase: np.zeros(NUM_AGENTS, dtype=np.int64)
                for phase in ('rescue', 'landing', 'irrecoverable')
            }
            phase_steps = {'rescue': 0, 'landing': 0, 'irrecoverable': 0}
            landing_progress_available = np.zeros(NUM_AGENTS, dtype=np.int64)
            landing_distance_reduced = np.zeros(NUM_AGENTS, dtype=np.int64)
            landing_distance_increased = np.zeros(NUM_AGENTS, dtype=np.int64)
            landing_distance_unchanged = np.zeros(NUM_AGENTS, dtype=np.int64)
            landing_hover_with_progress = np.zeros(NUM_AGENTS, dtype=np.int64)
            patient_events = []
            landing_events = []
            landing_zone_arrival_events = []
            landing_zone_departure_events = []
            landing_only_action_states = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            forced_terminal_landing_actions = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            landing_time_from_zone_arrival = [-1] * NUM_AGENTS
            battery_depletion_events = []
            dead_landing_events = []
            death_penalty_applications = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            death_reminder_penalty_applications = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            battery_drain = np.zeros(NUM_AGENTS, dtype=np.float64)
            wind_battery_drain = np.zeros(NUM_AGENTS, dtype=np.float64)
            landing_standby_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
            energy_return_mode_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
            energy_return_progress_steps = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            energy_return_regress_steps = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            energy_return_activations = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            previous_energy_return_flags = np.zeros(
                NUM_AGENTS, dtype=np.int64
            )
            energy_margin_delta = np.zeros(NUM_AGENTS, dtype=np.float64)
            reserve_violation_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
            minimum_safe_return_margin = np.full(
                NUM_AGENTS, np.inf, dtype=np.float64
            )
            potential_deltas = []
            raw_potential_changes = []
            episode_trace = []

            for step in range(max_steps + DEFAULT_LANDING_GRACE_STEPS):
                state_before = state
                positions_before = [
                    list(position) for position in evaluation_env.agents
                ]
                collect_attention = step % 25 == 0
                if collect_attention:
                    actions, policy_diagnostics = ctde_agent.select_actions(
                        state_before, epsilon=0.0, return_diagnostics=True
                    )
                else:
                    actions = ctde_agent.select_actions(
                        state_before, epsilon=0.0
                    )
                    policy_diagnostics = None
                valid_action_counts.extend(
                    state_before['action_masks'].sum(axis=1).tolist()
                )
                for agent_idx, action in enumerate(actions):
                    if not state_before['drones'][agent_idx, 3] \
                            and not state_before['drones'][agent_idx, 4]:
                        operational_steps[agent_idx] += 1
                    action_counts[agent_idx, action] += 1
                    action_histories[agent_idx].append(action)
                    if previous_obstacle_flags[agent_idx]:
                        obstacle_recovery_action_counts[agent_idx, action] += 1

                state, _, done, step_data = evaluation_env.step(actions)
                total_reward += step_data['team_reward']
                local_reward_totals += np.asarray(
                    step_data['local_rewards'], dtype=np.float64
                )
                local_potential_reward_totals += np.asarray(
                    step_data['local_potential_rewards'], dtype=np.float64
                )
                low_signal_failures += np.asarray(
                    step_data['low_signal_failures'], dtype=np.int64
                )
                wind_entries += np.asarray(
                    step_data['wind_entries'], dtype=np.int64
                )
                wind_exposure_steps += np.asarray(
                    step_data['wind_exposure_steps'], dtype=np.int64
                )
                wind_exits += np.asarray(
                    step_data['wind_exits'], dtype=np.int64
                )
                wind_failures += np.asarray(
                    step_data['wind_failures'], dtype=np.int64
                )
                low_signal_entries += np.asarray(
                    step_data['low_signal_entries'], dtype=np.int64
                )
                low_signal_exposure_steps += np.asarray(
                    step_data['low_signal_exposure_steps'], dtype=np.int64
                )
                low_signal_exits += np.asarray(
                    step_data['low_signal_exits'], dtype=np.int64
                )
                movement_actions += int(step_data['movement_actions'])
                wind_command_attempts += int(
                    step_data['wind_command_attempts']
                )
                low_signal_command_attempts += int(
                    step_data['low_signal_command_attempts']
                )
                wind_avoidance_opportunities += int(
                    step_data['wind_avoidance_opportunities']
                )
                wind_hazard_selections += int(
                    step_data['wind_hazard_selections']
                )
                wind_dominated_hazard_selections += int(
                    step_data['wind_dominated_hazard_selections']
                )
                wind_shortcut_hazard_selections += int(
                    step_data['wind_shortcut_hazard_selections']
                )
                low_signal_avoidance_opportunities += int(
                    step_data['low_signal_avoidance_opportunities']
                )
                low_signal_hazard_selections += int(
                    step_data['low_signal_hazard_selections']
                )
                low_signal_dominated_hazard_selections += int(
                    step_data['low_signal_dominated_hazard_selections']
                )
                low_signal_shortcut_hazard_selections += int(
                    step_data['low_signal_shortcut_hazard_selections']
                )
                wind_entry_progress_cells += float(
                    step_data['wind_entry_progress_cells']
                )
                low_signal_entry_progress_cells += float(
                    step_data['low_signal_entry_progress_cells']
                )
                wind_zone_refreshes += int(step_data['wind_zone_refreshed'])
                low_signal_zone_refreshes += int(
                    step_data['low_signal_zone_refreshed']
                )
                wind_refresh_onsets += np.asarray(
                    step_data['wind_refresh_onset_agents'], dtype=np.int64
                )
                low_signal_refresh_onsets += np.asarray(
                    step_data['low_signal_refresh_onset_agents'], dtype=np.int64
                )
                potential_deltas.append(step_data['potential_delta'])
                raw_potential_changes.append(step_data['raw_potential_change'])
                battery_depletion_events.extend(
                    step_data['battery_depletion_events']
                )
                dead_landing_events.extend(step_data['dead_landing_events'])
                death_penalty_applications += np.asarray(
                    step_data['death_penalty_applications'], dtype=np.int64
                )
                death_reminder_penalty_applications += np.asarray(
                    step_data[
                        'death_reminder_penalty_applications'
                    ], dtype=np.int64
                )
                step_battery_drain = np.asarray(
                    step_data['battery_drain_by_agent'], dtype=np.float64
                )
                battery_drain += step_battery_drain
                wind_battery_drain += np.asarray(
                    step_data['wind_battery_drain_by_agent'], dtype=np.float64
                )
                landing_standby_steps += np.asarray(
                    step_data['landing_standby_steps'], dtype=np.int64
                )
                energy_return_flags = np.asarray(
                    step_data['energy_return_mode_flags'], dtype=np.int64
                )
                energy_return_mode_steps += energy_return_flags
                energy_return_progress_steps += np.asarray(
                    step_data['energy_return_progress_flags'], dtype=np.int64
                )
                energy_return_regress_steps += np.asarray(
                    step_data['energy_return_regress_flags'], dtype=np.int64
                )
                energy_return_activations += (
                    (energy_return_flags > 0)
                    & (previous_energy_return_flags == 0)
                ).astype(np.int64)
                previous_energy_return_flags = energy_return_flags
                energy_margin_delta += np.asarray(
                    step_data['energy_margin_delta_by_agent'],
                    dtype=np.float64,
                )
                reserve_violation_steps += np.asarray(
                    step_data['reserve_violation_flags'], dtype=np.int64
                )
                operational_battery_mask = step_battery_drain > 0.0
                step_safe_return_margins = np.asarray(
                    step_data['safe_return_margin_after'], dtype=np.float64
                )
                minimum_safe_return_margin[
                    operational_battery_mask
                ] = np.minimum(
                    minimum_safe_return_margin[operational_battery_mask],
                    step_safe_return_margins[operational_battery_mask],
                )
                landing_events.extend(step_data['landing_events'])
                landing_zone_arrival_events.extend(
                    step_data['landing_zone_arrival_events']
                )
                landing_zone_departure_events.extend(
                    step_data['landing_zone_departure_events']
                )
                landing_only_action_states += np.asarray(
                    step_data['landing_only_action_flags'], dtype=np.int64
                )
                forced_terminal_landing_actions += np.asarray(
                    step_data['forced_terminal_landing_actions'],
                    dtype=np.int64
                )
                for landing_event in step_data['landing_events']:
                    if landing_event['successful']:
                        landing_time_from_zone_arrival[
                            landing_event['agent']
                        ] = landing_event['steps_from_zone_arrival']
                collisions_obstacles += step_data['obstacle_collisions']
                obstacle_collision_steps += int(
                    step_data['obstacle_collisions'] > 0
                )
                obstacle_opportunities += np.asarray(
                    step_data['obstacle_action_opportunities'], dtype=np.int64
                )
                obstacle_actions_selected += np.asarray(
                    step_data['obstacle_action_selected'], dtype=np.int64
                )
                dominated_obstacle_selections += np.asarray(
                    step_data['dominated_obstacle_selections'], dtype=np.int64
                )
                dominated_agent_conflict_selections += np.asarray(
                    step_data['dominated_agent_conflict_selections'],
                    dtype=np.int64,
                )
                obstacle_collisions_by_agent += np.asarray(
                    step_data['obstacle_collision_flags'], dtype=np.int64
                )
                previous_obstacle_flags = np.asarray(
                    step_data['obstacle_collision_flags'], dtype=np.int64
                )
                remaining_obstacle_event_slots = max(
                    0,
                    MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE
                    - len(obstacle_collision_events),
                )
                if remaining_obstacle_event_slots:
                    obstacle_collision_events.extend(
                        step_data['obstacle_collision_events'][
                            :remaining_obstacle_event_slots
                        ]
                    )
                collisions_agents += step_data['agent_collisions']
                same_destination_collisions += step_data[
                    'same_destination_collisions'
                ]
                head_on_collisions += step_data['head_on_collisions']
                collision_steps += int(step_data['agent_collisions'] > 0)
                if step_data['phase_before'] == 'rescue':
                    rescue_collisions += step_data['agent_collisions']
                elif step_data['phase_before'] == 'landing':
                    landing_collisions += step_data['agent_collisions']
                maximum_collision_streak = max(
                    maximum_collision_streak,
                    step_data['max_collision_streak']
                )
                maximum_agent_collision_streak = max(
                    maximum_agent_collision_streak,
                    step_data['max_agent_collision_streak']
                )
                maximum_obstacle_collision_streak = max(
                    maximum_obstacle_collision_streak,
                    step_data['max_obstacle_collision_streak']
                )
                phase_before = step_data['phase_before']
                phase_steps[phase_before] += 1
                for agent_idx, action in enumerate(actions):
                    phase_action_counts[
                        phase_before
                    ][agent_idx, action] += 1
                phase_obstacle_opportunities[phase_before] += np.asarray(
                    step_data['obstacle_action_opportunities'], dtype=np.int64
                )
                phase_obstacle_actions_selected[phase_before] += np.asarray(
                    step_data['obstacle_action_selected'], dtype=np.int64
                )
                phase_obstacle_collisions[phase_before] += np.asarray(
                    step_data['obstacle_collision_flags'], dtype=np.int64
                )
                landing_progress_available += np.asarray(
                    step_data['landing_progress_actions_available'],
                    dtype=np.int64
                )
                landing_distance_reduced += np.asarray(
                    step_data['landing_distance_reduced'], dtype=np.int64
                )
                landing_distance_increased += np.asarray(
                    step_data['landing_distance_increased'], dtype=np.int64
                )
                landing_distance_unchanged += np.asarray(
                    step_data['landing_distance_unchanged'], dtype=np.int64
                )
                landing_hover_with_progress += np.asarray(
                    step_data['landing_hover_with_progress_available'],
                    dtype=np.int64
                )
                if step_data['minimum_agent_distance'] >= 0:
                    minimum_agent_distance = min(
                        minimum_agent_distance,
                        step_data['minimum_agent_distance']
                    )
                for pair in step_data['collision_pairs']:
                    collision_pair_matrix[pair[0], pair[1]] += 1
                    collision_pair_matrix[pair[1], pair[0]] += 1
                collisions_by_agent += np.asarray(
                    step_data['agent_collision_flags'], dtype=np.int64
                )
                for event in step_data['patient_delivery_events']:
                    deliveries_by_agent[event['agent']] += 1
                    patient_events.append({'type': 'delivery', **event})
                for event in step_data['patient_death_events']:
                    patient_events.append({'type': 'death', **event})
                for event in step_data['patient_weight_escalation_events']:
                    patient_events.append({
                        'type': 'triage_escalation', **event
                    })
                for patient_index in step_data['patient_spawn_events']:
                    patient_events.append({
                        'type': 'spawn',
                        'patient': patient_index,
                        'step': evaluation_env.episode_step,
                    })
                for component_name, component_value in (
                        step_data['reward_components'].items()):
                    reward_totals[component_name] += component_value
                    phase_reward_totals[phase_before][
                        component_name
                    ] += component_value

                important_event = bool(
                    step_data['patient_delivery_events']
                    or step_data['patient_death_events']
                    or step_data['patient_weight_escalation_events']
                    or step_data['collision_pairs']
                    or step_data['obstacle_collision_events']
                    or step_data['landing_zone_arrival_events']
                    or step_data['landing_zone_departure_events']
                    or step_data['landing_events']
                    or done
                )
                if important_event and policy_diagnostics is None:
                    _, policy_diagnostics = ctde_agent.select_actions(
                        state_before, epsilon=0.0, return_diagnostics=True
                    )
                if policy_diagnostics is not None:
                    patient_attention_entropy.append(
                        policy_diagnostics['patient_attention_entropy']
                    )
                    patient_attention_max.append(
                        policy_diagnostics['patient_attention_max']
                    )
                    for weight in (1, 2, 3):
                        patient_attention_mass_by_weight[weight].append(
                            policy_diagnostics[
                                'patient_attention_mass_by_initial_weight'
                            ][weight]
                        )
                        patient_attention_enrichment_by_weight[weight].append(
                            policy_diagnostics[
                                'patient_attention_enrichment_by_initial_weight'
                            ][weight]
                        )
                    patient_attention_weighted_response_age.append(
                        policy_diagnostics[
                            'patient_attention_weighted_response_age'
                        ]
                    )
                    drone_attention_entropy.append(
                        policy_diagnostics['drone_attention_entropy']
                    )
                    drone_attention_max.append(
                        policy_diagnostics['drone_attention_max']
                    )
                    action_query_similarity.append(
                        policy_diagnostics['action_query_similarity']
                    )
                    exact_q_tie_fractions.append(
                        policy_diagnostics['exact_q_tie_fraction']
                    )
                    q_action_gaps_by_phase[
                        step_data['phase_before']
                    ].extend(policy_diagnostics['action_gap'])
                if (evaluation_index < EVALUATION_TRACE_EPISODES
                        and (collect_attention or important_event)):
                    trace_record = {
                        'step': step + 1,
                        'positions_before': positions_before,
                        'positions': [list(position) for position in evaluation_env.agents],
                        'actions': actions,
                        'action_names': [ACTION_NAMES[action] for action in actions],
                        'action_masks': state_before['action_masks'].tolist(),
                        'batteries': [
                            float(battery) for battery in evaluation_env.batteries
                        ],
                        'wind_rectangles': [
                            list(rectangle)
                            for rectangle in evaluation_env.wind_rectangles
                        ],
                        'low_signal_rectangles': [
                            list(rectangle)
                            for rectangle in evaluation_env.low_signal_rectangles
                        ],
                        'pending_patients': int(sum(
                            evaluation_env.patient_active[p]
                            and not evaluation_env.patients_delivered[p]
                            for p in range(MAX_PATIENTS)
                        )),
                        'phase': step_data['phase_after'],
                        'collision_pairs': step_data['collision_pairs'],
                        'obstacle_collisions': step_data[
                            'obstacle_collision_events'
                        ],
                        'deliveries': step_data['patient_delivery_events'],
                        'deaths': step_data['patient_death_events'],
                        'triage_escalations': step_data[
                            'patient_weight_escalation_events'
                        ],
                        'landings': step_data['landing_events'],
                        'landing_zone_arrivals': step_data[
                            'landing_zone_arrival_events'
                        ],
                        'landing_zone_departures': step_data[
                            'landing_zone_departure_events'
                        ],
                        'landing_only_action_flags': step_data[
                            'landing_only_action_flags'
                        ],
                        'forced_terminal_landing_actions': step_data[
                            'forced_terminal_landing_actions'
                        ],
                        'battery_depletions': step_data[
                            'battery_depletion_events'
                        ],
                        'hazard_decisions': {
                            'wind_opportunities': step_data[
                                'wind_avoidance_opportunities'
                            ],
                            'wind_selections': step_data[
                                'wind_hazard_selections'
                            ],
                            'wind_dominated': step_data[
                                'wind_dominated_hazard_selections'
                            ],
                            'wind_shortcuts': step_data[
                                'wind_shortcut_hazard_selections'
                            ],
                            'low_signal_opportunities': step_data[
                                'low_signal_avoidance_opportunities'
                            ],
                            'low_signal_selections': step_data[
                                'low_signal_hazard_selections'
                            ],
                            'low_signal_dominated': step_data[
                                'low_signal_dominated_hazard_selections'
                            ],
                            'low_signal_shortcuts': step_data[
                                'low_signal_shortcut_hazard_selections'
                            ],
                        },
                        'team_reward': step_data['team_reward'],
                        'local_rewards': step_data['local_rewards'],
                        'local_potential_rewards': step_data[
                            'local_potential_rewards'
                        ],
                        'reward_components': step_data['reward_components'],
                        'potential_before': step_data['potential_before'],
                        'potential_after': step_data['potential_after'],
                        'potential_delta': step_data['potential_delta'],
                        'raw_potential_change': step_data[
                            'raw_potential_change'
                        ],
                        'pending_patient_snapshot': [
                            {
                                'patient': patient_index,
                                'position': list(
                                    evaluation_env.patient_positions[patient_index]
                                ),
                                'timer': evaluation_env.patient_timers[patient_index],
                                'initial_timer': (
                                    evaluation_env.patient_initial_timers[
                                        patient_index
                                    ]
                                ),
                                'current_weight': evaluation_env.patient_weights[
                                    patient_index
                                ],
                                'initial_weight': (
                                    evaluation_env.initial_patient_weights[
                                        patient_index
                                    ]
                                ),
                                'elapsed_response_fraction': float(np.clip(
                                    (
                                        evaluation_env.episode_step
                                        - evaluation_env.patient_spawn_steps[
                                            patient_index
                                        ]
                                    ) / max(
                                        1,
                                        evaluation_env.patient_initial_timers[
                                            patient_index
                                        ],
                                    ),
                                    0.0,
                                    1.0,
                                )),
                            }
                            for patient_index in range(MAX_PATIENTS)
                            if evaluation_env.patient_active[patient_index]
                            and not evaluation_env.patients_delivered[patient_index]
                        ],
                        'q_values': policy_diagnostics['q_values'],
                        'action_gap': policy_diagnostics['action_gap'],
                        'exact_top_tie': policy_diagnostics['exact_top_tie'],
                        'top_tie_count': policy_diagnostics['top_tie_count'],
                        'q_value_dtype': policy_diagnostics['q_value_dtype'],
                        'patient_top_indices': policy_diagnostics[
                            'patient_top_indices'
                        ],
                        'patient_top_weights': policy_diagnostics[
                            'patient_top_weights'
                        ],
                        'patient_attention_mass_by_initial_weight': (
                            policy_diagnostics[
                                'patient_attention_mass_by_initial_weight'
                            ]
                        ),
                        'patient_attention_enrichment_by_initial_weight': (
                            policy_diagnostics[
                                'patient_attention_enrichment_by_initial_weight'
                            ]
                        ),
                        'patient_attention_weighted_response_age': (
                            policy_diagnostics[
                                'patient_attention_weighted_response_age'
                            ]
                        ),
                        'drone_top_indices': policy_diagnostics[
                            'drone_top_indices'
                        ],
                        'drone_top_weights': policy_diagnostics[
                            'drone_top_weights'
                        ],
                    }
                    if len(episode_trace) < EVALUATION_TRACE_MAX_RECORDS:
                        episode_trace.append(trace_record)
                    elif done:
                        
                        
                        episode_trace[-1] = trace_record
                steps = step + 1
                if done:
                    break

            rewards.append(total_reward)
            delivered.append(sum(evaluation_env.patients_actually_delivered))
            died.append(sum(evaluation_env.patients_died))
            landed.append(sum(evaluation_env.landed))
            successes.append(1 if evaluation_env.mission_success() else 0)
            mission_outcome = evaluation_env.mission_outcome_metrics()
            triage_efficiencies.append(mission_outcome['triage_efficiency'])
            lower_triage_floors.append(
                mission_outcome['lower_triage_delivery_floor']
            )
            acuity_priority_scores.append(
                mission_outcome['acuity_priority_score']
            )
            delivery_jain_scores.append(
                mission_outcome['class_delivery_jain_fairness']
            )
            priority_fairness_scores.append(
                mission_outcome['priority_fairness_attainment']
            )
            triage_ordering_scores.append(
                mission_outcome['triage_delivery_ordering_score']
            )
            triage_rate_ordering_scores.append(
                mission_outcome['triage_delivery_rate_ordering_score']
            )
            triage_response_ordering_scores.append(
                mission_outcome['triage_response_time_ordering_score']
            )
            for weight in (1, 2, 3):
                class_response_ratios[weight].append(
                    mission_outcome[f'mean_response_ratio_w{weight}']
                )
                class_response_times[weight].extend([
                    evaluation_env.patient_resolution_steps[patient_index]
                    - evaluation_env.patient_spawn_steps[patient_index]
                    for patient_index in range(MAX_PATIENTS)
                    if evaluation_env.patient_active[patient_index]
                    and evaluation_env.patients_actually_delivered[patient_index]
                    and evaluation_env.initial_patient_weights[
                        patient_index
                    ] == weight
                ])
            w3_before_w1_response_fractions.append(
                mission_outcome['w3_before_w1_response_fraction']
            )
            obstacle_collisions.append(collisions_obstacles)
            agent_collisions.append(collisions_agents)
            episode_lengths.append(steps)
            action_switches = []
            two_action_oscillations = []
            for history in action_histories:
                action_switches.append(sum(
                    history[index] != history[index - 1]
                    for index in range(1, len(history))
                ))
                two_action_oscillations.append(sum(
                    history[index] == history[index - 2]
                    and history[index] != history[index - 1]
                    for index in range(2, len(history))
                ))
            episode_record = {
                'evaluation_index': evaluation_index,
                'suite_seed': seed,
                'scenario_index': evaluation_index,
                'curriculum_stage': int(
                    evaluation_env.curriculum_stage
                ),
                'curriculum_stage_name': (
                    evaluation_env.curriculum_stage_name
                ),
                'curriculum_max_distance': int(
                    evaluation_env.curriculum_max_distance
                ),
                'curriculum_max_landing_distance': int(
                    evaluation_env.curriculum_max_landing_distance
                ),
                'hazard_penalty_scale': float(
                    evaluation_env.hazard_penalty_scale
                ),
                'episode_patient_timer': int(
                    evaluation_env.episode_patient_timer
                ),
                'patient_spawn_interval': int(
                    evaluation_env.patient_spawn_interval
                ),
                'patient_spawn_jitter': int(
                    evaluation_env.patient_spawn_jitter
                ),
                'patient_spawn_batch_range': [
                    int(evaluation_env.minimum_patient_spawn_batch),
                    int(evaluation_env.maximum_patient_spawn_batch),
                ],
                'final_patient_spawn_step': int(
                    evaluation_env.final_patient_spawn_step
                ),
                'obstacles': [
                    list(position) for position in sorted(evaluation_env.obstacles)
                ],
                'start_positions': [
                    list(position) for position in evaluation_env.start_positions
                ],
                'patient_positions': [
                    list(position) for position in evaluation_env.patient_positions
                ],
                'landing_zones': [
                    list(position) for position in evaluation_env.landing_zones
                ],
                'reward': float(total_reward),
                'local_reward_totals': local_reward_totals.tolist(),
                'local_potential_reward_totals': (
                    local_potential_reward_totals.tolist()
                ),
                'local_reward_sum_error': float(
                    local_reward_totals.sum() - total_reward
                ),
                'delivered': int(delivered[-1]),
                'died': int(died[-1]),
                'landed': int(landed[-1]),
                'success': int(successes[-1]),
                'triage_efficiency': float(triage_efficiencies[-1]),
                'mission_outcome': mission_outcome,
                'perfect_rescue': bool(evaluation_env.perfect_rescue()),
                'steps': steps,
                'termination_reason': evaluation_env.termination_reason,
                'obstacle_collisions': int(collisions_obstacles),
                'obstacle_collision_steps': int(obstacle_collision_steps),
                'obstacle_action_opportunities_by_agent': (
                    obstacle_opportunities.tolist()
                ),
                'obstacle_actions_selected_by_agent': (
                    obstacle_actions_selected.tolist()
                ),
                'obstacle_collisions_by_agent': (
                    obstacle_collisions_by_agent.tolist()
                ),
                'obstacle_recovery_action_counts': (
                    obstacle_recovery_action_counts.tolist()
                ),
                'obstacle_collision_events': obstacle_collision_events,
                'agent_collisions': int(collisions_agents),
                'same_destination_collisions': int(same_destination_collisions),
                'head_on_collisions': int(head_on_collisions),
                'collision_steps': int(collision_steps),
                'rescue_collisions': int(rescue_collisions),
                'landing_collisions': int(landing_collisions),
                'maximum_collision_streak': int(maximum_collision_streak),
                'maximum_agent_collision_streak': int(
                    maximum_agent_collision_streak
                ),
                'maximum_obstacle_collision_streak': int(
                    maximum_obstacle_collision_streak
                ),
                'minimum_agent_distance': (
                    int(minimum_agent_distance)
                    if minimum_agent_distance < 2 * GRID_SIZE else -1
                ),
                'collisions_by_agent': collisions_by_agent.tolist(),
                'collision_pair_matrix': collision_pair_matrix.tolist(),
                'deliveries_by_agent': deliveries_by_agent.tolist(),
                'action_counts': action_counts.tolist(),
                'phase_action_counts': {
                    phase: counts.tolist()
                    for phase, counts in phase_action_counts.items()
                },
                'phase_obstacle_action_opportunities_by_agent': {
                    phase: counts.tolist()
                    for phase, counts in phase_obstacle_opportunities.items()
                },
                'phase_obstacle_actions_selected_by_agent': {
                    phase: counts.tolist()
                    for phase, counts in phase_obstacle_actions_selected.items()
                },
                'phase_obstacle_collisions_by_agent': {
                    phase: counts.tolist()
                    for phase, counts in phase_obstacle_collisions.items()
                },
                'phase_steps': phase_steps,
                'landing_progress_actions_available_by_agent': (
                    landing_progress_available.tolist()
                ),
                'landing_distance_reduced_by_agent': (
                    landing_distance_reduced.tolist()
                ),
                'landing_distance_increased_by_agent': (
                    landing_distance_increased.tolist()
                ),
                'landing_distance_unchanged_by_agent': (
                    landing_distance_unchanged.tolist()
                ),
                'landing_hover_with_progress_available_by_agent': (
                    landing_hover_with_progress.tolist()
                ),
                'action_switches': action_switches,
                'two_action_oscillations': two_action_oscillations,
                'operational_steps_by_agent': operational_steps.tolist(),
                'operational_agent_steps': int(operational_steps.sum()),
                'movement_actions': int(movement_actions),
                'wind_command_attempts': int(wind_command_attempts),
                'low_signal_command_attempts': int(
                    low_signal_command_attempts
                ),
                'obstacle_collision_rate_per_operational_step': float(
                    collisions_obstacles / max(1, operational_steps.sum())
                ),
                'agent_collision_rate_per_operational_step': float(
                    collisions_agents / max(1, operational_steps.sum())
                ),
                'wind_entries_by_agent': wind_entries.tolist(),
                'wind_exposure_steps_by_agent': (
                    wind_exposure_steps.tolist()
                ),
                'wind_exits_by_agent': wind_exits.tolist(),
                'wind_failures_by_agent': wind_failures.tolist(),
                'low_signal_entries_by_agent': low_signal_entries.tolist(),
                'low_signal_exposure_steps_by_agent': (
                    low_signal_exposure_steps.tolist()
                ),
                'low_signal_exits_by_agent': low_signal_exits.tolist(),
                'low_signal_failures_by_agent': low_signal_failures.tolist(),
                'wind_exposure_rate': float(
                    wind_exposure_steps.sum()
                    / max(1, operational_steps.sum())
                ),
                'low_signal_exposure_rate': float(
                    low_signal_exposure_steps.sum()
                    / max(1, operational_steps.sum())
                ),
                'wind_failure_rate': float(
                    wind_failures.sum() / max(1, wind_command_attempts)
                ),
                'low_signal_failure_rate': float(
                    low_signal_failures.sum()
                    / max(1, low_signal_command_attempts)
                ),
                'wind_avoidance_opportunities': int(
                    wind_avoidance_opportunities
                ),
                'wind_hazard_selections': int(wind_hazard_selections),
                'wind_dominated_hazard_selections': int(
                    wind_dominated_hazard_selections
                ),
                'wind_shortcut_hazard_selections': int(
                    wind_shortcut_hazard_selections
                ),
                'wind_avoidance_rate': float(
                    1.0 - wind_hazard_selections
                    / max(1, wind_avoidance_opportunities)
                ),
                'wind_dominated_avoidance_rate': float(
                    1.0 - wind_dominated_hazard_selections
                    / max(1, wind_avoidance_opportunities)
                ),
                'wind_rational_entry_fraction': float(
                    wind_shortcut_hazard_selections
                    / max(1, wind_hazard_selections)
                ),
                'low_signal_avoidance_opportunities': int(
                    low_signal_avoidance_opportunities
                ),
                'low_signal_hazard_selections': int(
                    low_signal_hazard_selections
                ),
                'low_signal_dominated_hazard_selections': int(
                    low_signal_dominated_hazard_selections
                ),
                'low_signal_shortcut_hazard_selections': int(
                    low_signal_shortcut_hazard_selections
                ),
                'low_signal_avoidance_rate': float(
                    1.0 - low_signal_hazard_selections
                    / max(1, low_signal_avoidance_opportunities)
                ),
                'low_signal_dominated_avoidance_rate': float(
                    1.0 - low_signal_dominated_hazard_selections
                    / max(1, low_signal_avoidance_opportunities)
                ),
                'low_signal_rational_entry_fraction': float(
                    low_signal_shortcut_hazard_selections
                    / max(1, low_signal_hazard_selections)
                ),
                'wind_entry_progress_cells': float(
                    wind_entry_progress_cells
                ),
                'low_signal_entry_progress_cells': float(
                    low_signal_entry_progress_cells
                ),
                'wind_progress_cells_per_entry': float(
                    wind_entry_progress_cells / max(1, wind_entries.sum())
                ),
                'low_signal_progress_cells_per_entry': float(
                    low_signal_entry_progress_cells
                    / max(1, low_signal_entries.sum())
                ),
                'wind_zone_refreshes': int(wind_zone_refreshes),
                'low_signal_zone_refreshes': int(
                    low_signal_zone_refreshes
                ),
                'wind_refresh_onsets_by_agent': (
                    wind_refresh_onsets.tolist()
                ),
                'low_signal_refresh_onsets_by_agent': (
                    low_signal_refresh_onsets.tolist()
                ),
                'mean_valid_actions': float(np.mean(valid_action_counts)),
                'agent_path_lengths': evaluation_env.agent_path_lengths,
                'agent_unique_cells': [
                    len(positions)
                    for positions in evaluation_env.agent_unique_positions
                ],
                'first_delivery_step': evaluation_env.first_delivery_step,
                'last_delivery_step': evaluation_env.last_delivery_step,
                'all_patients_resolved_step': (
                    evaluation_env.all_patients_resolved_step
                ),
                'irrecoverable_step': evaluation_env.irrecoverable_step,
                'patient_spawn_steps': evaluation_env.patient_spawn_steps,
                'patient_resolution_steps': evaluation_env.patient_resolution_steps,
                'patient_initial_timers': (
                    evaluation_env.patient_initial_timers
                ),
                'patient_time_to_resolution_ratio': [
                    (
                        (evaluation_env.patient_resolution_steps[patient_index]
                         - evaluation_env.patient_spawn_steps[patient_index])
                        / max(
                            1,
                            evaluation_env.patient_initial_timers[
                                patient_index
                            ],
                        )
                        if evaluation_env.patient_spawn_steps[patient_index] >= 0
                        and evaluation_env.patient_resolution_steps[
                            patient_index
                        ] >= 0 else -1.0
                    )
                    for patient_index in range(MAX_PATIENTS)
                ],
                'patient_delivery_agents': evaluation_env.patient_delivery_agents,
                'initial_patient_weights': evaluation_env.initial_patient_weights,
                'final_patient_weights': evaluation_env.patient_weights,
                'patient_survival_probabilities': (
                    evaluation_env.patient_survival_probabilities
                ),
                'patient_decay_rates': evaluation_env.patient_decay_rates,
                'patient_survival_offsets': (
                    evaluation_env.patient_survival_offsets
                ),
                'patient_serious_thresholds': (
                    evaluation_env.patient_serious_thresholds
                ),
                'patient_critical_thresholds': (
                    evaluation_env.patient_critical_thresholds
                ),
                'wind_rectangles': [
                    list(value) for value in evaluation_env.wind_rectangles
                ],
                'low_signal_rectangles': [
                    list(value)
                    for value in evaluation_env.low_signal_rectangles
                ],
                'hazard_route_challenges': [
                    dict(value)
                    for value in evaluation_env.hazard_route_challenges
                ],
                'triage_service_state': (
                    evaluation_env.triage_service_state()
                ),
                'dominated_obstacle_selections_by_agent': (
                    dominated_obstacle_selections.tolist()
                ),
                'dominated_agent_conflict_selections_by_agent': (
                    dominated_agent_conflict_selections.tolist()
                ),
                'patient_time_to_resolution': [
                    (
                        evaluation_env.patient_resolution_steps[patient_index]
                        - evaluation_env.patient_spawn_steps[patient_index]
                        if evaluation_env.patient_spawn_steps[patient_index] >= 0
                        and evaluation_env.patient_resolution_steps[patient_index] >= 0
                        else -1
                    )
                    for patient_index in range(MAX_PATIENTS)
                ],
                'patient_events': patient_events,
                'landing_events': landing_events,
                'landing_zone_arrival_events': landing_zone_arrival_events,
                'landing_zone_departure_events': (
                    landing_zone_departure_events
                ),
                'landing_only_action_states_by_agent': (
                    landing_only_action_states.tolist()
                ),
                'forced_terminal_landing_actions_by_agent': (
                    forced_terminal_landing_actions.tolist()
                ),
                'landing_time_from_zone_arrival_by_agent': (
                    landing_time_from_zone_arrival
                ),
                'battery_depletion_events': battery_depletion_events,
                'dead_landing_events': dead_landing_events,
                'death_penalty_applications_by_agent': (
                    death_penalty_applications.tolist()
                ),
                'death_reminder_penalty_applications_by_agent': (
                    death_reminder_penalty_applications.tolist()
                ),
                'battery_drain_by_agent': battery_drain.tolist(),
                'wind_battery_drain_by_agent': wind_battery_drain.tolist(),
                'landing_standby_steps_by_agent': (
                    landing_standby_steps.tolist()
                ),
                'energy_return_mode_steps_by_agent': (
                    energy_return_mode_steps.tolist()
                ),
                'energy_return_progress_steps_by_agent': (
                    energy_return_progress_steps.tolist()
                ),
                'energy_return_regress_steps_by_agent': (
                    energy_return_regress_steps.tolist()
                ),
                'energy_return_activations_by_agent': (
                    energy_return_activations.tolist()
                ),
                'energy_margin_delta_by_agent': energy_margin_delta.tolist(),
                'reserve_violation_steps_by_agent': (
                    reserve_violation_steps.tolist()
                ),
                'minimum_safe_return_margin_by_agent': [
                    float(value) if math.isfinite(value) else 0.0
                    for value in minimum_safe_return_margin
                ],
                'total_battery_drain': float(battery_drain.sum()),
                'total_wind_battery_drain': float(
                    wind_battery_drain.sum()
                ),
                'wind_energy_fraction': float(
                    wind_battery_drain.sum()
                    / max(1e-8, battery_drain.sum())
                ),
                'battery_units_per_delivery': float(
                    battery_drain.sum()
                    / max(1, mission_outcome['delivered_count'])
                ),
                'weighted_deliveries_per_battery_unit': float(
                    mission_outcome['weighted_delivered']
                    / max(1e-8, battery_drain.sum())
                ),
                'energy_return_mode_fraction': float(
                    energy_return_mode_steps.sum()
                    / max(1, operational_steps.sum())
                ),
                'energy_return_progress_rate': float(
                    energy_return_progress_steps.sum()
                    / max(1, energy_return_mode_steps.sum())
                ),
                'energy_return_regress_rate': float(
                    energy_return_regress_steps.sum()
                    / max(1, energy_return_mode_steps.sum())
                ),
                'energy_return_success_rate': float(
                    sum(
                        energy_return_activations[agent_index] > 0
                        and evaluation_env.landed[agent_index]
                        for agent_index in range(NUM_AGENTS)
                    ) / max(
                        1,
                        sum(energy_return_activations > 0),
                    )
                ),
                'mean_landing_battery': float(np.mean([
                    evaluation_env.batteries[agent_index]
                    for agent_index in range(NUM_AGENTS)
                    if evaluation_env.landed[agent_index]
                ])) if any(evaluation_env.landed) else 0.0,
                'minimum_landing_battery': float(min([
                    evaluation_env.batteries[agent_index]
                    for agent_index in range(NUM_AGENTS)
                    if evaluation_env.landed[agent_index]
                ])) if any(evaluation_env.landed) else 0.0,
                'reserve_violation_rate': float(
                    reserve_violation_steps.sum()
                    / max(1, operational_steps.sum())
                ),
                'potential_delta_mean': float(np.mean(potential_deltas)),
                'potential_delta_min': float(np.min(potential_deltas)),
                'potential_delta_max': float(np.max(potential_deltas)),
                'positive_potential_steps': int(sum(
                    delta > 0.0 for delta in potential_deltas
                )),
                'negative_potential_steps': int(sum(
                    delta < 0.0 for delta in potential_deltas
                )),
                'raw_potential_change_mean': float(np.mean(
                    raw_potential_changes
                )),
                'raw_potential_change_min': float(np.min(
                    raw_potential_changes
                )),
                'raw_potential_change_max': float(np.max(
                    raw_potential_changes
                )),
                'raw_progress_steps': int(sum(
                    delta > 1e-8 for delta in raw_potential_changes
                )),
                'final_potential_components': (
                    evaluation_env.fleet_potential_components()
                ),
                'final_batteries': [
                    float(battery) for battery in evaluation_env.batteries
                ],
                'final_landed': [
                    bool(value) for value in evaluation_env.landed
                ],
                'final_battery_depleted': [
                    bool(value) for value in evaluation_env.battery_depleted
                ],
                'final_drone_died': [
                    bool(value) for value in evaluation_env.drone_died
                ],
                'reward_components': {
                    name: float(value) for name, value in reward_totals.items()
                },
                'phase_reward_components': phase_reward_totals,
            }
            per_episode.append(episode_record)
            if evaluation_index < EVALUATION_TRACE_EPISODES:
                diagnostic_traces.append({
                    'evaluation_index': evaluation_index,
                    'records': episode_trace,
                })

        total_wind_opportunities = sum(
            record['wind_avoidance_opportunities'] for record in per_episode
        )
        total_wind_selections = sum(
            record['wind_hazard_selections'] for record in per_episode
        )
        total_wind_dominated_selections = sum(
            record['wind_dominated_hazard_selections']
            for record in per_episode
        )
        total_wind_shortcut_selections = sum(
            record['wind_shortcut_hazard_selections']
            for record in per_episode
        )
        total_low_signal_opportunities = sum(
            record['low_signal_avoidance_opportunities']
            for record in per_episode
        )
        total_low_signal_selections = sum(
            record['low_signal_hazard_selections'] for record in per_episode
        )
        total_low_signal_dominated_selections = sum(
            record['low_signal_dominated_hazard_selections']
            for record in per_episode
        )
        total_low_signal_shortcut_selections = sum(
            record['low_signal_shortcut_hazard_selections']
            for record in per_episode
        )
        all_route_challenges = [
            challenge
            for record in per_episode
            for challenge in record['hazard_route_challenges']
        ]

        return {
            'evaluation_mode': (
                'full_mission' if curriculum_stage is None
                else f'curriculum_stage_{int(curriculum_stage)}'
            ),
            'curriculum_stage': (
                len(CURRICULUM_STAGES) - 1
                if curriculum_stage is None else int(curriculum_stage)
            ),
            'episodes': int(num_episodes),
            'suite_seed': int(seed),
            'mean_reward': float(np.mean(rewards)),
            'mean_delivered': float(np.mean(delivered)),
            'mean_died': float(np.mean(died)),
            'mean_landed': float(np.mean(landed)),
            'mean_total_battery_drain': float(np.mean([
                record['total_battery_drain'] for record in per_episode
            ])),
            'mean_total_wind_battery_drain': float(np.mean([
                record['total_wind_battery_drain'] for record in per_episode
            ])),
            'mean_wind_energy_fraction': float(np.mean([
                record['wind_energy_fraction'] for record in per_episode
            ])),
            'mean_battery_units_per_delivery': float(np.mean([
                record['battery_units_per_delivery'] for record in per_episode
            ])),
            'mean_weighted_deliveries_per_battery_unit': float(np.mean([
                record['weighted_deliveries_per_battery_unit']
                for record in per_episode
            ])),
            'mean_energy_return_mode_fraction': float(np.mean([
                record['energy_return_mode_fraction'] for record in per_episode
            ])),
            'mean_reserve_violation_rate': float(np.mean([
                record['reserve_violation_rate'] for record in per_episode
            ])),
            'mean_energy_return_progress_rate': float(np.mean([
                record['energy_return_progress_rate'] for record in per_episode
            ])),
            'mean_energy_return_regress_rate': float(np.mean([
                record['energy_return_regress_rate'] for record in per_episode
            ])),
            'mean_energy_return_success_rate': float(np.mean([
                record['energy_return_success_rate'] for record in per_episode
            ])),
            'mean_landing_battery': float(np.mean([
                record['mean_landing_battery'] for record in per_episode
            ])),
            'minimum_landing_battery': float(min(
                record['minimum_landing_battery'] for record in per_episode
            )),
            'battery_depletion_free_rate': float(np.mean([
                not any(record['final_battery_depleted'])
                for record in per_episode
            ])),
            'total_landing_zone_arrivals': int(sum(
                len(record['landing_zone_arrival_events'])
                for record in per_episode
            )),
            'total_landing_zone_departures_without_landing': int(sum(
                len(record['landing_zone_departure_events'])
                for record in per_episode
            )),
            'total_forced_terminal_landing_actions': int(sum(
                sum(record['forced_terminal_landing_actions_by_agent'])
                for record in per_episode
            )),
            'total_dead_landing_events': int(sum(
                len(record['dead_landing_events'])
                for record in per_episode
            )),
            'total_drone_deaths': int(sum(
                sum(record['final_drone_died'])
                for record in per_episode
            )),
            'total_death_penalty_applications': int(sum(
                sum(record['death_penalty_applications_by_agent'])
                for record in per_episode
            )),
            'mean_steps_from_zone_arrival_to_land': float(np.mean([
                landing_time
                for record in per_episode
                for landing_time in record[
                    'landing_time_from_zone_arrival_by_agent'
                ]
                if landing_time >= 0
            ])) if any(
                landing_time >= 0
                for record in per_episode
                for landing_time in record[
                    'landing_time_from_zone_arrival_by_agent'
                ]
            ) else -1.0,
            'success_rate': float(np.mean(successes)),
            'mean_triage_efficiency': float(np.mean(triage_efficiencies)),
            'mean_lower_triage_delivery_floor': float(
                np.mean(lower_triage_floors)
            ),
            'mean_acuity_priority_score': float(
                np.mean(acuity_priority_scores)
            ),
            'mean_class_delivery_jain_fairness': float(
                np.mean(delivery_jain_scores)
            ),
            'mean_priority_fairness_attainment': float(
                np.mean(priority_fairness_scores)
            ),
            'mean_triage_delivery_ordering_score': float(
                np.mean(triage_ordering_scores)
            ),
            'mean_triage_delivery_rate_ordering_score': float(
                np.mean(triage_rate_ordering_scores)
            ),
            'mean_triage_response_time_ordering_score': float(
                np.mean(triage_response_ordering_scores)
            ),
            **{
                f'mean_response_ratio_w{weight}': float(np.mean(
                    class_response_ratios[weight]
                ))
                for weight in (1, 2, 3)
            },
            **{
                f'mean_response_time_w{weight}': float(np.mean(
                    class_response_times[weight]
                )) if class_response_times[weight] else -1.0
                for weight in (1, 2, 3)
            },
            **{
                f'median_response_time_w{weight}': float(np.median(
                    class_response_times[weight]
                )) if class_response_times[weight] else -1.0
                for weight in (1, 2, 3)
            },
            **{
                f'p90_response_time_w{weight}': float(np.percentile(
                    class_response_times[weight], 90
                )) if class_response_times[weight] else -1.0
                for weight in (1, 2, 3)
            },
            'mean_w3_before_w1_response_fraction': float(np.mean(
                w3_before_w1_response_fractions
            )),
            'aggregate_w3_vs_w1_response_advantage_steps': float(
                np.mean(class_response_times[1])
                - np.mean(class_response_times[3])
                if class_response_times[1] and class_response_times[3]
                else 0.0
            ),
            'mean_obstacle_collisions': float(np.mean(obstacle_collisions)),
            'mean_agent_collisions': float(np.mean(agent_collisions)),
            'mean_obstacle_collision_rate_per_operational_step': float(
                np.mean([
                    record['obstacle_collision_rate_per_operational_step']
                    for record in per_episode
                ])
            ),
            'mean_agent_collision_rate_per_operational_step': float(
                np.mean([
                    record['agent_collision_rate_per_operational_step']
                    for record in per_episode
                ])
            ),
            'total_dominated_obstacle_selections': int(sum(
                sum(record['dominated_obstacle_selections_by_agent'])
                for record in per_episode
            )),
            'total_dominated_agent_conflict_selections': int(sum(
                sum(record['dominated_agent_conflict_selections_by_agent'])
                for record in per_episode
            )),
            'total_route_intercept_challenges': int(
                len(all_route_challenges)
            ),
            'mean_route_intercept_challenges_per_episode': float(
                len(all_route_challenges) / max(1, len(per_episode))
            ),
            'mean_verified_safe_detour_ratio': float(np.mean([
                challenge['safe_detour_ratio']
                for challenge in all_route_challenges
            ])) if all_route_challenges else 0.0,
            'mean_hazard_path_intersection_cells': float(np.mean([
                challenge['path_intersection_cells']
                for challenge in all_route_challenges
            ])) if all_route_challenges else 0.0,
            'route_challenges_by_hazard_kind': {
                hazard_kind: int(sum(
                    challenge['hazard_kind'] == hazard_kind
                    for challenge in all_route_challenges
                ))
                for hazard_kind in ('wind', 'low_signal')
            },
            'route_challenges_by_initial_weight': {
                str(weight): int(sum(
                    challenge['initial_weight'] == weight
                    for challenge in all_route_challenges
                ))
                for weight in (1, 2, 3)
            },
            'mean_wind_avoidance_rate': float(np.mean([
                record['wind_avoidance_rate'] for record in per_episode
            ])),
            'mean_low_signal_avoidance_rate': float(np.mean([
                record['low_signal_avoidance_rate'] for record in per_episode
            ])),
            'total_wind_avoidance_opportunities': int(
                total_wind_opportunities
            ),
            'total_wind_hazard_selections': int(total_wind_selections),
            'total_wind_dominated_hazard_selections': int(
                total_wind_dominated_selections
            ),
            'total_wind_shortcut_hazard_selections': int(
                total_wind_shortcut_selections
            ),
            'aggregate_wind_avoidance_rate': float(
                1.0 - total_wind_selections
                / max(1, total_wind_opportunities)
            ),
            'aggregate_wind_dominated_avoidance_rate': float(
                1.0 - total_wind_dominated_selections
                / max(1, total_wind_opportunities)
            ),
            'aggregate_wind_rational_entry_fraction': float(
                total_wind_shortcut_selections
                / max(1, total_wind_selections)
            ),
            'total_low_signal_avoidance_opportunities': int(
                total_low_signal_opportunities
            ),
            'total_low_signal_hazard_selections': int(
                total_low_signal_selections
            ),
            'total_low_signal_dominated_hazard_selections': int(
                total_low_signal_dominated_selections
            ),
            'total_low_signal_shortcut_hazard_selections': int(
                total_low_signal_shortcut_selections
            ),
            'aggregate_low_signal_avoidance_rate': float(
                1.0 - total_low_signal_selections
                / max(1, total_low_signal_opportunities)
            ),
            'aggregate_low_signal_dominated_avoidance_rate': float(
                1.0 - total_low_signal_dominated_selections
                / max(1, total_low_signal_opportunities)
            ),
            'aggregate_low_signal_rational_entry_fraction': float(
                total_low_signal_shortcut_selections
                / max(1, total_low_signal_selections)
            ),
            'mean_wind_exposure_rate': float(np.mean([
                record['wind_exposure_rate'] for record in per_episode
            ])),
            'mean_low_signal_exposure_rate': float(np.mean([
                record['low_signal_exposure_rate'] for record in per_episode
            ])),
            'mean_wind_progress_cells_per_entry': float(np.mean([
                record['wind_progress_cells_per_entry']
                for record in per_episode
            ])),
            'mean_low_signal_progress_cells_per_entry': float(np.mean([
                record['low_signal_progress_cells_per_entry']
                for record in per_episode
            ])),
            'collision_free_rate': float(np.mean([
                obstacle == 0 and agent == 0
                for obstacle, agent in zip(
                    obstacle_collisions, agent_collisions
                )
            ])),
            'mean_steps': float(np.mean(episode_lengths)),
            'reward_std': float(np.std(rewards)),
            'delivered_std': float(np.std(delivered)),
            'agent_collision_std': float(np.std(agent_collisions)),
            'patient_attention_entropy': (
                float(np.mean(patient_attention_entropy))
                if patient_attention_entropy else 0.0
            ),
            'patient_attention_max': (
                float(np.mean(patient_attention_max))
                if patient_attention_max else 0.0
            ),
            'patient_attention_mass_by_initial_weight': {
                str(weight): (
                    float(np.mean(patient_attention_mass_by_weight[weight]))
                    if patient_attention_mass_by_weight[weight] else 0.0
                )
                for weight in (1, 2, 3)
            },
            'patient_attention_enrichment_by_initial_weight': {
                str(weight): (
                    float(np.mean(
                        patient_attention_enrichment_by_weight[weight]
                    ))
                    if patient_attention_enrichment_by_weight[weight] else 0.0
                )
                for weight in (1, 2, 3)
            },
            'patient_attention_weighted_response_age': (
                float(np.mean(patient_attention_weighted_response_age))
                if patient_attention_weighted_response_age else 0.0
            ),
            'drone_attention_entropy': (
                float(np.mean(drone_attention_entropy))
                if drone_attention_entropy else 0.0
            ),
            'drone_attention_max': (
                float(np.mean(drone_attention_max))
                if drone_attention_max else 0.0
            ),
            'action_query_similarity': (
                float(np.mean(action_query_similarity))
                if action_query_similarity else 0.0
            ),
            'patient_attention_entropy_std': (
                float(np.std(patient_attention_entropy))
                if patient_attention_entropy else 0.0
            ),
            'drone_attention_entropy_std': (
                float(np.std(drone_attention_entropy))
                if drone_attention_entropy else 0.0
            ),
            'action_query_similarity_std': (
                float(np.std(action_query_similarity))
                if action_query_similarity else 0.0
            ),
            'exact_q_tie_fraction': (
                float(np.mean(exact_q_tie_fractions))
                if exact_q_tie_fractions else 0.0
            ),
            'q_value_dtype': 'torch.float32',
            'q_action_gap_by_phase': {
                phase: (
                    float(np.mean(gaps)) if gaps else 0.0
                )
                for phase, gaps in q_action_gaps_by_phase.items()
            },
            'total_action_counts': np.sum(
                [record['action_counts'] for record in per_episode], axis=0
            ).astype(int).tolist(),
            'total_phase_action_counts': {
                phase: np.sum([
                    record['phase_action_counts'][phase]
                    for record in per_episode
                ], axis=0).astype(int).tolist()
                for phase in ('rescue', 'landing', 'irrecoverable')
            },
            'termination_reason_counts': {
                reason: sum(
                    record['termination_reason'] == reason
                    for record in per_episode
                )
                for reason in sorted({
                    record['termination_reason'] for record in per_episode
                })
            },
            'per_episode': per_episode,
            'diagnostic_traces': diagnostic_traces,
        }
    finally:
        if was_training:
            ctde_agent.policy_net.train()
        random.setstate(python_random_state)
        np.random.set_state(numpy_random_state)
