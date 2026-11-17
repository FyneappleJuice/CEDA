"""Training episode tracking and metric collection."""
import hashlib
import json
import math
import numpy as np
import os
import platform
import torch
from datetime import datetime
from pathlib import Path

from . import config
from .config import (
    ACTION_DIM,
    ACTION_NAMES,
    AGENT_COLLISION_PENALTY,
    AGENT_ID_EMBED_DIM,
    APPLICATION_ACUITY_PRIORITY_THRESHOLD,
    APPLICATION_DELIVERY_SUCCESS_THRESHOLD,
    APPLICATION_LOWER_TRIAGE_FLOOR,
    APPLICATION_PRIORITY_FAIRNESS_THRESHOLD,
    APPLICATION_TRIAGE_ORDERING_THRESHOLD,
    APPLICATION_TRIAGE_RESPONSE_THRESHOLD,
    APPLICATION_TRIAGE_SUCCESS_THRESHOLD,
    ATTENTION_DIAGNOSTIC_INTERVAL,
    ATTENTION_HEADS,
    BATTERY_DEPLETION_PENALTY,
    BATTERY_DRAIN_AT_LANDING_ZONE,
    BATTERY_DRAIN_IN_WIND,
    BATTERY_DRAIN_PER_STEP,
    CLEAN_STEP_BONUS,
    CLOSENESS_PENALTY,
    COLLISION_PENALTY,
    CRITICAL_SURVIVAL_THRESHOLD_RANGE,
    CURRICULUM_EPSILON_DECAY_EPISODES,
    CURRICULUM_EPSILON_FLOOR,
    CURRICULUM_EPSILON_RESET,
    CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM,
    CURRICULUM_REQUIRED_PASSES,
    CURRICULUM_STAGES,
    DEAD_LANDING_PENALTY,
    DOMINATED_AGENT_CONFLICT_PENALTY,
    DOMINATED_OBSTACLE_SELECTION_PENALTY,
    DRONE_STATE_DIM,
    EARLY_LANDING_PENALTY,
    ENERGY_MARGIN_SHAPING_FACTOR,
    ENERGY_RETURN_TRIGGER_MARGIN,
    ENERGY_STANDBY_HOVER_PENALTY,
    ENERGY_USAGE_PENALTY_PER_UNIT,
    ENTITY_EMBED_DIM,
    EPSILON_END,
    EPSILON_END_STEP,
    EPSILON_MID,
    EPSILON_MID_STEP,
    EPSILON_START,
    EVALUATION_TRACE_EPISODES,
    EVALUATION_TRACE_MAX_RECORDS,
    EVENT_COLLISION,
    EVENT_DELIVERY,
    EVENT_HAZARD,
    EVENT_LANDING,
    EVENT_LANDING_PHASE,
    EVENT_OBSTACLE_COLLISION,
    EVENT_PRIORITY_MULTIPLIERS,
    EVENT_PROGRESS,
    EVENT_TERMINAL,
    FAIRNESS_OUTCOME_REWARD,
    FINAL_PATIENT_SPAWN_STEP,
    GAMMA,
    GLOBAL_EMBED_DIM,
    GOAL_REWARD,
    GRADIENT_CLIP,
    GRID_EMBED_DIM,
    GRID_SIZE,
    HAZARD_MAX_SAFE_DETOUR_RATIO,
    HAZARD_RECTANGLE_MAX_HEIGHT,
    HAZARD_RECTANGLE_MAX_WIDTH,
    HAZARD_RECTANGLE_MIN_HEIGHT,
    HAZARD_RECTANGLE_MIN_WIDTH,
    HAZARD_ROUTE_MAX_FRACTION,
    HAZARD_ROUTE_MIN_FRACTION,
    HOVER_PENALTY,
    LANDING_HOVER_PENALTY,
    LANDING_REWARD,
    LAND_WRONG_PENALTY,
    LEARNING_RATE,
    LOCAL_GRID_RADIUS,
    LOCAL_GRID_SIZE,
    LOCAL_TD_LOSS_WEIGHT,
    LOW_BATTERY_PENALTY,
    LOW_BATTERY_THRESHOLD,
    LOW_SIGNAL_APPEAR_INTERVAL,
    LOW_SIGNAL_DOMINATED_SELECTION_PENALTY,
    LOW_SIGNAL_ENTRY_PENALTY,
    LOW_SIGNAL_PENALTY,
    LOW_SIGNAL_SHORTCUT_SELECTION_PENALTY,
    MAX_BATTERY,
    MAX_PATIENTS,
    MAX_PATIENT_SPAWN_BATCH,
    MAX_PATIENT_TIMER,
    MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE,
    MIN_PATIENT_SPAWN_BATCH,
    MISSION_FAILURE_PENALTY,
    MISSION_STATE_DIM,
    MISSION_SUCCESS_REWARD,
    MIXER_EMBED_DIM,
    MIXER_MIN_RAW_WEIGHT,
    MODEL_VERSION,
    MOVEMENT_OFFSETS,
    NEW_PATIENT_SPAWN_INTERVAL,
    NUM_AGENTS,
    NUM_INITIAL_PATIENTS,
    NUM_LOW_SIGNAL_ZONE_RECTANGLES,
    NUM_OBSTACLES,
    NUM_WIND_ZONE_RECTANGLES,
    N_STEP,
    PATIENT_DEATH_PENALTY,
    PATIENT_SPAWN_INTERVAL_JITTER,
    PATIENT_STATE_DIM,
    PER_ALPHA,
    PER_BETA_END,
    PER_BETA_START,
    PER_PRIORITY_MAX,
    POST_DEPLETION_REMINDER_PENALTY,
    POST_DEPLETION_REMINDER_STEPS,
    PRIORITY_DEATH_PENALTY_GROWTH,
    PRIORITY_SERVICE_POTENTIAL_SCALE,
    REPLAY_LANDING_FRACTION,
    REPLAY_RESCUE_FRACTION,
    REPLAY_UNIFORM_FRACTION,
    RESCUE_OUTCOME_LINEAR_REWARD,
    RESCUE_OUTCOME_QUADRATIC_REWARD,
    RESPONSE_TIME_DELIVERY_REWARD,
    RESPONSE_WAIT_PENALTY_PER_PATIENT,
    RETURN_ENERGY_RISK_MULTIPLIER,
    REWARD_COMPONENT_NAMES,
    SAFE_RETURN_BASE_REWARD,
    SAFE_RETURN_BATTERY_BUFFER,
    SAFE_RETURN_QUALITY_REWARD,
    SAFE_RETURN_RESERVE_PENALTY,
    SELF_EMBED_DIM,
    SERIOUS_SURVIVAL_THRESHOLD_RANGE,
    SET_ATTENTION_BLOCKS,
    SHAPING_FACTOR,
    STEP_PENALTY,
    SURVIVAL_DECAY_RANGES,
    SURVIVAL_OFFSET_RANGES,
    TD_REWARD_SCALE,
    TRAIN_EVERY_STEPS,
    TRIAGE_CLASS_DELIVERY_TARGETS,
    TRIAGE_ORDERING_OUTCOME_REWARD,
    TRIAGE_RESPONSE_OUTCOME_REWARD,
    UPDATES_PER_TRAIN,
    WIND_APPEAR_INTERVAL,
    WIND_DOMINATED_SELECTION_PENALTY,
    WIND_ENTRY_PENALTY,
    WIND_MOVEMENT_FAILURE_PROB,
    WIND_PENALTY,
    WIND_SHORTCUT_SELECTION_PENALTY,
)
from .utils import get_peak_rss_mb


# Parallel episode collection
class TrainingEpisodeTracker:

    def __init__(self, env, curriculum_stage, selection_probability):
        self.curriculum_stage = int(curriculum_stage)
        self.selection_probability = float(selection_probability)
        self.obstacles = set(env.obstacles)
        self.total_reward = 0.0
        self.steps = 0
        self.local_rewards = np.zeros(NUM_AGENTS, dtype=np.float64)
        self.local_potential_rewards = np.zeros(NUM_AGENTS, dtype=np.float64)
        self.wind_entries = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.wind_exposure_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.wind_exits = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.wind_failures = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.low_signal_entries = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.low_signal_exposure_steps = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.low_signal_exits = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.low_signal_failures = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.operational_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.movement_actions = 0
        self.wind_command_attempts = 0
        self.low_signal_command_attempts = 0
        self.wind_avoidance_opportunities = 0
        self.wind_hazard_selections = 0
        self.wind_dominated_hazard_selections = 0
        self.wind_shortcut_hazard_selections = 0
        self.low_signal_avoidance_opportunities = 0
        self.low_signal_hazard_selections = 0
        self.low_signal_dominated_hazard_selections = 0
        self.low_signal_shortcut_hazard_selections = 0
        self.wind_entry_progress_cells = 0.0
        self.low_signal_entry_progress_cells = 0.0
        self.wind_zone_refreshes = 0
        self.low_signal_zone_refreshes = 0
        self.wind_refresh_onsets = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.low_signal_refresh_onsets = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.deliveries_by_agent = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.obstacle_collisions_by_agent = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.agent_collisions_by_agent = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.action_counts = np.zeros(
            (NUM_AGENTS, ACTION_DIM), dtype=np.int64
        )
        self.unconstrained_action_counts = np.zeros(
            (NUM_AGENTS, ACTION_DIM), dtype=np.int64
        )
        self.unconstrained_obstacle_preferences = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.unconstrained_boundary_preferences = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.unconstrained_occupied_cell_preferences = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.phase_action_counts = {
            phase: np.zeros((NUM_AGENTS, ACTION_DIM), dtype=np.int64)
            for phase in ('rescue', 'landing', 'irrecoverable')
        }
        self.phase_steps = {'rescue': 0, 'landing': 0, 'irrecoverable': 0}
        self.reward_components = {
            name: 0.0 for name in REWARD_COMPONENT_NAMES
        }
        self.phase_reward_components = {
            phase: {name: 0.0 for name in REWARD_COMPONENT_NAMES}
            for phase in ('rescue', 'landing', 'irrecoverable')
        }
        self.obstacle_collisions = 0
        self.agent_collisions = 0
        self.same_destination_collisions = 0
        self.head_on_collisions = 0
        self.collision_steps = 0
        self.obstacle_collision_steps = 0
        self.rescue_collisions = 0
        self.landing_collisions = 0
        self.obstacle_opportunities = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.obstacle_actions_selected = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.dominated_obstacle_selections = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.dominated_agent_conflict_selections = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.maximum_collision_streak = 0
        self.maximum_agent_collision_streak = 0
        self.maximum_obstacle_collision_streak = 0
        self.minimum_agent_distance = 2 * GRID_SIZE
        self.valid_action_counts = []
        self.patient_events = []
        self.landing_events = []
        self.landing_zone_arrivals = []
        self.landing_zone_departures = []
        self.obstacle_collision_events = []
        self.battery_depletion_events = []
        self.dead_landing_events = []
        self.death_penalty_applications = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.death_reminder_penalty_applications = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.battery_drain = np.zeros(NUM_AGENTS, dtype=np.float64)
        self.wind_battery_drain = np.zeros(NUM_AGENTS, dtype=np.float64)
        self.landing_standby_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.energy_return_mode_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.energy_return_progress_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.energy_return_regress_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.energy_return_activations = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.previous_energy_return_flags = np.zeros(
            NUM_AGENTS, dtype=np.int64
        )
        self.energy_margin_delta = np.zeros(NUM_AGENTS, dtype=np.float64)
        self.reserve_violation_steps = np.zeros(NUM_AGENTS, dtype=np.int64)
        self.minimum_safe_return_margin = np.full(
            NUM_AGENTS, np.inf, dtype=np.float64
        )
        self.potential_deltas = []
        self.raw_potential_changes = []
        self.inference_latency_ms = []
        self.environment_latency_ms = []
        self.training_update_latency_ms = []
        self.initial_distances = list(env.curriculum_initial_distances)

    def record_step(self, state, actions, step_data, inference_latency_ms,
                    unconstrained_actions=None):
        self.steps += 1
        self.total_reward += float(step_data['team_reward'])
        self.inference_latency_ms.append(float(inference_latency_ms))
        self.environment_latency_ms.append(float(
            step_data['environment_step_latency_ms']
        ))
        self.valid_action_counts.extend(
            state['action_masks'].sum(axis=1).tolist()
        )
        for agent_index, action in enumerate(actions):
            self.action_counts[agent_index, action] += 1
            self.phase_action_counts[
                step_data['phase_before']
            ][agent_index, action] += 1
            if not state['drones'][agent_index, 3] \
                    and not state['drones'][agent_index, 4]:
                self.operational_steps[agent_index] += 1
        if unconstrained_actions is not None:
            positions = [
                (
                    int(round(drone[0] * GRID_SIZE)),
                    int(round(drone[1] * GRID_SIZE)),
                )
                for drone in state['drones']
            ]
            for agent_index, raw_action in enumerate(unconstrained_actions):
                self.unconstrained_action_counts[
                    agent_index, raw_action
                ] += 1
                if raw_action >= len(MOVEMENT_OFFSETS):
                    continue
                dx, dy = MOVEMENT_OFFSETS[raw_action]
                candidate = (
                    positions[agent_index][0] + dx,
                    positions[agent_index][1] + dy,
                )
                if candidate in self.obstacles:
                    self.unconstrained_obstacle_preferences[agent_index] += 1
                elif not (
                    0 <= candidate[0] < GRID_SIZE
                    and 0 <= candidate[1] < GRID_SIZE
                ):
                    self.unconstrained_boundary_preferences[agent_index] += 1
                elif candidate in {
                    position for other_index, position in enumerate(positions)
                    if other_index != agent_index
                }:
                    self.unconstrained_occupied_cell_preferences[
                        agent_index
                    ] += 1
        self.phase_steps[step_data['phase_before']] += 1
        self.local_rewards += np.asarray(
            step_data['local_rewards'], dtype=np.float64
        )
        self.local_potential_rewards += np.asarray(
            step_data['local_potential_rewards'], dtype=np.float64
        )
        self.wind_entries += np.asarray(
            step_data['wind_entries'], dtype=np.int64
        )
        self.wind_exposure_steps += np.asarray(
            step_data['wind_exposure_steps'], dtype=np.int64
        )
        self.wind_exits += np.asarray(
            step_data['wind_exits'], dtype=np.int64
        )
        self.wind_failures += np.asarray(
            step_data['wind_failures'], dtype=np.int64
        )
        step_battery_drain = np.asarray(
            step_data['battery_drain_by_agent'], dtype=np.float64
        )
        self.battery_drain += step_battery_drain
        self.wind_battery_drain += np.asarray(
            step_data['wind_battery_drain_by_agent'], dtype=np.float64
        )
        self.landing_standby_steps += np.asarray(
            step_data['landing_standby_steps'], dtype=np.int64
        )
        energy_return_flags = np.asarray(
            step_data['energy_return_mode_flags'], dtype=np.int64
        )
        self.energy_return_mode_steps += energy_return_flags
        self.energy_return_progress_steps += np.asarray(
            step_data['energy_return_progress_flags'], dtype=np.int64
        )
        self.energy_return_regress_steps += np.asarray(
            step_data['energy_return_regress_flags'], dtype=np.int64
        )
        self.energy_return_activations += (
            (energy_return_flags > 0)
            & (self.previous_energy_return_flags == 0)
        ).astype(np.int64)
        self.previous_energy_return_flags = energy_return_flags
        self.energy_margin_delta += np.asarray(
            step_data['energy_margin_delta_by_agent'], dtype=np.float64
        )
        self.reserve_violation_steps += np.asarray(
            step_data['reserve_violation_flags'], dtype=np.int64
        )
        operational_mask = step_battery_drain > 0.0
        safe_return_margins = np.asarray(
            step_data['safe_return_margin_after'], dtype=np.float64
        )
        self.minimum_safe_return_margin[operational_mask] = np.minimum(
            self.minimum_safe_return_margin[operational_mask],
            safe_return_margins[operational_mask],
        )
        self.low_signal_entries += np.asarray(
            step_data['low_signal_entries'], dtype=np.int64
        )
        self.low_signal_exposure_steps += np.asarray(
            step_data['low_signal_exposure_steps'], dtype=np.int64
        )
        self.low_signal_exits += np.asarray(
            step_data['low_signal_exits'], dtype=np.int64
        )
        self.low_signal_failures += np.asarray(
            step_data['low_signal_failures'], dtype=np.int64
        )
        self.movement_actions += int(step_data['movement_actions'])
        self.wind_command_attempts += int(step_data['wind_command_attempts'])
        self.low_signal_command_attempts += int(
            step_data['low_signal_command_attempts']
        )
        self.wind_avoidance_opportunities += int(
            step_data['wind_avoidance_opportunities']
        )
        self.wind_hazard_selections += int(
            step_data['wind_hazard_selections']
        )
        self.wind_dominated_hazard_selections += int(
            step_data['wind_dominated_hazard_selections']
        )
        self.wind_shortcut_hazard_selections += int(
            step_data['wind_shortcut_hazard_selections']
        )
        self.low_signal_avoidance_opportunities += int(
            step_data['low_signal_avoidance_opportunities']
        )
        self.low_signal_hazard_selections += int(
            step_data['low_signal_hazard_selections']
        )
        self.low_signal_dominated_hazard_selections += int(
            step_data['low_signal_dominated_hazard_selections']
        )
        self.low_signal_shortcut_hazard_selections += int(
            step_data['low_signal_shortcut_hazard_selections']
        )
        self.wind_entry_progress_cells += float(
            step_data['wind_entry_progress_cells']
        )
        self.low_signal_entry_progress_cells += float(
            step_data['low_signal_entry_progress_cells']
        )
        self.wind_zone_refreshes += int(step_data['wind_zone_refreshed'])
        self.low_signal_zone_refreshes += int(
            step_data['low_signal_zone_refreshed']
        )
        self.wind_refresh_onsets += np.asarray(
            step_data['wind_refresh_onset_agents'], dtype=np.int64
        )
        self.low_signal_refresh_onsets += np.asarray(
            step_data['low_signal_refresh_onset_agents'], dtype=np.int64
        )
        self.obstacle_collisions += int(step_data['obstacle_collisions'])
        self.agent_collisions += int(step_data['agent_collisions'])
        self.obstacle_collision_steps += int(
            step_data['obstacle_collisions'] > 0
        )
        self.collision_steps += int(step_data['agent_collisions'] > 0)
        self.same_destination_collisions += int(
            step_data['same_destination_collisions']
        )
        self.head_on_collisions += int(step_data['head_on_collisions'])
        self.obstacle_opportunities += np.asarray(
            step_data['obstacle_action_opportunities'], dtype=np.int64
        )
        self.obstacle_actions_selected += np.asarray(
            step_data['obstacle_action_selected'], dtype=np.int64
        )
        self.dominated_obstacle_selections += np.asarray(
            step_data['dominated_obstacle_selections'], dtype=np.int64
        )
        self.dominated_agent_conflict_selections += np.asarray(
            step_data['dominated_agent_conflict_selections'], dtype=np.int64
        )
        self.obstacle_collisions_by_agent += np.asarray(
            step_data['obstacle_collision_flags'], dtype=np.int64
        )
        self.agent_collisions_by_agent += np.asarray(
            step_data['agent_collision_flags'], dtype=np.int64
        )
        if step_data['phase_before'] == 'rescue':
            self.rescue_collisions += int(step_data['agent_collisions'])
        elif step_data['phase_before'] == 'landing':
            self.landing_collisions += int(step_data['agent_collisions'])
        self.maximum_collision_streak = max(
            self.maximum_collision_streak, step_data['max_collision_streak']
        )
        self.maximum_agent_collision_streak = max(
            self.maximum_agent_collision_streak,
            step_data['max_agent_collision_streak']
        )
        self.maximum_obstacle_collision_streak = max(
            self.maximum_obstacle_collision_streak,
            step_data['max_obstacle_collision_streak']
        )
        if step_data['minimum_agent_distance'] >= 0:
            self.minimum_agent_distance = min(
                self.minimum_agent_distance, step_data['minimum_agent_distance']
            )
        for event in step_data['patient_delivery_events']:
            self.deliveries_by_agent[event['agent']] += 1
            self.patient_events.append({'type': 'delivery', **event})
        self.patient_events.extend(
            {'type': 'death', **event}
            for event in step_data['patient_death_events']
        )
        self.patient_events.extend(
            {'type': 'triage_escalation', **event}
            for event in step_data['patient_weight_escalation_events']
        )
        self.patient_events.extend({
            'type': 'spawn', 'patient': patient_index,
            'step': self.steps,
        } for patient_index in step_data['patient_spawn_events'])
        self.landing_events.extend(step_data['landing_events'])
        self.landing_zone_arrivals.extend(
            step_data['landing_zone_arrival_events']
        )
        self.landing_zone_departures.extend(
            step_data['landing_zone_departure_events']
        )
        remaining_obstacle_event_slots = max(
            0,
            MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE
            - len(self.obstacle_collision_events),
        )
        if remaining_obstacle_event_slots:
            self.obstacle_collision_events.extend(
                step_data['obstacle_collision_events'][
                    :remaining_obstacle_event_slots
                ]
            )
        self.battery_depletion_events.extend(
            step_data['battery_depletion_events']
        )
        self.dead_landing_events.extend(step_data['dead_landing_events'])
        self.death_penalty_applications += np.asarray(
            step_data['death_penalty_applications'], dtype=np.int64
        )
        self.death_reminder_penalty_applications += np.asarray(
            step_data['death_reminder_penalty_applications'], dtype=np.int64
        )
        self.potential_deltas.append(float(step_data['potential_delta']))
        self.raw_potential_changes.append(float(
            step_data['raw_potential_change']
        ))
        for name, value in step_data['reward_components'].items():
            self.reward_components[name] += float(value)
            self.phase_reward_components[
                step_data['phase_before']
            ][name] += float(value)

    @staticmethod
    def triage_metrics(env):
        result = dict(env.mission_outcome_metrics())
        result['weighted_delivery_score'] = result['weighted_delivered']
        result['max_possible_weighted_score'] = result['weighted_spawned']
        return result

    def finish(self, env, global_step, learner_steps, device):
        outcome = env.mission_outcome_metrics()
        diagnostics = {
            'episode_mode': env.episode_mode,
            'curriculum_stage': self.curriculum_stage,
            'curriculum_stage_name': env.curriculum_stage_name,
            'curriculum_selection_probability': self.selection_probability,
            'curriculum_max_distance': int(env.curriculum_max_distance),
            'curriculum_max_landing_distance': int(
                env.curriculum_max_landing_distance
            ),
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
            'termination_reason': env.termination_reason,
            'mission_outcome': outcome,
            'rescue_success': bool(env.rescue_success()),
            'perfect_rescue': bool(env.perfect_rescue()),
            'safe_return_complete': bool(env.safe_return_complete()),
            'landing_deadline_step': env.landing_deadline,
            'landing_completion_step': env.landing_completion_step,
            'start_positions': [list(value) for value in env.start_positions],
            'patient_positions': [list(value) for value in env.patient_positions],
            'landing_zones': [list(value) for value in env.landing_zones],
            'initial_landing_distances': self.initial_distances,
            'deliveries_by_agent': self.deliveries_by_agent.tolist(),
            'local_reward_totals': self.local_rewards.tolist(),
            'local_potential_reward_totals': self.local_potential_rewards.tolist(),
            'local_reward_sum_error': float(
                self.local_rewards.sum() - self.total_reward
            ),
            'action_counts': self.action_counts.tolist(),
            'unconstrained_action_counts': (
                self.unconstrained_action_counts.tolist()
            ),
            'unconstrained_obstacle_preferences_by_agent': (
                self.unconstrained_obstacle_preferences.tolist()
            ),
            'unconstrained_boundary_preferences_by_agent': (
                self.unconstrained_boundary_preferences.tolist()
            ),
            'unconstrained_occupied_cell_preferences_by_agent': (
                self.unconstrained_occupied_cell_preferences.tolist()
            ),
            'phase_action_counts': {
                phase: values.tolist()
                for phase, values in self.phase_action_counts.items()
            },
            'phase_steps': dict(self.phase_steps),
            'reward_components_by_phase': self.phase_reward_components,
            'obstacle_action_opportunities_by_agent': (
                self.obstacle_opportunities.tolist()
            ),
            'obstacle_actions_selected_by_agent': (
                self.obstacle_actions_selected.tolist()
            ),
            'dominated_obstacle_selections_by_agent': (
                self.dominated_obstacle_selections.tolist()
            ),
            'dominated_agent_conflict_selections_by_agent': (
                self.dominated_agent_conflict_selections.tolist()
            ),
            'obstacle_collisions_by_agent': (
                self.obstacle_collisions_by_agent.tolist()
            ),
            'agent_collisions_by_agent': self.agent_collisions_by_agent.tolist(),
            'same_destination_collisions': self.same_destination_collisions,
            'head_on_collisions': self.head_on_collisions,
            'collision_steps': self.collision_steps,
            'obstacle_collision_steps': self.obstacle_collision_steps,
            'rescue_collisions': self.rescue_collisions,
            'landing_collisions': self.landing_collisions,
            'maximum_collision_streak': self.maximum_collision_streak,
            'maximum_agent_collision_streak': self.maximum_agent_collision_streak,
            'maximum_obstacle_collision_streak': (
                self.maximum_obstacle_collision_streak
            ),
            'minimum_agent_distance': (
                self.minimum_agent_distance
                if self.minimum_agent_distance < 2 * GRID_SIZE else -1
            ),
            'mean_valid_actions': float(np.mean(self.valid_action_counts)),
            'minimum_valid_actions': int(min(self.valid_action_counts)),
            'wind_entries_by_agent': self.wind_entries.tolist(),
            'wind_exposure_steps_by_agent': (
                self.wind_exposure_steps.tolist()
            ),
            'wind_exits_by_agent': self.wind_exits.tolist(),
            'wind_failures_by_agent': self.wind_failures.tolist(),
            'low_signal_entries_by_agent': self.low_signal_entries.tolist(),
            'low_signal_exposure_steps_by_agent': (
                self.low_signal_exposure_steps.tolist()
            ),
            'low_signal_exits_by_agent': self.low_signal_exits.tolist(),
            'low_signal_failures_by_agent': self.low_signal_failures.tolist(),
            'operational_steps_by_agent': self.operational_steps.tolist(),
            'operational_agent_steps': int(self.operational_steps.sum()),
            'movement_actions': int(self.movement_actions),
            'wind_command_attempts': int(self.wind_command_attempts),
            'low_signal_command_attempts': int(
                self.low_signal_command_attempts
            ),
            'obstacle_collision_rate_per_operational_step': float(
                self.obstacle_collisions / max(1, self.operational_steps.sum())
            ),
            'agent_collision_rate_per_operational_step': float(
                self.agent_collisions / max(1, self.operational_steps.sum())
            ),
            'wind_exposure_rate': float(
                self.wind_exposure_steps.sum()
                / max(1, self.operational_steps.sum())
            ),
            'wind_failure_rate': float(
                self.wind_failures.sum() / max(1, self.wind_command_attempts)
            ),
            'low_signal_exposure_rate': float(
                self.low_signal_exposure_steps.sum()
                / max(1, self.operational_steps.sum())
            ),
            'low_signal_failure_rate': float(
                self.low_signal_failures.sum()
                / max(1, self.low_signal_command_attempts)
            ),
            'wind_avoidance_opportunities': int(
                self.wind_avoidance_opportunities
            ),
            'wind_hazard_selections': int(self.wind_hazard_selections),
            'wind_dominated_hazard_selections': int(
                self.wind_dominated_hazard_selections
            ),
            'wind_shortcut_hazard_selections': int(
                self.wind_shortcut_hazard_selections
            ),
            'wind_avoidance_rate': float(
                1.0 - self.wind_hazard_selections
                / max(1, self.wind_avoidance_opportunities)
            ),
            'wind_dominated_avoidance_rate': float(
                1.0 - self.wind_dominated_hazard_selections
                / max(1, self.wind_avoidance_opportunities)
            ),
            'wind_rational_entry_fraction': float(
                self.wind_shortcut_hazard_selections
                / max(1, self.wind_hazard_selections)
            ),
            'low_signal_avoidance_opportunities': int(
                self.low_signal_avoidance_opportunities
            ),
            'low_signal_hazard_selections': int(
                self.low_signal_hazard_selections
            ),
            'low_signal_dominated_hazard_selections': int(
                self.low_signal_dominated_hazard_selections
            ),
            'low_signal_shortcut_hazard_selections': int(
                self.low_signal_shortcut_hazard_selections
            ),
            'low_signal_avoidance_rate': float(
                1.0 - self.low_signal_hazard_selections
                / max(1, self.low_signal_avoidance_opportunities)
            ),
            'low_signal_dominated_avoidance_rate': float(
                1.0 - self.low_signal_dominated_hazard_selections
                / max(1, self.low_signal_avoidance_opportunities)
            ),
            'low_signal_rational_entry_fraction': float(
                self.low_signal_shortcut_hazard_selections
                / max(1, self.low_signal_hazard_selections)
            ),
            'wind_entry_progress_cells': float(
                self.wind_entry_progress_cells
            ),
            'low_signal_entry_progress_cells': float(
                self.low_signal_entry_progress_cells
            ),
            'wind_progress_cells_per_entry': float(
                self.wind_entry_progress_cells
                / max(1, self.wind_entries.sum())
            ),
            'low_signal_progress_cells_per_entry': float(
                self.low_signal_entry_progress_cells
                / max(1, self.low_signal_entries.sum())
            ),
            'wind_zone_refreshes': int(self.wind_zone_refreshes),
            'low_signal_zone_refreshes': int(
                self.low_signal_zone_refreshes
            ),
            'wind_refresh_onsets_by_agent': (
                self.wind_refresh_onsets.tolist()
            ),
            'low_signal_refresh_onsets_by_agent': (
                self.low_signal_refresh_onsets.tolist()
            ),
            'patient_events': self.patient_events,
            'landing_events': self.landing_events,
            'landing_zone_arrival_events': self.landing_zone_arrivals,
            'landing_zone_departure_events': self.landing_zone_departures,
            'obstacle_collision_events': self.obstacle_collision_events,
            'battery_depletion_events': self.battery_depletion_events,
            'dead_landing_events': self.dead_landing_events,
            'death_penalty_applications_by_agent': (
                self.death_penalty_applications.tolist()
            ),
            'death_reminder_penalty_applications_by_agent': (
                self.death_reminder_penalty_applications.tolist()
            ),
            'battery_drain_by_agent': self.battery_drain.tolist(),
            'wind_battery_drain_by_agent': self.wind_battery_drain.tolist(),
            'landing_standby_steps_by_agent': (
                self.landing_standby_steps.tolist()
            ),
            'energy_return_mode_steps_by_agent': (
                self.energy_return_mode_steps.tolist()
            ),
            'energy_return_progress_steps_by_agent': (
                self.energy_return_progress_steps.tolist()
            ),
            'energy_return_regress_steps_by_agent': (
                self.energy_return_regress_steps.tolist()
            ),
            'energy_return_activations_by_agent': (
                self.energy_return_activations.tolist()
            ),
            'energy_margin_delta_by_agent': self.energy_margin_delta.tolist(),
            'reserve_violation_steps_by_agent': (
                self.reserve_violation_steps.tolist()
            ),
            'minimum_safe_return_margin_by_agent': [
                float(value) if math.isfinite(value) else 0.0
                for value in self.minimum_safe_return_margin
            ],
            'total_battery_drain': float(self.battery_drain.sum()),
            'total_wind_battery_drain': float(
                self.wind_battery_drain.sum()
            ),
            'wind_energy_fraction': float(
                self.wind_battery_drain.sum()
                / max(1e-8, self.battery_drain.sum())
            ),
            'battery_units_per_delivery': float(
                self.battery_drain.sum()
                / max(1, outcome['delivered_count'])
            ),
            'weighted_deliveries_per_battery_unit': float(
                outcome['weighted_delivered']
                / max(1e-8, self.battery_drain.sum())
            ),
            'energy_return_mode_fraction': float(
                self.energy_return_mode_steps.sum()
                / max(1, self.operational_steps.sum())
            ),
            'energy_return_progress_rate': float(
                self.energy_return_progress_steps.sum()
                / max(1, self.energy_return_mode_steps.sum())
            ),
            'energy_return_regress_rate': float(
                self.energy_return_regress_steps.sum()
                / max(1, self.energy_return_mode_steps.sum())
            ),
            'energy_return_success_rate': float(
                sum(
                    self.energy_return_activations[agent_index] > 0
                    and env.landed[agent_index]
                    for agent_index in range(NUM_AGENTS)
                ) / max(
                    1,
                    sum(self.energy_return_activations > 0),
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
                self.reserve_violation_steps.sum()
                / max(1, self.operational_steps.sum())
            ),
            'potential_delta_mean': float(np.mean(self.potential_deltas)),
            'potential_delta_min': float(np.min(self.potential_deltas)),
            'potential_delta_max': float(np.max(self.potential_deltas)),
            'raw_potential_change_mean': float(np.mean(
                self.raw_potential_changes
            )),
            'agent_path_lengths': list(env.agent_path_lengths),
            'agent_unique_cells': [
                len(positions) for positions in env.agent_unique_positions
            ],
            'patient_spawn_steps': list(env.patient_spawn_steps),
            'patient_resolution_steps': list(env.patient_resolution_steps),
            'patient_initial_timers': list(env.patient_initial_timers),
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
            'patient_delivery_agents': list(env.patient_delivery_agents),
            'initial_patient_weights': list(env.initial_patient_weights),
            'final_patient_weights': list(env.patient_weights),
            'patient_survival_probabilities': [
                float(value) for value in env.patient_survival_probabilities
            ],
            'patient_decay_rates': [
                float(value) for value in env.patient_decay_rates
            ],
            'patient_survival_offsets': [
                float(value) for value in env.patient_survival_offsets
            ],
            'patient_serious_thresholds': [
                float(value) for value in env.patient_serious_thresholds
            ],
            'patient_critical_thresholds': [
                float(value) for value in env.patient_critical_thresholds
            ],
            'wind_rectangles': [list(value) for value in env.wind_rectangles],
            'low_signal_rectangles': [
                list(value) for value in env.low_signal_rectangles
            ],
            'hazard_route_challenges': [
                dict(value) for value in env.hazard_route_challenges
            ],
            'triage_service_state': env.triage_service_state(),
            'final_batteries': [float(value) for value in env.batteries],
            'final_landed': [bool(value) for value in env.landed],
            'final_battery_depleted': [
                bool(value) for value in env.battery_depleted
            ],
            'final_drone_died': [
                bool(value) for value in env.drone_died
            ],
            'global_step': int(global_step),
            'learner_steps': int(learner_steps),
            'gpu_memory_allocated_mb': (
                float(torch.cuda.memory_allocated(device) / (1024.0 ** 2))
                if device.type == 'cuda' else 0.0
            ),
        }
        complexity = {
            'inference_latency_ms': float(np.mean(self.inference_latency_ms)),
            'environment_step_latency_ms': float(np.mean(
                self.environment_latency_ms
            )),
            'training_update_latency_ms': (
                float(np.mean(self.training_update_latency_ms))
                if self.training_update_latency_ms else 0.0
            ),
            'total_decision_latency_ms': float(
                np.mean(self.inference_latency_ms)
                + np.mean(self.environment_latency_ms)
            ),
            'process_rss_mb': float(get_peak_rss_mb()),
        }
        return {
            'total_reward': self.total_reward,
            'success': bool(
                env.episode_mode == 'full_mission' and env.mission_success()
            ),
            'curriculum_success': bool(
                env.episode_mode != 'full_mission' and env.mission_success()
            ),
            'agent_delivered': (self.deliveries_by_agent > 0).tolist(),
            'patients_delivered_count': int(sum(
                env.patients_actually_delivered[:env.episode_max_patients]
            )),
            'patients_died_count': int(sum(
                env.patients_died[:env.episode_max_patients]
            )),
            'patients_spawned_count': int(sum(
                env.patient_active[:env.episode_max_patients]
            )),
            'triage_data': self.triage_metrics(env),
            'complexity_data': complexity,
            'episode_diagnostics': diagnostics,
        }


# Training metrics
class Data_Collection:
    def __init__(self):
        self.episodes                  = []
        self.total_rewards             = []
        self.success_rate              = []          
        self.patients_delivered_counts = []         
        self.patients_died_counts      = []
        self.patients_spawned_counts   = []
        self.steps_per_episode         = []
        self.collisions_obstacles      = []
        self.collisions_agents         = []
        self.epsilon_values            = []
        self.episode_modes             = []
        self.curriculum_success_rate   = []
        self.curriculum_max_distances  = []
        self.curriculum_max_landing_distances = []
        self.curriculum_initial_distances = []
        self.curriculum_start_steps    = []
        self.qmix_losses               = []
        self.q_total_values            = []
        self.local_q_values            = []
        self.gradient_norms            = []
        self.absolute_td_errors         = []
        self.mean_importance_weights    = []
        self.gradient_clip_fractions    = []
        self.replay_sizes              = []
        self.replay_max_priorities      = []
        self.per_beta_values           = []
        self.reward_component_names = list(REWARD_COMPONENT_NAMES)
        self.reward_components = {
            name: [] for name in self.reward_component_names
        }

        
        
        for agent_index in range(NUM_AGENTS):
            setattr(self, f'agent_{agent_index}_delivered', [])
            setattr(self, f'agent_{agent_index}_landed', [])
            setattr(self, f'wind_entries_agent{agent_index}', [])
            setattr(self, f'low_signal_entries_agent{agent_index}', [])
            setattr(self, f'battery_remaining_agent{agent_index}', [])

        
        
        
        self.delivered_w1              = []   
        self.delivered_w2              = []   
        self.delivered_w3              = []   
        self.died_w1                   = []   
        self.died_w2                   = []
        self.died_w3                   = []
        
        
        
        self.weighted_delivery_score   = []
        self.max_possible_weighted_score = []
        self.triage_efficiency         = []
        self.lower_triage_delivery_floor = []
        self.acuity_priority_score     = []
        self.class_delivery_jain_fairness = []
        self.priority_normalized_jain_fairness = []
        self.priority_target_attainment = []
        self.priority_fairness_attainment = []
        self.triage_delivery_ordering_score = []
        self.triage_delivery_rate_ordering_score = []
        self.triage_response_time_ordering_score = []
        self.triage_response_tiebreak_pairs = []
        self.high_vs_low_response_advantage = []
        self.w3_vs_w1_response_advantage_steps = []
        self.w3_before_w1_response_fraction = []
        self.mean_delivered_response_time = []
        self.mean_response_ratio_w1 = []
        self.mean_response_ratio_w2 = []
        self.mean_response_ratio_w3 = []
        for weight in (1, 2, 3):
            setattr(self, f'mean_response_time_w{weight}', [])
            setattr(self, f'median_response_time_w{weight}', [])
            setattr(self, f'p90_response_time_w{weight}', [])
            setattr(self, f'first_response_time_w{weight}', [])

        
        
        
        self.inference_latency_ms       = []
        self.environment_step_latency_ms = []
        self.training_update_latency_ms = []
        self.total_decision_latency_ms  = []
        self.process_rss_mb             = []
        self.complexity_summary         = {}
        self.evaluation_history         = []
        self.episode_diagnostics        = []
        self.learning_diagnostics       = {}
        self.run_configuration          = {}

    def log_episode(self, episode, total_reward, success,
                    agent_delivered, patients_delivered_count, patients_died_count,
                    patients_spawned_count, landed, steps, collisions_obs, collisions_ag,
                    wind_entries, low_signal_entries, epsilon, batteries,
                    triage_data, complexity_data, learning_data,
                    reward_component_totals, episode_diagnostics,
                    episode_mode="full_mission", curriculum_max_distance=0,
                    curriculum_max_landing_distance=0,
                    curriculum_initial_distances=None,
                    curriculum_success=False, curriculum_start_step=0):
        self.episodes.append(episode)
        self.total_rewards.append(total_reward)
        self.success_rate.append(1 if success else 0)
        self.patients_delivered_counts.append(patients_delivered_count)
        self.patients_died_counts.append(patients_died_count)
        self.patients_spawned_counts.append(patients_spawned_count)
        self.steps_per_episode.append(steps)
        self.collisions_obstacles.append(collisions_obs)
        self.collisions_agents.append(collisions_ag)
        self.episode_modes.append(str(episode_mode))
        self.curriculum_success_rate.append(
            1 if str(episode_mode).startswith("curriculum_stage_")
            and curriculum_success else 0
        )
        self.curriculum_max_distances.append(int(curriculum_max_distance))
        self.curriculum_max_landing_distances.append(
            int(curriculum_max_landing_distance)
        )
        self.curriculum_initial_distances.append(list(
            curriculum_initial_distances or [0] * NUM_AGENTS
        ))
        self.curriculum_start_steps.append(int(curriculum_start_step))
        for agent_index in range(NUM_AGENTS):
            getattr(self, f'agent_{agent_index}_delivered').append(
                1 if agent_delivered[agent_index] else 0
            )
            getattr(self, f'agent_{agent_index}_landed').append(
                1 if landed[agent_index] else 0
            )
            getattr(self, f'wind_entries_agent{agent_index}').append(
                wind_entries[agent_index]
            )
            getattr(self, f'low_signal_entries_agent{agent_index}').append(
                low_signal_entries[agent_index]
            )
            getattr(self, f'battery_remaining_agent{agent_index}').append(
                batteries[agent_index]
            )
        self.epsilon_values.append(epsilon)
        self.delivered_w1.append(triage_data['delivered_w1'])
        self.delivered_w2.append(triage_data['delivered_w2'])
        self.delivered_w3.append(triage_data['delivered_w3'])
        self.died_w1.append(triage_data['died_w1'])
        self.died_w2.append(triage_data['died_w2'])
        self.died_w3.append(triage_data['died_w3'])
        self.weighted_delivery_score.append(triage_data['weighted_delivery_score'])
        self.max_possible_weighted_score.append(triage_data['max_possible_weighted_score'])
        self.triage_efficiency.append(triage_data['triage_efficiency'])
        self.lower_triage_delivery_floor.append(
            triage_data['lower_triage_delivery_floor']
        )
        self.acuity_priority_score.append(
            triage_data['acuity_priority_score']
        )
        self.class_delivery_jain_fairness.append(
            triage_data['class_delivery_jain_fairness']
        )
        self.priority_normalized_jain_fairness.append(
            triage_data['priority_normalized_jain_fairness']
        )
        self.priority_target_attainment.append(
            triage_data['priority_target_attainment']
        )
        self.priority_fairness_attainment.append(
            triage_data['priority_fairness_attainment']
        )
        self.triage_delivery_ordering_score.append(
            triage_data['triage_delivery_ordering_score']
        )
        self.triage_delivery_rate_ordering_score.append(
            triage_data['triage_delivery_rate_ordering_score']
        )
        self.triage_response_time_ordering_score.append(
            triage_data['triage_response_time_ordering_score']
        )
        self.triage_response_tiebreak_pairs.append(
            triage_data['triage_response_tiebreak_pairs']
        )
        self.high_vs_low_response_advantage.append(
            triage_data['high_vs_low_response_advantage']
        )
        self.w3_vs_w1_response_advantage_steps.append(
            triage_data['w3_vs_w1_response_advantage_steps']
        )
        self.w3_before_w1_response_fraction.append(
            triage_data['w3_before_w1_response_fraction']
        )
        self.mean_delivered_response_time.append(
            triage_data['mean_delivered_response_time']
        )
        for weight in (1, 2, 3):
            getattr(self, f'mean_response_ratio_w{weight}').append(
                triage_data[f'mean_response_ratio_w{weight}']
            )
            for statistic in (
                    'mean', 'median', 'p90', 'first'):
                getattr(
                    self, f'{statistic}_response_time_w{weight}'
                ).append(
                    triage_data[
                        f'{statistic}_response_time_w{weight}'
                    ]
                )
        self.qmix_losses.append(learning_data['loss'])
        self.q_total_values.append(learning_data['q_total'])
        self.local_q_values.append(learning_data['local_q'])
        self.gradient_norms.append(learning_data['gradient_norm'])
        self.absolute_td_errors.append(learning_data['absolute_td_error'])
        self.mean_importance_weights.append(
            learning_data['mean_importance_weight']
        )
        self.gradient_clip_fractions.append(
            learning_data['gradient_clip_fraction']
        )
        self.replay_sizes.append(learning_data['replay_size'])
        self.replay_max_priorities.append(
            learning_data['replay_max_priority']
        )
        self.per_beta_values.append(learning_data['per_beta'])
        legacy_learning_keys = {
            'loss', 'q_total', 'local_q', 'gradient_norm',
            'absolute_td_error', 'mean_importance_weight',
            'gradient_clip_fraction', 'replay_size',
            'replay_max_priority', 'per_beta'
        }
        existing_episode_count = len(self.episodes) - 1
        for metric_name, metric_values in self.learning_diagnostics.items():
            if metric_name not in learning_data:
                metric_values.append(None)
        for metric_name, metric_value in learning_data.items():
            if metric_name in legacy_learning_keys:
                continue
            if metric_name not in self.learning_diagnostics:
                self.learning_diagnostics[metric_name] = (
                    [None] * existing_episode_count
                )
            self.learning_diagnostics[metric_name].append(metric_value)
        for component_name in self.reward_component_names:
            self.reward_components[component_name].append(
                reward_component_totals[component_name]
            )
        
        
        self.inference_latency_ms.append(complexity_data['inference_latency_ms'])
        self.environment_step_latency_ms.append(complexity_data['environment_step_latency_ms'])
        self.training_update_latency_ms.append(complexity_data['training_update_latency_ms'])
        self.total_decision_latency_ms.append(complexity_data['total_decision_latency_ms'])
        self.process_rss_mb.append(complexity_data['process_rss_mb'])
        self.episode_diagnostics.append(episode_diagnostics)

    def save_to_json(self, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename  = f"marl_training_data_{timestamp}.json"

        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        temporary_filename = filename.with_suffix(filename.suffix + ".tmp")

        # Provenance: one hash over every module in the ceda package.
        source_path = Path(__file__).resolve().parent
        source_hash = hashlib.sha256()
        for module_path in sorted(source_path.glob("*.py")):
            source_hash.update(module_path.name.encode("utf-8"))
            source_hash.update(module_path.read_bytes())
        source_sha256 = source_hash.hexdigest()
        data = {
            'metrics_schema_version': 18,
            'training_configuration': {
                'model_version': MODEL_VERSION,
                'source_file': str(source_path),
                'source_sha256': source_sha256,
                'python_version': platform.python_version(),
                'pytorch_version': str(torch.__version__),
                'cuda_version': torch.version.cuda,
                'grid_size': GRID_SIZE,
                'num_obstacles': NUM_OBSTACLES,
                'num_wind_zone_rectangles': NUM_WIND_ZONE_RECTANGLES,
                'num_low_signal_zone_rectangles': (
                    NUM_LOW_SIGNAL_ZONE_RECTANGLES
                ),
                'hazard_rectangle_width_range': [
                    HAZARD_RECTANGLE_MIN_WIDTH,
                    HAZARD_RECTANGLE_MAX_WIDTH,
                ],
                'hazard_rectangle_height_range': [
                    HAZARD_RECTANGLE_MIN_HEIGHT,
                    HAZARD_RECTANGLE_MAX_HEIGHT,
                ],
                'hazard_rectangles_may_overlap_obstacles': True,
                'wind_zone_refresh_interval_steps': WIND_APPEAR_INTERVAL,
                'low_signal_zone_refresh_interval_steps': (
                    LOW_SIGNAL_APPEAR_INTERVAL
                ),
                'hazard_metric_semantics': {
                    'entries': 'outside-to-inside transitions',
                    'exposure_steps': 'operational agent-steps inside zone',
                    'avoidance_rate': (
                        'one minus hazardous selections divided by '
                        'available hazardous-entry actions'
                    ),
                    'refresh_onsets': (
                        'operational agents newly covered when zones refresh'
                    ),
                    'dominated_selection': (
                        'hazard selected while a safe neighbor makes equal or '
                        'better target progress'
                    ),
                    'shortcut_selection': (
                        'hazard selected only when it improves one-step target '
                        'progress over every safe neighbor'
                    ),
                },
                'local_grid_radius': LOCAL_GRID_RADIUS,
                'local_grid_size': LOCAL_GRID_SIZE,
                'expanded_decentralized_hazard_observation': True,
                'directional_hazard_corridor_features': True,
                'decision_aware_hazard_routing_reward': True,
                'progressive_hazard_penalty_curriculum': True,
                'hazards_present_from_first_curriculum_stage': True,
                'hazard_actions_masked': False,
                'route_intercepting_hazard_rectangles': True,
                'hazard_route_source': 'nearest_drone_to_patient_shortest_path',
                'hazard_route_fraction_range': [
                    HAZARD_ROUTE_MIN_FRACTION,
                    HAZARD_ROUTE_MAX_FRACTION,
                ],
                'hazard_safe_detour_required': True,
                'hazard_max_safe_detour_ratio': (
                    HAZARD_MAX_SAFE_DETOUR_RATIO
                ),
                'num_agents': NUM_AGENTS,
                'num_initial_patients': NUM_INITIAL_PATIENTS,
                'max_patients': MAX_PATIENTS,
                'energy_budget': {
                    'battery_units': 'percentage_points',
                    'maximum_battery': MAX_BATTERY,
                    'clean_step_drain': BATTERY_DRAIN_PER_STEP,
                    'clean_step_full_charge_percent': (
                        100.0 * BATTERY_DRAIN_PER_STEP / MAX_BATTERY
                    ),
                    'wind_additional_drain': BATTERY_DRAIN_IN_WIND,
                    'wind_total_step_drain': (
                        BATTERY_DRAIN_PER_STEP + BATTERY_DRAIN_IN_WIND
                    ),
                    'landing_zone_standby_drain': (
                        BATTERY_DRAIN_AT_LANDING_ZONE
                    ),
                    'clean_endurance_steps': (
                        MAX_BATTERY / BATTERY_DRAIN_PER_STEP
                    ),
                    'wind_step_full_charge_fraction': (
                        (
                            BATTERY_DRAIN_PER_STEP
                            + BATTERY_DRAIN_IN_WIND
                        ) / MAX_BATTERY
                    ),
                    'low_battery_threshold': LOW_BATTERY_THRESHOLD,
                    'safe_return_buffer': SAFE_RETURN_BATTERY_BUFFER,
                    'energy_return_trigger_margin': (
                        ENERGY_RETURN_TRIGGER_MARGIN
                    ),
                    'return_energy_risk_multiplier': (
                        RETURN_ENERGY_RISK_MULTIPLIER
                    ),
                    'obstacle_aware_return_reserve': True,
                    'stochastic_risk_adjusted_return_reserve': True,
                    'wind_signal_expected_cost_return_map': True,
                    'single_return_safety_reserve': True,
                    'energy_return_navigation_shaping': True,
                    'energy_margin_shaping_factor': (
                        ENERGY_MARGIN_SHAPING_FACTOR
                    ),
                    'candidate_rescue_to_pad_feasibility_observation': True,
                    'episode_continues_after_drone_death': True,
                    'dead_drones_remain_physically_inactive': True,
                    'death_reminder_steps': POST_DEPLETION_REMINDER_STEPS,
                    'death_reminder_penalty': (
                        POST_DEPLETION_REMINDER_PENALTY
                    ),
                    'dead_landing_penalty': DEAD_LANDING_PENALTY,
                    'pre_resolution_energy_return_landing': True,
                },
                'patient_timer': MAX_PATIENT_TIMER,
                'patient_timer_normalization_max': MAX_PATIENT_TIMER,
                'stage_specific_patient_timers': True,
                'survival_decay_ranges': SURVIVAL_DECAY_RANGES,
                'survival_offset_ranges': SURVIVAL_OFFSET_RANGES,
                'serious_survival_threshold_range': (
                    SERIOUS_SURVIVAL_THRESHOLD_RANGE
                ),
                'critical_survival_threshold_range': (
                    CRITICAL_SURVIVAL_THRESHOLD_RANGE
                ),
                'patient_spawn_interval': NEW_PATIENT_SPAWN_INTERVAL,
                'patient_spawn_interval_jitter': (
                    PATIENT_SPAWN_INTERVAL_JITTER
                ),
                'final_patient_spawn_step': FINAL_PATIENT_SPAWN_STEP,
                'patient_spawn_batch_range': [
                    MIN_PATIENT_SPAWN_BATCH, MAX_PATIENT_SPAWN_BATCH
                ],
                'stage_specific_arrival_bursts': True,
                'scarcity_curriculum': True,
                'curriculum_stage_parameters_are_authoritative': True,
                'action_dim': ACTION_DIM,
                'action_names': list(ACTION_NAMES),
                'drone_state_dim': DRONE_STATE_DIM,
                'patient_state_dim': PATIENT_STATE_DIM,
                'batch_size': config.BATCH_SIZE,
                'buffer_capacity': config.BUFFER_CAPACITY,
                'replay_warmup': config.REPLAY_WARMUP,
                'n_step': N_STEP,
                'gamma': GAMMA,
                'learning_rate': LEARNING_RATE,
                'per_alpha': PER_ALPHA,
                'per_beta_start': PER_BETA_START,
                'per_beta_end': PER_BETA_END,
                'per_priority_max': PER_PRIORITY_MAX,
                'replay_uniform_fraction': REPLAY_UNIFORM_FRACTION,
                'replay_rescue_fraction': REPLAY_RESCUE_FRACTION,
                'replay_landing_fraction': REPLAY_LANDING_FRACTION,
                'td_reward_scale': TD_REWARD_SCALE,
                'local_td_loss_weight': LOCAL_TD_LOSS_WEIGHT,
                'gradient_clip': GRADIENT_CLIP,
                'train_every_steps': TRAIN_EVERY_STEPS,
                'updates_per_train': UPDATES_PER_TRAIN,
                'target_update_steps': config.TARGET_UPDATE_STEPS,
                'mission_state_dim': MISSION_STATE_DIM,
                'epsilon_is_per_agent': True,
                'epsilon_start': EPSILON_START,
                'epsilon_mid': EPSILON_MID,
                'epsilon_end': EPSILON_END,
                'epsilon_mid_step': EPSILON_MID_STEP,
                'epsilon_end_step': EPSILON_END_STEP,
                'curriculum_epsilon_reset': CURRICULUM_EPSILON_RESET,
                'curriculum_epsilon_floor': CURRICULUM_EPSILON_FLOOR,
                'curriculum_epsilon_decay_episodes': (
                    CURRICULUM_EPSILON_DECAY_EPISODES
                ),
                'static_invalid_action_masking': False,
                'boundary_invalid_action_masking': False,
                'obstacle_action_masking': False,
                'occupied_cell_action_masking': False,
                'learned_obstacle_and_agent_avoidance': True,
                'head_on_swap_collision_detection': True,
                'safe_patient_spawn_deadline': True,
                'agent_aligned_bounded_qmix': True,
                'mixer_min_raw_weight': MIXER_MIN_RAW_WEIGHT,
                'action_conditioned_entity_attention': True,
                'phase_specific_dueling_heads': True,
                'fp32_action_value_heads': True,
                'phase_balanced_replay': True,
                'stage_and_phase_balanced_replay': True,
                'obstacle_aware_landing_distance': True,
                'connected_random_mission_layout': True,
                'competence_gated_full_curriculum': True,
                'hard_stage_budget_curriculum_promotion': (
                    CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM
                ),
                'guaranteed_final_stage_exposure': True,
                'curriculum_stages': [dict(stage) for stage in CURRICULUM_STAGES],
                'curriculum_required_consecutive_passes': (
                    CURRICULUM_REQUIRED_PASSES
                ),
                'pending_only_local_patient_attention': True,
                'explicit_hover_action': True,
                'terminal_land_only_action_masking': True,
                'energy_return_land_only_action_masking': True,
                'per_drone_died_observation': True,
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
                'patient_response_age_observation': True,
                'priority_weighted_response_reward': True,
                'dense_priority_service_debt_reward': True,
                'priority_service_potential_scale': (
                    PRIORITY_SERVICE_POTENTIAL_SCALE
                ),
                'priority_death_penalty_growth': (
                    PRIORITY_DEATH_PENALTY_GROWTH
                ),
                'counterfactual_collision_selection_penalties': True,
                'response_ordering_curriculum_gate': True,
                'energy_safety_curriculum_gate': True,
                'wind_movement_failure_probability': (
                    WIND_MOVEMENT_FAILURE_PROB
                ),
                'application_success_thresholds': {
                    'delivery_utilization': (
                        APPLICATION_DELIVERY_SUCCESS_THRESHOLD
                    ),
                    'triage_efficiency': (
                        APPLICATION_TRIAGE_SUCCESS_THRESHOLD
                    ),
                    'lower_triage_delivery_floor': (
                        APPLICATION_LOWER_TRIAGE_FLOOR
                    ),
                    'acuity_priority_score': (
                        APPLICATION_ACUITY_PRIORITY_THRESHOLD
                    ),
                    'priority_fairness_attainment': (
                        APPLICATION_PRIORITY_FAIRNESS_THRESHOLD
                    ),
                    'triage_delivery_ordering_score': (
                        APPLICATION_TRIAGE_ORDERING_THRESHOLD
                    ),
                    'triage_response_time_ordering_score': (
                        APPLICATION_TRIAGE_RESPONSE_THRESHOLD
                    ),
                },
                'triage_class_delivery_targets': {
                    str(weight): float(target)
                    for weight, target in TRIAGE_CLASS_DELIVERY_TARGETS.items()
                },
                'priority_fairness_definition': (
                    'Jain fairness over delivery-rate/target fulfillment, '
                    'multiplied by mean target attainment'
                ),
                'triage_ordering_definition': (
                    'lexicographic delivery-rate ordering with normalized '
                    'mean response time as the tie-breaker'
                ),
                'response_time_tie_breaking': True,
                'response_time_is_decentralized_patient_state': True,
                'response_reward_is_reward_only': True,
                'response_times_normalized_by_patient_deadline': True,
                'delivery_reward_time_fraction_uses_patient_deadline': True,
                'patient_timer_observation_normalization': (
                    'remaining steps divided by maximum configured timer'
                ),
                'supervised_targets_or_demonstrations': False,
                'evaluation_trace_episode_limit': EVALUATION_TRACE_EPISODES,
                'evaluation_trace_record_limit': EVALUATION_TRACE_MAX_RECORDS,
                'obstacle_event_record_limit': (
                    MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE
                ),
                'attention_diagnostic_interval': ATTENTION_DIAGNOSTIC_INTERVAL,
                'replay_event_priority_multipliers': {
                    'delivery': EVENT_PRIORITY_MULTIPLIERS[EVENT_DELIVERY],
                    'collision': EVENT_PRIORITY_MULTIPLIERS[EVENT_COLLISION],
                    'progress': EVENT_PRIORITY_MULTIPLIERS[EVENT_PROGRESS],
                    'landing': EVENT_PRIORITY_MULTIPLIERS[EVENT_LANDING],
                    'terminal': EVENT_PRIORITY_MULTIPLIERS[EVENT_TERMINAL],
                    'landing_phase': EVENT_PRIORITY_MULTIPLIERS[
                        EVENT_LANDING_PHASE
                    ],
                    'obstacle_collision': EVENT_PRIORITY_MULTIPLIERS[
                        EVENT_OBSTACLE_COLLISION
                    ],
                    'hazard': EVENT_PRIORITY_MULTIPLIERS[EVENT_HAZARD],
                },
                'observation_schema': {
                    'drone_features': [
                        'x', 'y', 'battery', 'landed', 'died',
                        'landing_x', 'landing_y', 'previous_dx', 'previous_dy',
                        'previous_collision', 'collision_streak',
                        *[f'previous_action_{name}' for name in ACTION_NAMES],
                        'landing_shortest_path_distance',
                        'safe_return_battery_margin',
                        'currently_in_wind', 'currently_in_low_signal',
                        'energy_return_mode',
                    ],
                    'patient_features': [
                        'x', 'y', 'timer', 'current_weight', 'initial_weight',
                        'active', 'pending', 'delivered', 'died',
                        'elapsed_response_fraction',
                    ],
                    'mission_features': [
                        'episode_progress', 'next_spawn_timer',
                        'spawned_fraction', 'pending_fraction',
                        'delivered_fraction', 'died_fraction',
                        'landed_fraction', 'all_spawned', 'landing_phase',
                        'w1_target_debt', 'w2_target_debt', 'w3_target_debt',
                    ],
                    'local_grid_channels': [
                        'obstacle_or_boundary', 'wind', 'low_signal'
                    ],
                    'local_grid_shape': [
                        3, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE
                    ],
                    'patient_attention_null_index': MAX_PATIENTS,
                    'drone_attention_null_index': NUM_AGENTS,
                },
                'architecture': {
                    'entity_embed_dim': ENTITY_EMBED_DIM,
                    'attention_heads': ATTENTION_HEADS,
                    'set_attention_blocks': SET_ATTENTION_BLOCKS,
                    'self_embed_dim': SELF_EMBED_DIM,
                    'grid_embed_dim': GRID_EMBED_DIM,
                    'mixer_embed_dim': MIXER_EMBED_DIM,
                    'phase_specific_dueling_heads': 2,
                    'global_embed_dim': GLOBAL_EMBED_DIM,
                    'agent_id_embed_dim': AGENT_ID_EMBED_DIM,
                    'decentralized_action_coordination_features': 6,
                    
                    
                    
                    
                    'decentralized_action_hazard_features': 3,
                    'decentralized_patient_action_edge_features': 14,
                    'candidate_rescue_energy_features': [
                        'risk_adjusted_rescue_to_pad_energy',
                        'post_rescue_energy_margin',
                        'post_rescue_energy_feasible',
                    ],
                },
                'reward_parameters': {
                    'goal': GOAL_REWARD,
                    'step': STEP_PENALTY,
                    'clean': CLEAN_STEP_BONUS,
                    'patient_death': PATIENT_DEATH_PENALTY,
                    'obstacle_collision': COLLISION_PENALTY,
                    'agent_collision': AGENT_COLLISION_PENALTY,
                    'dominated_obstacle_selection': (
                        DOMINATED_OBSTACLE_SELECTION_PENALTY
                    ),
                    'dominated_agent_conflict': (
                        DOMINATED_AGENT_CONFLICT_PENALTY
                    ),
                    'battery_depletion': BATTERY_DEPLETION_PENALTY,
                    'post_depletion_reminder': (
                        POST_DEPLETION_REMINDER_PENALTY
                    ),
                    'post_depletion_reminder_steps': (
                        POST_DEPLETION_REMINDER_STEPS
                    ),
                    'dead_landing': DEAD_LANDING_PENALTY,
                    'low_battery': LOW_BATTERY_PENALTY,
                    'energy_usage_per_battery_unit': (
                        ENERGY_USAGE_PENALTY_PER_UNIT
                    ),
                    'safe_return_reserve_violation': (
                        SAFE_RETURN_RESERVE_PENALTY
                    ),
                    'energy_margin_shaping_factor': (
                        ENERGY_MARGIN_SHAPING_FACTOR
                    ),
                    'response_wait_per_patient': (
                        RESPONSE_WAIT_PENALTY_PER_PATIENT
                    ),
                    'response_time_delivery': RESPONSE_TIME_DELIVERY_REWARD,
                    'wind': WIND_PENALTY,
                    'low_signal': LOW_SIGNAL_PENALTY,
                    'wind_entry': WIND_ENTRY_PENALTY,
                    'low_signal_entry': LOW_SIGNAL_ENTRY_PENALTY,
                    'wind_dominated_selection': (
                        WIND_DOMINATED_SELECTION_PENALTY
                    ),
                    'wind_shortcut_selection': (
                        WIND_SHORTCUT_SELECTION_PENALTY
                    ),
                    'low_signal_dominated_selection': (
                        LOW_SIGNAL_DOMINATED_SELECTION_PENALTY
                    ),
                    'low_signal_shortcut_selection': (
                        LOW_SIGNAL_SHORTCUT_SELECTION_PENALTY
                    ),
                    'potential_factor': SHAPING_FACTOR,
                    'landing': LANDING_REWARD,
                    'early_landing': EARLY_LANDING_PENALTY,
                    'wrong_landing': LAND_WRONG_PENALTY,
                    'mission_success': MISSION_SUCCESS_REWARD,
                    'mission_failure': MISSION_FAILURE_PENALTY,
                    'hover': HOVER_PENALTY,
                    'landing_hover': LANDING_HOVER_PENALTY,
                    'energy_standby_hover': (
                        ENERGY_STANDBY_HOVER_PENALTY
                    ),
                    'closeness': CLOSENESS_PENALTY,
                    'rescue_outcome_linear': RESCUE_OUTCOME_LINEAR_REWARD,
                    'rescue_outcome_quadratic': RESCUE_OUTCOME_QUADRATIC_REWARD,
                    'safe_return_base': SAFE_RETURN_BASE_REWARD,
                    'safe_return_quality': SAFE_RETURN_QUALITY_REWARD,
                    'fairness_outcome': FAIRNESS_OUTCOME_REWARD,
                    'priority_service_potential_scale': (
                        PRIORITY_SERVICE_POTENTIAL_SCALE
                    ),
                    'priority_death_penalty_growth': (
                        PRIORITY_DEATH_PENALTY_GROWTH
                    ),
                    'triage_ordering_outcome': (
                        TRIAGE_ORDERING_OUTCOME_REWARD
                    ),
                    'triage_response_outcome': (
                        TRIAGE_RESPONSE_OUTCOME_REWARD
                    ),
                },
            },
            'run_configuration': self.run_configuration,
            'episodes':                  self.episodes,
            'total_rewards':             self.total_rewards,
            'success_rate':              self.success_rate,
            'episode_modes':             self.episode_modes,
            'curriculum_success_rate':   self.curriculum_success_rate,
            'curriculum_max_distances':  self.curriculum_max_distances,
            'curriculum_max_landing_distances': (
                self.curriculum_max_landing_distances
            ),
            'curriculum_initial_distances': (
                self.curriculum_initial_distances
            ),
            'curriculum_start_steps':      self.curriculum_start_steps,
            **{
                f'agent_{agent_index}_delivered':
                    getattr(self, f'agent_{agent_index}_delivered')
                for agent_index in range(NUM_AGENTS)
            },
            'patients_delivered_counts': self.patients_delivered_counts,
            'patients_died_counts':      self.patients_died_counts,
            'patients_spawned_counts':   self.patients_spawned_counts,
            **{
                f'agent_{agent_index}_landed':
                    getattr(self, f'agent_{agent_index}_landed')
                for agent_index in range(NUM_AGENTS)
            },
            'steps_per_episode':         self.steps_per_episode,
            'collisions_obstacles':      self.collisions_obstacles,
            'collisions_agents':         self.collisions_agents,
            **{
                f'wind_entries_agent{agent_index}':
                    getattr(self, f'wind_entries_agent{agent_index}')
                for agent_index in range(NUM_AGENTS)
            },
            **{
                f'low_signal_entries_agent{agent_index}':
                    getattr(self, f'low_signal_entries_agent{agent_index}')
                for agent_index in range(NUM_AGENTS)
            },
            **{
                f'battery_remaining_agent{agent_index}':
                    getattr(self, f'battery_remaining_agent{agent_index}')
                for agent_index in range(NUM_AGENTS)
            },
            'epsilon_values':            self.epsilon_values,
            'qmix_losses':               self.qmix_losses,
            'q_total_values':            self.q_total_values,
            'local_q_values':            self.local_q_values,
            'gradient_norms':            self.gradient_norms,
            'absolute_td_errors':         self.absolute_td_errors,
            'mean_importance_weights':    self.mean_importance_weights,
            'gradient_clip_fractions':    self.gradient_clip_fractions,
            'replay_sizes':              self.replay_sizes,
            'replay_max_priorities':      self.replay_max_priorities,
            'per_beta_values':           self.per_beta_values,
            'learning_diagnostics':      self.learning_diagnostics,
            **{
                f'reward_{component_name}': self.reward_components[component_name]
                for component_name in self.reward_component_names
            },
            'delivered_w1':              self.delivered_w1,
            'delivered_w2':              self.delivered_w2,
            'delivered_w3':              self.delivered_w3,
            'died_w1':                   self.died_w1,
            'died_w2':                   self.died_w2,
            'died_w3':                   self.died_w3,
            'weighted_delivery_score':   self.weighted_delivery_score,
            'max_possible_weighted_score': self.max_possible_weighted_score,
            'triage_efficiency':         self.triage_efficiency,
            'lower_triage_delivery_floor': (
                self.lower_triage_delivery_floor
            ),
            'acuity_priority_score':     self.acuity_priority_score,
            'class_delivery_jain_fairness': (
                self.class_delivery_jain_fairness
            ),
            'priority_normalized_jain_fairness': (
                self.priority_normalized_jain_fairness
            ),
            'priority_target_attainment': self.priority_target_attainment,
            'priority_fairness_attainment': (
                self.priority_fairness_attainment
            ),
            'triage_delivery_ordering_score': (
                self.triage_delivery_ordering_score
            ),
            'triage_delivery_rate_ordering_score': (
                self.triage_delivery_rate_ordering_score
            ),
            'triage_response_time_ordering_score': (
                self.triage_response_time_ordering_score
            ),
            'triage_response_tiebreak_pairs': (
                self.triage_response_tiebreak_pairs
            ),
            'high_vs_low_response_advantage': (
                self.high_vs_low_response_advantage
            ),
            'w3_vs_w1_response_advantage_steps': (
                self.w3_vs_w1_response_advantage_steps
            ),
            'w3_before_w1_response_fraction': (
                self.w3_before_w1_response_fraction
            ),
            'mean_delivered_response_time': (
                self.mean_delivered_response_time
            ),
            **{
                f'mean_response_ratio_w{weight}': getattr(
                    self, f'mean_response_ratio_w{weight}'
                )
                for weight in (1, 2, 3)
            },
            **{
                f'{statistic}_response_time_w{weight}': getattr(
                    self, f'{statistic}_response_time_w{weight}'
                )
                for weight in (1, 2, 3)
                for statistic in ('mean', 'median', 'p90', 'first')
            },
            
            
            'inference_latency_ms':       self.inference_latency_ms,
            'environment_step_latency_ms': self.environment_step_latency_ms,
            'training_update_latency_ms': self.training_update_latency_ms,
            'total_decision_latency_ms':  self.total_decision_latency_ms,
            'process_rss_mb':             self.process_rss_mb,
            'complexity_summary':          self.complexity_summary,
            'evaluation_history':          self.evaluation_history,
            'episode_diagnostics':         self.episode_diagnostics,
        }
        with temporary_filename.open('w', encoding='utf-8') as f:
            json.dump(
                data, f, separators=(',', ':'), allow_nan=False
            )
            f.flush()
            os.fsync(f.fileno())
        temporary_filename.replace(filename)

        print(f"\n Data saved to {filename}")
        return filename
