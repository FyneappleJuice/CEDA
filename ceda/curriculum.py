"""Epsilon schedules and curriculum manager."""
import random

from .config import (
    CURRICULUM_CURRENT_PROBABILITY,
    CURRICULUM_EPSILON_DECAY_EPISODES,
    CURRICULUM_EPSILON_FLOOR,
    CURRICULUM_EPSILON_RESET,
    CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM,
    CURRICULUM_PREVIOUS_PROBABILITY,
    CURRICULUM_REQUIRED_PASSES,
    CURRICULUM_STAGES,
    EPSILON_END,
    EPSILON_END_STEP,
    EPSILON_MID,
    EPSILON_MID_STEP,
    EPSILON_START,
    NUM_AGENTS,
)


def epsilon_at_step(global_step):

    if global_step <= EPSILON_MID_STEP:
        fraction = global_step / max(1, EPSILON_MID_STEP)
        return EPSILON_START + fraction * (EPSILON_MID - EPSILON_START)
    if global_step <= EPSILON_END_STEP:
        fraction = (
            (global_step - EPSILON_MID_STEP)
            / max(1, EPSILON_END_STEP - EPSILON_MID_STEP)
        )
        return EPSILON_MID + fraction * (EPSILON_END - EPSILON_MID)
    return EPSILON_END


def training_epsilon_at_step(global_step, current_stage_episodes):

    base_epsilon = epsilon_at_step(global_step)
    stage_episodes = max(0, int(current_stage_episodes))
    stage_fraction = min(
        1.0,
        stage_episodes / max(1, CURRICULUM_EPSILON_DECAY_EPISODES),
    )
    stage_epsilon = (
        CURRICULUM_EPSILON_RESET
        + stage_fraction
        * (CURRICULUM_EPSILON_FLOOR - CURRICULUM_EPSILON_RESET)
    )
    return max(base_epsilon, stage_epsilon)


class CurriculumManager:

    def __init__(self):
        self.current_stage = 0
        self.current_stage_episodes = 0
        self.stage_episode_counts = [0] * len(CURRICULUM_STAGES)
        self.consecutive_passes = 0
        self.promotion_history = []

    def select_training_stage(self):
        final_stage = len(CURRICULUM_STAGES) - 1
        if self.current_stage == final_stage:
            return final_stage
        draw = random.random()
        if draw < CURRICULUM_CURRENT_PROBABILITY:
            return self.current_stage
        if draw < (
                CURRICULUM_CURRENT_PROBABILITY
                + CURRICULUM_PREVIOUS_PROBABILITY):
            return max(0, self.current_stage - 1)
        return final_stage

    def record_training_episode(self, stage_index):
        stage_index = int(stage_index)
        self.stage_episode_counts[stage_index] += 1
        if stage_index == self.current_stage:
            self.current_stage_episodes += 1

    def promotion_ready_for_evaluation(self):
        if self.current_stage >= len(CURRICULUM_STAGES) - 1:
            return False
        return self.current_stage_episodes >= int(
            CURRICULUM_STAGES[self.current_stage]['minimum_episodes']
        )

    def record_evaluation(self, evaluation_data, training_episode):
        stage_before = self.current_stage
        stage = CURRICULUM_STAGES[stage_before]
        delivery_rate = (
            evaluation_data['mean_delivered'] / max(1, stage['max_patients'])
        )
        triage_rate = evaluation_data['mean_triage_efficiency']
        landing_rate = (
            evaluation_data['mean_landed'] / max(1, NUM_AGENTS)
        )
        lower_triage_rate = evaluation_data[
            'mean_lower_triage_delivery_floor'
        ]
        acuity_priority = evaluation_data['mean_acuity_priority_score']
        priority_fairness = evaluation_data[
            'mean_priority_fairness_attainment'
        ]
        triage_ordering = evaluation_data[
            'mean_triage_delivery_ordering_score'
        ]
        response_ordering = evaluation_data[
            'mean_triage_response_time_ordering_score'
        ]
        battery_depletion_free = evaluation_data[
            'battery_depletion_free_rate'
        ]
        reserve_violation = evaluation_data[
            'mean_reserve_violation_rate'
        ]
        wind_avoidance = evaluation_data['aggregate_wind_avoidance_rate']
        low_signal_avoidance = evaluation_data[
            'aggregate_low_signal_avoidance_rate'
        ]
        wind_opportunities = evaluation_data[
            'total_wind_avoidance_opportunities'
        ]
        low_signal_opportunities = evaluation_data[
            'total_low_signal_avoidance_opportunities'
        ]
        hazard_evidence = bool(
            wind_opportunities >= stage['minimum_hazard_opportunities']
            and low_signal_opportunities
            >= stage['minimum_hazard_opportunities']
        )
        collision_rate = max(
            evaluation_data[
                'mean_obstacle_collision_rate_per_operational_step'
            ],
            evaluation_data[
                'mean_agent_collision_rate_per_operational_step'
            ],
        )
        gate_checks = {
            'delivery': delivery_rate >= stage['delivery_gate'],
            'triage': triage_rate >= stage['triage_gate'],
            'landing': landing_rate >= stage['landing_gate'],
            'lower_triage': lower_triage_rate >= stage['lower_triage_gate'],
            'collision': collision_rate <= stage['collision_rate_gate'],
            'acuity_priority': (
                acuity_priority >= stage['acuity_priority_gate']
            ),
            'priority_fairness': (
                priority_fairness >= stage['priority_fairness_gate']
            ),
            'triage_ordering': (
                triage_ordering >= stage['triage_ordering_gate']
            ),
            'response_ordering': (
                response_ordering >= stage['response_ordering_gate']
            ),
            'energy_safety': (
                battery_depletion_free
                >= stage['battery_depletion_free_gate']
                and reserve_violation <= stage['reserve_violation_gate']
            ),
            'wind_avoidance': (
                wind_avoidance >= stage['wind_avoidance_gate']
            ),
            'low_signal_avoidance': (
                low_signal_avoidance >= stage['low_signal_avoidance_gate']
            ),
            'hazard_evidence': hazard_evidence,
        }
        passed = bool(all(gate_checks.values()))
        
        
        
        
        
        
        foundational_gate_names = (
            'delivery', 'triage', 'landing', 'lower_triage',
            'collision', 'priority_fairness', 'response_ordering',
            'energy_safety',
        )
        foundational_passed = bool(all(
            gate_checks[name] for name in foundational_gate_names
        ))
        reached_maximum = bool(
            self.current_stage_episodes >= int(stage['maximum_episodes'])
        )
        self.consecutive_passes = (
            self.consecutive_passes + 1 if passed else 0
        )
        competence_promoted = bool(
            stage_before < len(CURRICULUM_STAGES) - 1
            and self.current_stage_episodes >= stage['minimum_episodes']
            and self.consecutive_passes >= CURRICULUM_REQUIRED_PASSES
        )
        maximum_promoted = bool(
            CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM
            and stage_before < len(CURRICULUM_STAGES) - 1
            and reached_maximum
        )
        promoted = bool(competence_promoted or maximum_promoted)
        record = {
            'training_episode': int(training_episode),
            'stage_before': int(stage_before),
            'stage_name': stage['name'],
            'stage_training_episodes': int(self.current_stage_episodes),
            'delivery_rate': float(delivery_rate),
            'triage_rate': float(triage_rate),
            'landing_rate': float(landing_rate),
            'lower_triage_rate': float(lower_triage_rate),
            'collision_rate': float(collision_rate),
            'acuity_priority': float(acuity_priority),
            'priority_fairness': float(priority_fairness),
            'triage_ordering': float(triage_ordering),
            'response_ordering': float(response_ordering),
            'battery_depletion_free_rate': float(battery_depletion_free),
            'reserve_violation_rate': float(reserve_violation),
            'wind_avoidance': float(wind_avoidance),
            'low_signal_avoidance': float(low_signal_avoidance),
            'wind_avoidance_opportunities': int(wind_opportunities),
            'low_signal_avoidance_opportunities': int(
                low_signal_opportunities
            ),
            'hazard_evidence': hazard_evidence,
            'delivery_gate': float(stage['delivery_gate']),
            'triage_gate': float(stage['triage_gate']),
            'landing_gate': float(stage['landing_gate']),
            'lower_triage_gate': float(stage['lower_triage_gate']),
            'collision_rate_gate': float(stage['collision_rate_gate']),
            'acuity_priority_gate': float(stage['acuity_priority_gate']),
            'priority_fairness_gate': float(
                stage['priority_fairness_gate']
            ),
            'triage_ordering_gate': float(stage['triage_ordering_gate']),
            'response_ordering_gate': float(
                stage['response_ordering_gate']
            ),
            'battery_depletion_free_gate': float(
                stage['battery_depletion_free_gate']
            ),
            'reserve_violation_gate': float(
                stage['reserve_violation_gate']
            ),
            'wind_avoidance_gate': float(stage['wind_avoidance_gate']),
            'low_signal_avoidance_gate': float(
                stage['low_signal_avoidance_gate']
            ),
            'minimum_hazard_opportunities': int(
                stage['minimum_hazard_opportunities']
            ),
            'maximum_stage_episodes': int(stage['maximum_episodes']),
            'foundational_passed': foundational_passed,
            'reached_maximum': reached_maximum,
            'gate_checks': {
                name: bool(value) for name, value in gate_checks.items()
            },
            'failed_gates': [
                name for name, value in gate_checks.items() if not value
            ],
            'passed': passed,
            'consecutive_passes': int(self.consecutive_passes),
            'promoted': promoted,
            'promotion_reason': (
                'competence_gate' if competence_promoted
                else 'stage_episode_budget' if maximum_promoted
                else 'none'
            ),
        }
        if promoted:
            self.current_stage += 1
            self.current_stage_episodes = 0
            self.consecutive_passes = 0
            record['stage_after'] = int(self.current_stage)
        else:
            record['stage_after'] = int(stage_before)
        self.promotion_history.append(record)
        return record

    def state_dict(self):
        return {
            'current_stage': self.current_stage,
            'current_stage_episodes': self.current_stage_episodes,
            'stage_episode_counts': list(self.stage_episode_counts),
            'consecutive_passes': self.consecutive_passes,
            'promotion_history': list(self.promotion_history),
        }

    def load_state_dict(self, state):
        current_stage = int(state['current_stage'])
        if not 0 <= current_stage < len(CURRICULUM_STAGES):
            raise ValueError('Checkpoint contains an invalid curriculum stage')
        stage_counts = [int(value) for value in state['stage_episode_counts']]
        if len(stage_counts) != len(CURRICULUM_STAGES):
            raise ValueError('Checkpoint curriculum stage count is incompatible')
        self.current_stage = current_stage
        self.current_stage_episodes = int(state['current_stage_episodes'])
        self.stage_episode_counts = stage_counts
        self.consecutive_passes = int(state['consecutive_passes'])
        self.promotion_history = list(state.get('promotion_history', []))
