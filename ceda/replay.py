"""Prioritized joint replay buffer."""
import math
import numpy as np
import torch
from collections import deque

from .config import (
    ACTION_DIM,
    CURRICULUM_CURRENT_PROBABILITY,
    CURRICULUM_FULL_PROBABILITY,
    CURRICULUM_PREVIOUS_PROBABILITY,
    CURRICULUM_STAGES,
    DRONE_STATE_DIM,
    EVENT_LANDING,
    EVENT_PRIORITY_MULTIPLIERS,
    LOCAL_GRID_SIZE,
    MAX_PATIENTS,
    MISSION_STATE_DIM,
    NUM_AGENTS,
    PATIENT_STATE_DIM,
    PER_ALPHA,
    PER_EPSILON,
    PER_PRIORITY_MAX,
    REPLAY_LANDING_FRACTION,
    REPLAY_RESCUE_FRACTION,
    REPLAY_UNIFORM_FRACTION,
)


# Prioritized joint replay buffer
class PrioritySumTree:

    def __init__(self, capacity):
        tree_capacity = 1
        while tree_capacity < capacity:
            tree_capacity *= 2
        self.capacity = capacity
        self.tree_capacity = tree_capacity
        self.tree = np.zeros(2 * tree_capacity, dtype=np.float64)

    def update(self, data_index, priority):
        tree_index = self.tree_capacity + data_index
        change = priority - self.tree[tree_index]
        while tree_index >= 1:
            self.tree[tree_index] += change
            tree_index //= 2

    def total(self):
        return self.tree[1]

    def get(self, value):
        tree_index = 1
        while tree_index < self.tree_capacity:
            left = tree_index * 2
            
            
            
            if value < self.tree[left]:
                tree_index = left
            else:
                value -= self.tree[left]
                tree_index = left + 1
        data_index = tree_index - self.tree_capacity
        return data_index, self.tree[tree_index]

    def get_many(self, values):

        values = np.asarray(values, dtype=np.float64).copy()
        tree_indices = np.ones(values.shape, dtype=np.int64)
        while np.any(tree_indices < self.tree_capacity):
            left = tree_indices * 2
            left_totals = self.tree[left]
            choose_left = values < left_totals
            values = np.where(choose_left, values, values - left_totals)
            tree_indices = np.where(choose_left, left, left + 1)
        data_indices = tree_indices - self.tree_capacity
        return data_indices, self.tree[tree_indices]

    def update_many(self, data_indices, priorities):

        data_indices = np.asarray(data_indices, dtype=np.int64)
        priorities = np.asarray(priorities, dtype=np.float64)
        if data_indices.size == 0:
            return
        
        
        unique_indices, inverse = np.unique(data_indices, return_inverse=True)
        unique_priorities = np.zeros(unique_indices.shape, dtype=np.float64)
        np.maximum.at(unique_priorities, inverse, priorities)
        tree_indices = self.tree_capacity + unique_indices
        self.tree[tree_indices] = unique_priorities
        while tree_indices.size and tree_indices[0] > 1:
            parents = np.unique(tree_indices // 2)
            self.tree[parents] = (
                self.tree[parents * 2] + self.tree[parents * 2 + 1]
            )
            tree_indices = parents


class PrioritizedJointReplayBuffer:

    def __init__(self, capacity, gamma, n_step):
        replay_fraction_total = (
            REPLAY_UNIFORM_FRACTION
            + REPLAY_RESCUE_FRACTION
            + REPLAY_LANDING_FRACTION
        )
        if not math.isclose(replay_fraction_total, 1.0, abs_tol=1e-8):
            raise ValueError(
                'Replay source fractions must sum to one'
            )
        self.capacity = capacity
        self.gamma = gamma
        self.n_step = n_step
        self.size = 0
        self.position = 0
        self.max_priority = 1.0
        self.stage_trees = {
            stage_index: {
                'uniform': PrioritySumTree(capacity),
                'rescue': PrioritySumTree(capacity),
                'landing': PrioritySumTree(capacity),
            }
            for stage_index in range(len(CURRICULUM_STAGES))
        }
        self.n_step_queues = {}
        self.landing_phase_count = 0
        self.event_counts = {
            event_flag: 0 for event_flag in EVENT_PRIORITY_MULTIPLIERS
        }

        self.drones = np.empty(
            (capacity, NUM_AGENTS, DRONE_STATE_DIM), dtype=np.float16
        )
        self.patients = np.empty(
            (capacity, MAX_PATIENTS, PATIENT_STATE_DIM), dtype=np.float16
        )
        self.patient_masks = np.empty(
            (capacity, MAX_PATIENTS), dtype=np.uint8
        )
        self.pending_patient_masks = np.empty_like(self.patient_masks)
        self.local_grids = np.empty(
            (
                capacity,
                NUM_AGENTS,
                3,
                LOCAL_GRID_SIZE,
                LOCAL_GRID_SIZE,
            ),
            dtype=np.uint8,
        )
        self.missions = np.empty(
            (capacity, MISSION_STATE_DIM), dtype=np.float16
        )
        self.action_masks = np.empty(
            (capacity, NUM_AGENTS, ACTION_DIM), dtype=np.uint8
        )

        self.next_drones = np.empty_like(self.drones)
        self.next_patients = np.empty_like(self.patients)
        self.next_patient_masks = np.empty_like(self.patient_masks)
        self.next_pending_patient_masks = np.empty_like(
            self.pending_patient_masks
        )
        self.next_local_grids = np.empty_like(self.local_grids)
        self.next_missions = np.empty_like(self.missions)
        self.next_action_masks = np.empty_like(self.action_masks)

        self.actions = np.empty((capacity, NUM_AGENTS), dtype=np.int8)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.local_rewards = np.empty(
            (capacity, NUM_AGENTS), dtype=np.float32
        )
        self.dones = np.empty(capacity, dtype=np.uint8)
        self.discounts = np.empty(capacity, dtype=np.float32)
        self.event_flags = np.zeros(capacity, dtype=np.uint8)
        self.landing_phase_flags = np.zeros(capacity, dtype=np.uint8)
        self.curriculum_stages = np.full(capacity, -1, dtype=np.int8)
        self.scaled_priorities = np.zeros(capacity, dtype=np.float64)
        self.transition_ids = np.full(capacity, -1, dtype=np.int64)
        self.next_transition_id = 0

    def allocated_mb(self):
        arrays = [
            self.drones, self.patients, self.patient_masks,
            self.pending_patient_masks,
            self.local_grids, self.missions, self.action_masks,
            self.next_drones, self.next_patients, self.next_patient_masks,
            self.next_pending_patient_masks,
            self.next_local_grids, self.next_missions,
            self.next_action_masks, self.actions, self.rewards,
            self.local_rewards, self.dones, self.discounts,
            self.event_flags, self.landing_phase_flags,
            self.curriculum_stages, self.scaled_priorities,
            self.transition_ids,
        ]
        arrays.extend(
            tree.tree
            for stage_trees in self.stage_trees.values()
            for tree in stage_trees.values()
        )
        return sum(array.nbytes for array in arrays) / (1024.0 ** 2)

    def copy_observation(self, observation):
        return {
            key: np.array(value, copy=True)
            for key, value in observation.items()
        }

    def push(self, state, actions, reward, local_rewards, event_flags,
             next_state, done, curriculum_stage=None, stream_id=0):
        if curriculum_stage is None:
            curriculum_stage = len(CURRICULUM_STAGES) - 1
        curriculum_stage = int(curriculum_stage)
        if not 0 <= curriculum_stage < len(CURRICULUM_STAGES):
            raise ValueError(f'Invalid replay curriculum stage {curriculum_stage}')
        transition = (
            self.copy_observation(state),
            np.asarray(actions, dtype=np.int8).copy(),
            float(reward),
            np.asarray(local_rewards, dtype=np.float32).copy(),
            int(event_flags),
            self.copy_observation(next_state),
            bool(done),
            curriculum_stage,
        )
        queue = self.n_step_queues.setdefault(int(stream_id), deque())
        queue.append(transition)

        if done:
            while queue:
                self._store_from_n_step_queue(queue)
                queue.popleft()
            self.n_step_queues.pop(int(stream_id), None)
        elif len(queue) >= self.n_step:
            self._store_from_n_step_queue(queue)
            queue.popleft()

    def _store_from_n_step_queue(self, queue):
        state, actions, _, _, _, _, _, curriculum_stage = queue[0]
        n_step_reward = 0.0
        n_step_local_rewards = np.zeros(NUM_AGENTS, dtype=np.float32)
        n_step_event_flags = 0
        final_next_state = queue[0][5]
        final_done = False
        steps_used = 0

        for step_index, transition in enumerate(queue):
            (_, _, reward, local_rewards, event_flags,
             next_state, done, transition_stage) = transition
            if transition_stage != curriculum_stage:
                raise RuntimeError('N-step replay stream crossed curriculum stages')
            n_step_reward += (self.gamma ** step_index) * reward
            n_step_local_rewards += (
                (self.gamma ** step_index) * local_rewards
            )
            n_step_event_flags |= event_flags
            final_next_state = next_state
            final_done = done
            steps_used += 1
            if done or steps_used >= self.n_step:
                break

        index = self.position
        self._write_observation(index, state, next_state=False)
        self._write_observation(index, final_next_state, next_state=True)
        self.actions[index] = actions
        self.rewards[index] = n_step_reward
        self.local_rewards[index] = n_step_local_rewards
        self.dones[index] = final_done
        self.discounts[index] = self.gamma ** steps_used
        if self.size == self.capacity:
            overwritten_flags = int(self.event_flags[index])
            for event_flag in self.event_counts:
                if overwritten_flags & event_flag:
                    self.event_counts[event_flag] -= 1
            self.landing_phase_count -= int(
                self.landing_phase_flags[index]
            )
            overwritten_stage = int(self.curriculum_stages[index])
            if overwritten_stage >= 0:
                for tree in self.stage_trees[overwritten_stage].values():
                    tree.update(index, 0.0)
        self.event_flags[index] = n_step_event_flags
        for event_flag in self.event_counts:
            if n_step_event_flags & event_flag:
                self.event_counts[event_flag] += 1
        
        
        
        
        is_landing_phase = int(
            float(state['mission'][8]) >= 0.5
            or np.any(state['drones'][:, -1] >= 0.5)
            or bool(n_step_event_flags & EVENT_LANDING)
        )
        self.landing_phase_flags[index] = is_landing_phase
        self.landing_phase_count += is_landing_phase
        self.curriculum_stages[index] = curriculum_stage
        self.transition_ids[index] = self.next_transition_id
        self.next_transition_id += 1

        event_multiplier = self.event_priority_multiplier(n_step_event_flags)
        initial_priority = min(
            PER_PRIORITY_MAX, max(1.0, self.max_priority) * event_multiplier
        )
        scaled_priority = initial_priority ** PER_ALPHA
        self.scaled_priorities[index] = scaled_priority
        stage_trees = self.stage_trees[curriculum_stage]
        stage_trees['uniform'].update(index, 1.0)
        stage_trees['rescue'].update(
            index, scaled_priority if not is_landing_phase else 0.0
        )
        stage_trees['landing'].update(
            index, scaled_priority if is_landing_phase else 0.0
        )
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _write_observation(self, index, observation, next_state):
        prefix = 'next_' if next_state else ''
        getattr(self, f'{prefix}drones')[index] = observation['drones']
        getattr(self, f'{prefix}patients')[index] = observation['patients']
        getattr(self, f'{prefix}patient_masks')[index] = observation['patient_masks']
        getattr(self, f'{prefix}pending_patient_masks')[index] = (
            observation['pending_patient_masks']
        )
        getattr(self, f'{prefix}local_grids')[index] = observation['local_grids']
        getattr(self, f'{prefix}missions')[index] = observation['mission']
        getattr(self, f'{prefix}action_masks')[index] = observation['action_masks']

    def sample(self, batch_size, beta, device, current_stage=None):
        if self.size < batch_size:
            raise RuntimeError('Replay does not contain a complete minibatch')
        if current_stage is None:
            current_stage = len(CURRICULUM_STAGES) - 1
        current_stage = int(current_stage)
        if current_stage == len(CURRICULUM_STAGES) - 1:
            desired_stage_weights = {current_stage: 1.0}
        elif current_stage == 0:
            desired_stage_weights = {
                0: CURRICULUM_CURRENT_PROBABILITY +
                   CURRICULUM_PREVIOUS_PROBABILITY,
                len(CURRICULUM_STAGES) - 1: CURRICULUM_FULL_PROBABILITY,
            }
        else:
            desired_stage_weights = {
                current_stage: CURRICULUM_CURRENT_PROBABILITY,
                current_stage - 1: CURRICULUM_PREVIOUS_PROBABILITY,
                len(CURRICULUM_STAGES) - 1: CURRICULUM_FULL_PROBABILITY,
            }
        stage_weights = {
            stage: weight
            for stage, weight in desired_stage_weights.items()
            if weight > 0.0 and self.stage_trees[stage]['uniform'].total() > 0.0
        }
        if not stage_weights:
            stage_weights = {
                stage: trees['uniform'].total()
                for stage, trees in self.stage_trees.items()
                if trees['uniform'].total() > 0.0
            }
        weight_total = sum(stage_weights.values())
        stage_weights = {
            stage: weight / weight_total
            for stage, weight in stage_weights.items()
        }

        def allocate_counts(total_count, fractions):
            keys = list(fractions)
            exact = np.asarray(
                [total_count * fractions[key] for key in keys],
                dtype=np.float64
            )
            counts = np.floor(exact).astype(np.int64)
            remainder = int(total_count - counts.sum())
            if remainder:
                order = np.argsort(-(exact - counts), kind='stable')
                counts[order[:remainder]] += 1
            return {key: int(count) for key, count in zip(keys, counts)}

        stage_counts = allocate_counts(batch_size, stage_weights)
        sampled_indices = []
        sampled_sources = []
        sampled_stages = []
        proposal_counts = {}
        source_weights = {
            'uniform': REPLAY_UNIFORM_FRACTION,
            'rescue': REPLAY_RESCUE_FRACTION,
            'landing': REPLAY_LANDING_FRACTION,
        }
        source_ids = {'uniform': 0, 'rescue': 1, 'landing': 2}
        for stage, stage_count in stage_counts.items():
            if stage_count <= 0:
                continue
            trees = self.stage_trees[stage]
            available_sources = {
                source: weight
                for source, weight in source_weights.items()
                if weight > 0.0 and trees[source].total() > 0.0
            }
            available_total = sum(available_sources.values())
            available_sources = {
                source: weight / available_total
                for source, weight in available_sources.items()
            }
            source_counts = allocate_counts(stage_count, available_sources)
            for source, source_count in source_counts.items():
                if source_count <= 0:
                    continue
                tree = trees[source]
                segment = tree.total() / source_count
                values = segment * (
                    np.arange(source_count, dtype=np.float64)
                    + np.random.random(source_count)
                )
                source_indices, _ = tree.get_many(values)
                sampled_indices.append(source_indices)
                sampled_sources.append(np.full(
                    source_count, source_ids[source], dtype=np.int8
                ))
                sampled_stages.append(np.full(
                    source_count, stage, dtype=np.int8
                ))
                proposal_counts[(stage, source)] = source_count

        indices = np.concatenate(sampled_indices)
        sampling_sources = np.concatenate(sampled_sources)
        sampled_stage_ids = np.concatenate(sampled_stages)
        if indices.size != batch_size:
            raise RuntimeError(
                f'Stage replay sampled {indices.size}/{batch_size} transitions'
            )
        shuffle_order = np.random.permutation(batch_size)
        indices = indices[shuffle_order]
        sampling_sources = sampling_sources[shuffle_order]
        sampled_stage_ids = sampled_stage_ids[shuffle_order]

        probabilities = np.zeros(batch_size, dtype=np.float64)
        for stage in np.unique(sampled_stage_ids):
            stage_mask = sampled_stage_ids == stage
            stage_indices = indices[stage_mask]
            trees = self.stage_trees[int(stage)]
            stage_probabilities = np.zeros(stage_indices.size, dtype=np.float64)
            for source in source_weights:
                source_count = proposal_counts.get((int(stage), source), 0)
                if source_count <= 0:
                    continue
                tree = trees[source]
                leaves = tree.tree[tree.tree_capacity + stage_indices]
                stage_probabilities += (
                    source_count / batch_size
                ) * leaves / tree.total()
            probabilities[stage_mask] = stage_probabilities
        if np.any(probabilities <= 0.0):
            raise RuntimeError('Replay produced a zero-probability sample')
        priorities = self.scaled_priorities[indices]
        weights = (self.size * probabilities) ** (-beta)
        weights /= max(weights.max(), 1e-8)

        def tensor(array, dtype):
            
            
            sample = array[indices]
            return torch.as_tensor(sample, dtype=dtype, device=device)

        observations = {
            'drones': tensor(self.drones, torch.float32),
            'patients': tensor(self.patients, torch.float32),
            'patient_masks': tensor(self.patient_masks, torch.bool),
            'pending_patient_masks': tensor(
                self.pending_patient_masks, torch.bool
            ),
            'local_grids': tensor(self.local_grids, torch.float32),
            'mission': tensor(self.missions, torch.float32),
            'action_masks': tensor(self.action_masks, torch.bool),
        }
        next_observations = {
            'drones': tensor(self.next_drones, torch.float32),
            'patients': tensor(self.next_patients, torch.float32),
            'patient_masks': tensor(self.next_patient_masks, torch.bool),
            'pending_patient_masks': tensor(
                self.next_pending_patient_masks, torch.bool
            ),
            'local_grids': tensor(self.next_local_grids, torch.float32),
            'mission': tensor(self.next_missions, torch.float32),
            'action_masks': tensor(self.next_action_masks, torch.bool),
        }
        return {
            'indices': indices,
            'observations': observations,
            'actions': tensor(self.actions, torch.long),
            'rewards': tensor(self.rewards, torch.float32).unsqueeze(1),
            'local_rewards': tensor(self.local_rewards, torch.float32),
            'next_observations': next_observations,
            'dones': tensor(self.dones, torch.float32).unsqueeze(1),
            'discounts': tensor(self.discounts, torch.float32).unsqueeze(1),
            'weights': torch.as_tensor(
                weights, dtype=torch.float32, device=device
            ).unsqueeze(1),
            'sampling_probabilities': torch.as_tensor(
                probabilities, dtype=torch.float32, device=device
            ).unsqueeze(1),
            'sample_priorities': torch.as_tensor(
                np.power(priorities, 1.0 / PER_ALPHA),
                dtype=torch.float32,
                device=device
            ).unsqueeze(1),
            'event_flags': tensor(self.event_flags, torch.long),
            'landing_phase_flags': tensor(
                self.landing_phase_flags, torch.bool
            ),
            'curriculum_stages': tensor(
                self.curriculum_stages, torch.long
            ),
            'sampling_sources': torch.as_tensor(
                sampling_sources, dtype=torch.long, device=device
            ),
            'sampling_uniform_fraction': float(
                np.mean(sampling_sources == 0)
            ),
            'sampling_rescue_fraction': float(
                np.mean(sampling_sources == 1)
            ),
            'sampling_landing_fraction': float(
                np.mean(sampling_sources == 2)
            ),
            'sample_ages': torch.as_tensor(
                (self.next_transition_id - 1) - self.transition_ids[indices],
                dtype=torch.float32,
                device=device
            ),
        }

    def event_priority_multiplier(self, event_flags):
        multiplier = 1.0
        for event_flag, event_multiplier in EVENT_PRIORITY_MULTIPLIERS.items():
            if event_flags & event_flag:
                multiplier = max(multiplier, event_multiplier)
        return multiplier

    def event_fraction(self, event_flag):
        return self.event_counts[event_flag] / max(1, self.size)

    def landing_phase_fraction(self):
        return self.landing_phase_count / max(1, self.size)

    def stage_fraction(self, stage_index):
        if self.size == 0:
            return 0.0
        return float(np.mean(
            self.curriculum_stages[:self.size] == int(stage_index)
        ))

    def update_priorities(self, indices, td_errors):
        indices = np.asarray(indices, dtype=np.int64)
        td_errors = np.asarray(td_errors, dtype=np.float32)
        event_multipliers = np.fromiter((
            self.event_priority_multiplier(int(event_flags))
            for event_flags in self.event_flags[indices]
        ), dtype=np.float64, count=indices.size)
        priorities = np.minimum(
            PER_PRIORITY_MAX,
            (np.abs(td_errors) + PER_EPSILON) * event_multipliers
        )
        if priorities.size:
            self.max_priority = max(
                self.max_priority, float(priorities.max())
            )
        scaled_priorities = priorities ** PER_ALPHA
        self.scaled_priorities[indices] = scaled_priorities
        for stage in np.unique(self.curriculum_stages[indices]):
            stage_indices = indices[self.curriculum_stages[indices] == stage]
            stage_priorities = scaled_priorities[
                self.curriculum_stages[indices] == stage
            ]
            landing_mask = self.landing_phase_flags[stage_indices].astype(bool)
            stage_trees = self.stage_trees[int(stage)]
            stage_trees['rescue'].update_many(
                stage_indices,
                np.where(landing_mask, 0.0, stage_priorities)
            )
            stage_trees['landing'].update_many(
                stage_indices,
                np.where(landing_mask, stage_priorities, 0.0)
            )

    def __len__(self):
        return self.size
