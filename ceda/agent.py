"""CTDE agent: action selection, learning updates and target networks."""
import math
import numpy as np
import random
import torch
import torch.optim as optim
from contextlib import nullcontext

from . import config
from .config import (
    ACTION_DIM,
    ATTENTION_DIAGNOSTIC_INTERVAL,
    CURRICULUM_STAGES,
    EPSILON_END_STEP,
    EVENT_COLLISION,
    EVENT_DELIVERY,
    EVENT_HAZARD,
    EVENT_LANDING,
    EVENT_LANDING_PHASE,
    EVENT_OBSTACLE_COLLISION,
    EVENT_PROGRESS,
    EVENT_TERMINAL,
    GRADIENT_CLIP,
    LOCAL_TD_LOSS_WEIGHT,
    MAX_PATIENTS,
    MAX_PATIENT_WEIGHT,
    NUM_AGENTS,
    N_STEP,
    PER_BETA_END,
    PER_BETA_START,
    TD_REWARD_SCALE,
)
from .networks import QMixer, SharedLocalQNetwork
from .replay import PrioritizedJointReplayBuffer


# QMIX centralized training and decentralized execution
class CTDEAgent:

    def __init__(self, action_dim, lr, gamma, device, mixed_precision=True):
        if action_dim != ACTION_DIM:
            raise ValueError(f'Expected action_dim={ACTION_DIM}, got {action_dim}')
        self.device = device
        self.num_agents = NUM_AGENTS
        self.action_dim = action_dim
        self.gamma = gamma
        self.use_mixed_precision = (
            mixed_precision
            and device.type == 'cuda'
            and getattr(torch.cuda, 'is_bf16_supported', lambda: False)()
        )

        self.policy_net = SharedLocalQNetwork(action_dim).to(self.device)
        self.target_net = SharedLocalQNetwork(action_dim).to(self.device)
        self.mixer = QMixer().to(self.device)
        self.target_mixer = QMixer().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.target_net.eval()
        self.target_mixer.eval()

        self.online_parameters = (
            list(self.policy_net.parameters()) + list(self.mixer.parameters())
        )
        self.uses_fused_optimizer = False
        if device.type == 'cuda':
            try:
                self.optimizer = optim.Adam(
                    self.online_parameters, lr=lr, eps=1e-5, fused=True
                )
                self.uses_fused_optimizer = True
            except (TypeError, RuntimeError):
                self.optimizer = optim.Adam(
                    self.online_parameters, lr=lr, eps=1e-5
                )
        else:
            self.optimizer = optim.Adam(
                self.online_parameters, lr=lr, eps=1e-5
            )
        self.joint_buffer = PrioritizedJointReplayBuffer(
            config.BUFFER_CAPACITY, gamma, N_STEP
        )
        self.learner_steps = 0

        
        self.metric_updates = 0
        self.loss_sum = 0.0
        self.q_total_sum = 0.0
        self.local_q_sum = 0.0
        self.gradient_norm_sum = 0.0
        self.absolute_td_error_sum = 0.0
        self.importance_weight_sum = 0.0
        self.gradient_clipped_updates = 0
        self.extra_metric_sums = {}
        self.extra_metric_counts = {}

    def autocast_context(self):

        if self.use_mixed_precision:
            return torch.autocast(
                device_type='cuda', dtype=torch.bfloat16
            )
        return nullcontext()

    def _to_device(self, observation):
        return {
            key: torch.as_tensor(
                value,
                dtype=torch.bool if key in {
                    'patient_masks', 'pending_patient_masks', 'action_masks'
                }
                else torch.float32,
                device=self.device
            ).unsqueeze(0)
            for key, value in observation.items()
        }

    @staticmethod
    def attention_statistics(attention, valid_mask):
        valid = valid_mask.unsqueeze(2).expand_as(attention)
        safe_attention = attention.float() * valid.float()
        entropy = -(
            safe_attention
            * safe_attention.clamp(min=1e-8).log()
        ).sum(dim=-1)
        valid_count = valid_mask.sum(dim=-1).clamp(min=1).unsqueeze(-1)
        normalizer = valid_count.float().log().clamp(min=1.0)
        normalized_entropy = entropy / normalizer
        maximum, top_index = safe_attention.max(dim=-1)
        return normalized_entropy, maximum, top_index

    def compact_policy_diagnostics(self, q_values, network_diagnostics):
        masked_q = q_values.masked_fill(
            ~network_diagnostics['action_masks'], -1e9
        )
        top_values = masked_q.topk(k=2, dim=-1).values
        valid_count = network_diagnostics['action_masks'].sum(dim=-1)
        action_gap = torch.where(
            valid_count > 1,
            top_values[..., 0] - top_values[..., 1],
            torch.zeros_like(top_values[..., 0])
        )
        top_tie_count = (
            (q_values == top_values[..., :1])
            & network_diagnostics['action_masks']
        ).sum(dim=-1)
        exact_top_tie = top_tie_count > 1
        patient_entropy, patient_max, patient_top = self.attention_statistics(
            network_diagnostics['patient_attention'],
            network_diagnostics['patient_attention_mask']
        )
        drone_entropy, drone_max, drone_top = self.attention_statistics(
            network_diagnostics['drone_attention'],
            network_diagnostics['drone_attention_mask']
        )
        patient_attention = network_diagnostics[
            'patient_attention'
        ][..., :MAX_PATIENTS].float()
        patient_initial_weights = network_diagnostics[
            'patient_initial_weights'
        ].unsqueeze(1).unsqueeze(1)
        patient_response_ages = network_diagnostics[
            'patient_response_ages'
        ].unsqueeze(1).unsqueeze(1)
        pending_patient_attention_mask = network_diagnostics[
            'patient_attention_mask'
        ][..., :MAX_PATIENTS].unsqueeze(2)
        attention_mass_by_weight = {
            weight: float((
                patient_attention
                * (patient_initial_weights == weight).float()
            ).sum(dim=-1).mean().item())
            for weight in (1, 2, 3)
        }
        attention_enrichment_by_weight = {}
        for weight in (1, 2, 3):
            class_mask = (
                (patient_initial_weights == weight)
                & pending_patient_attention_mask
            )
            class_prevalence = (
                class_mask.float().sum(dim=-1)
                / pending_patient_attention_mask.float().sum(
                    dim=-1
                ).clamp(min=1.0)
            )
            class_mass = (
                patient_attention * class_mask.float()
            ).sum(dim=-1)
            class_prevalence = class_prevalence.expand_as(class_mass)
            class_present = class_prevalence > 0.0
            attention_enrichment_by_weight[weight] = float(
                (class_mass[class_present]
                 / class_prevalence[class_present]).mean().item()
                if class_present.any() else 0.0
            )
        return {
            'q_values': q_values[0].float().cpu().tolist(),
            'action_gap': action_gap[0].float().cpu().tolist(),
            'exact_top_tie': exact_top_tie[0].cpu().tolist(),
            'top_tie_count': top_tie_count[0].cpu().tolist(),
            'exact_q_tie_fraction': float(
                exact_top_tie.float().mean().item()
            ),
            'q_value_dtype': str(q_values.dtype),
            'patient_attention_entropy': float(patient_entropy.mean().item()),
            'patient_attention_max': float(patient_max.mean().item()),
            'patient_top_indices': patient_top[0].cpu().tolist(),
            'patient_top_weights': patient_max[0].float().cpu().tolist(),
            'patient_attention_mass_by_initial_weight': (
                attention_mass_by_weight
            ),
            'patient_attention_enrichment_by_initial_weight': (
                attention_enrichment_by_weight
            ),
            'patient_attention_weighted_response_age': float((
                patient_attention * patient_response_ages
            ).sum(dim=-1).mean().item()),
            'drone_attention_entropy': float(drone_entropy.mean().item()),
            'drone_attention_max': float(drone_max.mean().item()),
            'drone_top_indices': drone_top[0].cpu().tolist(),
            'drone_top_weights': drone_max[0].float().cpu().tolist(),
            'action_query_similarity': float(
                network_diagnostics['action_query_similarity'].item()
            ),
            'action_latent_norm': float(
                network_diagnostics['action_latent_norm'].item()
            ),
        }

    def select_actions(self, state, epsilon, return_diagnostics=False):

        if not np.all(state['action_masks'].any(axis=1)):
            raise ValueError('Every agent must have at least one valid action')
        observation = self._to_device(state)
        with torch.inference_mode():
            with self.autocast_context():
                if return_diagnostics:
                    q_values_batch, network_diagnostics = self.policy_net(
                        observation, return_diagnostics=True
                    )
                    network_diagnostics['action_masks'] = observation[
                        'action_masks'
                    ]
                    network_diagnostics['patient_initial_weights'] = (
                        observation['patients'][:, :, 4]
                        * MAX_PATIENT_WEIGHT
                    ).round().long()
                    network_diagnostics['patient_response_ages'] = (
                        observation['patients'][:, :, 9]
                    )
                else:
                    q_values_batch = self.policy_net(observation)

            
            
            
            q_values_batch = q_values_batch.float()
            q_values = q_values_batch[0]
            action_mask = observation['action_masks'][0]
            masked_q_values = q_values.masked_fill(~action_mask, -1e9)
            actions = masked_q_values.argmax(dim=-1).cpu().numpy()

        agent_epsilon = min(1.0, max(0.0, float(epsilon)))
        action_masks = state['action_masks'].astype(bool)
        for agent_index in range(self.num_agents):
            if random.random() >= agent_epsilon:
                continue
            valid_actions = np.flatnonzero(action_masks[agent_index])
            actions[agent_index] = int(random.choice(valid_actions.tolist()))
        action_list = actions.tolist()
        if return_diagnostics:
            return action_list, self.compact_policy_diagnostics(
                q_values_batch, network_diagnostics
            )
        return action_list

    def select_actions_batch(self, states, epsilon, return_diagnostics=False):

        if not states:
            return []
        observations = {
            key: torch.as_tensor(
                np.stack([state[key] for state in states]),
                dtype=torch.bool if key in {
                    'patient_masks', 'pending_patient_masks', 'action_masks'
                } else torch.float32,
                device=self.device,
            )
            for key in states[0]
        }
        with torch.no_grad(), self.autocast_context():
            q_values = self.policy_net(observations).float()
        masked_q_values = q_values.masked_fill(
            ~observations['action_masks'], -1e9
        )
        unconstrained_actions = q_values.argmax(dim=-1).cpu().numpy()
        actions = masked_q_values.argmax(dim=-1).cpu().numpy()
        agent_epsilon = min(1.0, max(0.0, float(epsilon)))
        for environment_index, state in enumerate(states):
            for agent_index in range(self.num_agents):
                if random.random() >= agent_epsilon:
                    continue
                valid_actions = np.flatnonzero(
                    state['action_masks'][agent_index].astype(bool)
                )
                actions[environment_index, agent_index] = int(
                    random.choice(valid_actions.tolist())
                )
        if return_diagnostics:
            return actions.tolist(), {
                'unconstrained_actions': unconstrained_actions.tolist(),
            }
        return actions.tolist()

    def push(self, state, actions, team_reward, local_rewards, event_flags,
             next_state, done, curriculum_stage=None, stream_id=0):
        action_array = np.asarray(actions, dtype=np.int64)
        if action_array.shape != (self.num_agents,):
            raise ValueError(
                f'actions must have shape {(self.num_agents,)}, '
                f'got {action_array.shape}'
            )
        self.joint_buffer.push(
            state,
            action_array,
            team_reward * TD_REWARD_SCALE,
            np.asarray(local_rewards, dtype=np.float32) * TD_REWARD_SCALE,
            event_flags,
            next_state,
            done,
            curriculum_stage=curriculum_stage,
            stream_id=stream_id,
        )

    def beta_at_step(self, global_step):
        progress = min(1.0, global_step / max(1, EPSILON_END_STEP))
        return PER_BETA_START + progress * (
            PER_BETA_END - PER_BETA_START
        )

    def train_step(self, batch_size, global_step, current_stage=None):
        if len(self.joint_buffer) < max(batch_size, config.REPLAY_WARMUP):
            return None

        beta = self.beta_at_step(global_step)
        batch = self.joint_buffer.sample(
            batch_size, beta, self.device, current_stage=current_stage
        )
        observations = batch['observations']
        next_observations = batch['next_observations']
        actions = batch['actions']

        collect_diagnostics = (
            (self.learner_steps + 1) % ATTENTION_DIAGNOSTIC_INTERVAL == 0
        )
        with self.autocast_context():
            if collect_diagnostics:
                all_utilities, network_diagnostics = self.policy_net(
                    observations, return_diagnostics=True
                )
            else:
                all_utilities = self.policy_net(observations)
                network_diagnostics = None
            chosen_utilities = all_utilities.gather(
                2, actions.unsqueeze(-1)
            ).squeeze(-1)
            agent_mask = (
                (1.0 - observations['drones'][:, :, 3])
                * (1.0 - observations['drones'][:, :, 4])
            )
            if collect_diagnostics:
                q_total, mixer_diagnostics = self.mixer(
                    chosen_utilities,
                    observations,
                    agent_mask,
                    return_diagnostics=True
                )
            else:
                q_total = self.mixer(
                    chosen_utilities, observations, agent_mask
                )
                mixer_diagnostics = None

            with torch.no_grad():
                
                
                next_online_utilities = self.policy_net(next_observations)
                next_online_utilities = next_online_utilities.masked_fill(
                    ~next_observations['action_masks'], -1e9
                )
                next_actions = next_online_utilities.argmax(
                    dim=-1, keepdim=True
                )
                next_target_utilities = self.target_net(next_observations)
                next_chosen_utilities = next_target_utilities.gather(
                    2, next_actions
                ).squeeze(-1)
                next_agent_mask = (
                    (1.0 - next_observations['drones'][:, :, 3])
                    * (1.0 - next_observations['drones'][:, :, 4])
                )
                next_q_total = self.target_mixer(
                    next_chosen_utilities,
                    next_observations,
                    next_agent_mask
                )
                target = (
                    batch['rewards']
                    + batch['discounts'] * (1.0 - batch['dones']) * next_q_total
                )
                local_target = (
                    batch['local_rewards']
                    + batch['discounts']
                    * (1.0 - batch['dones'])
                    * next_chosen_utilities
                    * next_agent_mask
                )

            td_error = target.float() - q_total.float()
            element_loss = torch.nn.functional.smooth_l1_loss(
                q_total.float(), target.float(), reduction='none'
            )
            team_loss = (batch['weights'] * element_loss).mean()
            local_td_error = local_target.float() - chosen_utilities.float()
            local_element_loss = torch.nn.functional.smooth_l1_loss(
                chosen_utilities.float(), local_target.float(), reduction='none'
            )
            per_sample_local_loss = (
                (local_element_loss * agent_mask).sum(dim=1)
                / agent_mask.sum(dim=1).clamp(min=1.0)
            )
            landing_sample_mask = observations['mission'][:, 8] >= 0.5
            local_loss = (
                batch['weights'].squeeze(1)
                * per_sample_local_loss
            ).mean()
            loss = team_loss + LOCAL_TD_LOSS_WEIGHT * local_loss

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if collect_diagnostics:
            module_gradient_norms = {
                'patient_encoder_gradient_norm': self.module_gradient_norm([
                    self.policy_net.patient_transformer,
                    self.policy_net.patient_action_attention,
                ]),
                'drone_encoder_gradient_norm': self.module_gradient_norm([
                    self.policy_net.drone_transformer,
                    self.policy_net.drone_action_attention,
                ]),
                'action_head_gradient_norm': self.module_gradient_norm([
                    self.policy_net.rescue_action_fusion,
                    self.policy_net.landing_action_fusion,
                    self.policy_net.navigation_feature_encoder,
                    self.policy_net.rescue_advantage_head,
                    self.policy_net.rescue_value_head,
                    self.policy_net.landing_advantage_head,
                    self.policy_net.landing_value_head,
                ]),
                'rescue_head_gradient_norm': self.module_gradient_norm([
                    self.policy_net.rescue_advantage_head,
                    self.policy_net.rescue_value_head,
                ]),
                'landing_head_gradient_norm': self.module_gradient_norm([
                    self.policy_net.landing_advantage_head,
                    self.policy_net.landing_value_head,
                ]),
                'mixer_gradient_norm': self.module_gradient_norm([
                    self.mixer
                ]),
                'mixer_state_value_gradient_norm': self.module_gradient_norm([
                    self.mixer.state_value
                ]),
            }
        else:
            module_gradient_norms = {}
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.online_parameters, GRADIENT_CLIP
        )
        self.optimizer.step()

        self.joint_buffer.update_priorities(
            batch['indices'], td_error.detach().squeeze(1).cpu().numpy()
        )
        self.learner_steps += 1
        if self.learner_steps % config.TARGET_UPDATE_STEPS == 0:
            self.update_target()

        loss_value = float(loss.item())
        self.metric_updates += 1
        self.loss_sum += loss_value
        self.q_total_sum += float(q_total.detach().mean().item())
        self.local_q_sum += float(chosen_utilities.detach().mean().item())
        self.gradient_norm_sum += float(gradient_norm.item())
        self.absolute_td_error_sum += float(
            td_error.detach().abs().mean().item()
        )
        self.importance_weight_sum += float(batch['weights'].mean().item())
        self.gradient_clipped_updates += int(
            gradient_norm.item() > GRADIENT_CLIP
        )
        valid_q = all_utilities.detach().masked_fill(
            ~observations['action_masks'], -1e9
        )
        top_q = valid_q.topk(k=2, dim=-1).values
        valid_action_count = observations['action_masks'].sum(dim=-1)
        active_action_gap = torch.where(
            valid_action_count > 1,
            top_q[..., 0] - top_q[..., 1],
            torch.zeros_like(top_q[..., 0])
        )
        greedy_q = top_q[..., 0]
        exact_top_tie = (
            (all_utilities.detach() == top_q[..., :1])
            & observations['action_masks']
        ).sum(dim=-1) > 1
        rescue_sample_mask = ~landing_sample_mask
        self.accumulate_metric('team_td_loss', team_loss.item())
        self.accumulate_metric('local_td_loss', local_loss.item())
        self.accumulate_metric(
            'unweighted_team_loss', element_loss.mean().item()
        )
        self.accumulate_metric('signed_td_error', td_error.mean().item())
        self.accumulate_metric('td_error_std', td_error.std().item())
        self.accumulate_metric('td_error_max', td_error.abs().max().item())
        self.accumulate_metric(
            'local_absolute_td_error', local_td_error.abs().mean().item()
        )
        self.accumulate_metric('target_q_total', target.mean().item())
        self.accumulate_metric(
            'q_action_gap', active_action_gap[agent_mask.bool()].mean().item()
        )
        self.accumulate_metric(
            'exact_q_tie_fraction',
            exact_top_tie[agent_mask.bool()].float().mean().item()
        )
        self.accumulate_metric(
            'chosen_greedy_q_gap',
            (greedy_q - chosen_utilities.detach())[agent_mask.bool()].mean().item()
        )
        weights = batch['weights'].detach().squeeze(1)
        self.accumulate_metric('importance_weight_std', weights.std().item())
        self.accumulate_metric('importance_weight_min', weights.min().item())
        self.accumulate_metric('importance_weight_max', weights.max().item())
        effective_sample_fraction = (
            weights.sum().square() / weights.square().sum().clamp(min=1e-8)
            / weights.numel()
        )
        self.accumulate_metric(
            'importance_effective_sample_fraction',
            effective_sample_fraction.item()
        )
        self.accumulate_metric('sample_age_mean', batch['sample_ages'].mean().item())
        self.accumulate_metric('sample_age_max', batch['sample_ages'].max().item())
        self.accumulate_metric(
            'sample_priority_mean', batch['sample_priorities'].mean().item()
        )
        self.accumulate_metric(
            'sample_priority_max', batch['sample_priorities'].max().item()
        )
        for metric_name, event_flag in {
            'sample_delivery_fraction': EVENT_DELIVERY,
            'sample_collision_fraction': EVENT_COLLISION,
            'sample_progress_fraction': EVENT_PROGRESS,
            'sample_landing_fraction': EVENT_LANDING,
            'sample_terminal_fraction': EVENT_TERMINAL,
            'sample_landing_phase_event_fraction': EVENT_LANDING_PHASE,
            'sample_obstacle_collision_fraction': EVENT_OBSTACLE_COLLISION,
            'sample_hazard_fraction': EVENT_HAZARD,
        }.items():
            self.accumulate_metric(
                metric_name,
                ((batch['event_flags'] & event_flag) != 0).float().mean().item()
            )
        self.accumulate_metric(
            'sample_landing_phase_fraction',
            batch['landing_phase_flags'].float().mean().item()
        )
        self.accumulate_metric(
            'sample_uniform_source_fraction',
            (batch['sampling_sources'] == 0).float().mean().item()
        )
        self.accumulate_metric(
            'sample_rescue_per_source_fraction',
            (batch['sampling_sources'] == 1).float().mean().item()
        )
        self.accumulate_metric(
            'sample_landing_per_source_fraction',
            (batch['sampling_sources'] == 2).float().mean().item()
        )
        for stage_index in range(len(CURRICULUM_STAGES)):
            self.accumulate_metric(
                f'sample_curriculum_stage_{stage_index}_fraction',
                (batch['curriculum_stages'] == stage_index).float().mean().item()
            )

        
        
        per_sample_team_loss = element_loss.detach().squeeze(1)
        per_sample_local_error = (
            (local_td_error.detach().abs() * agent_mask).sum(dim=1)
            / agent_mask.sum(dim=1).clamp(min=1.0)
        )
        for phase_name, sample_mask in (
                ('rescue', rescue_sample_mask),
                ('landing', landing_sample_mask)):
            if not sample_mask.any():
                continue
            phase_agent_mask = agent_mask.bool() & sample_mask.unsqueeze(1)
            self.accumulate_metric(
                f'{phase_name}_team_td_loss',
                per_sample_team_loss[sample_mask].mean().item()
            )
            self.accumulate_metric(
                f'{phase_name}_local_absolute_td_error',
                per_sample_local_error[sample_mask].mean().item()
            )
            if phase_agent_mask.any():
                self.accumulate_metric(
                    f'{phase_name}_q_action_gap',
                    active_action_gap[phase_agent_mask].mean().item()
                )
                self.accumulate_metric(
                    f'{phase_name}_exact_q_tie_fraction',
                    exact_top_tie[phase_agent_mask].float().mean().item()
                )
        self.accumulate_metric(
            'target_network_age', self.learner_steps % config.TARGET_UPDATE_STEPS
        )

        if collect_diagnostics:
            patient_entropy, patient_max, _ = self.attention_statistics(
                network_diagnostics['patient_attention'],
                network_diagnostics['patient_attention_mask']
            )
            drone_entropy, drone_max, _ = self.attention_statistics(
                network_diagnostics['drone_attention'],
                network_diagnostics['drone_attention_mask']
            )
            diagnostic_values = {
                'patient_attention_entropy': patient_entropy.mean().item(),
                'patient_attention_max': patient_max.mean().item(),
                'drone_attention_entropy': drone_entropy.mean().item(),
                'drone_attention_max': drone_max.mean().item(),
                'action_query_similarity': network_diagnostics[
                    'action_query_similarity'
                ].item(),
                'action_latent_norm': network_diagnostics[
                    'action_latent_norm'
                ].item(),
                'mixer_state_value': mixer_diagnostics[
                    'state_value'
                ].mean().item(),
                'mixer_utility_contribution': mixer_diagnostics[
                    'mixed_utility'
                ].mean().item(),
                'mixer_weight_mean': mixer_diagnostics[
                    'mixer_weight_mean'
                ].mean().item(),
                'mixer_weight_min': mixer_diagnostics[
                    'mixer_weight_min'
                ].mean().item(),
                'mixer_weight_max': mixer_diagnostics[
                    'mixer_weight_max'
                ].mean().item(),
                'utility_sensitivity_mean': mixer_diagnostics[
                    'utility_sensitivity'
                ].mean().item(),
                'utility_sensitivity_min': mixer_diagnostics[
                    'utility_sensitivity'
                ].min().item(),
                'utility_sensitivity_max': mixer_diagnostics[
                    'utility_sensitivity'
                ].max().item(),
                **module_gradient_norms,
            }
            for metric_name, metric_value in diagnostic_values.items():
                self.accumulate_metric(metric_name, metric_value)
        return loss_value

    @staticmethod
    def module_gradient_norm(modules):
        squared_norm = 0.0
        for module in modules:
            for parameter in module.parameters():
                if parameter.grad is not None:
                    squared_norm += float(
                        parameter.grad.detach().float().square().sum().item()
                    )
        return math.sqrt(squared_norm)

    def accumulate_metric(self, name, value):
        if not math.isfinite(float(value)):
            raise RuntimeError(f'Non-finite learner metric {name}: {value}')
        self.extra_metric_sums[name] = (
            self.extra_metric_sums.get(name, 0.0) + float(value)
        )
        self.extra_metric_counts[name] = (
            self.extra_metric_counts.get(name, 0) + 1
        )

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def get_metrics(self):
        count = max(1, self.metric_updates)
        metrics = {
            'loss': self.loss_sum / count if self.metric_updates else 0.0,
            'q_total': self.q_total_sum / count if self.metric_updates else 0.0,
            'local_q': self.local_q_sum / count if self.metric_updates else 0.0,
            'gradient_norm': (
                self.gradient_norm_sum / count if self.metric_updates else 0.0
            ),
            'absolute_td_error': (
                self.absolute_td_error_sum / count
                if self.metric_updates else 0.0
            ),
            'mean_importance_weight': (
                self.importance_weight_sum / count
                if self.metric_updates else 0.0
            ),
            'gradient_clip_fraction': (
                self.gradient_clipped_updates / count
                if self.metric_updates else 0.0
            ),
            'replay_size': len(self.joint_buffer),
            'replay_max_priority': self.joint_buffer.max_priority,
            'buffer_delivery_fraction': self.joint_buffer.event_fraction(
                EVENT_DELIVERY
            ),
            'buffer_collision_fraction': self.joint_buffer.event_fraction(
                EVENT_COLLISION
            ),
            'buffer_progress_fraction': self.joint_buffer.event_fraction(
                EVENT_PROGRESS
            ),
            'buffer_landing_fraction': self.joint_buffer.event_fraction(
                EVENT_LANDING
            ),
            'buffer_terminal_fraction': self.joint_buffer.event_fraction(
                EVENT_TERMINAL
            ),
            'buffer_landing_phase_fraction': (
                self.joint_buffer.landing_phase_fraction()
            ),
            'buffer_obstacle_collision_fraction': (
                self.joint_buffer.event_fraction(EVENT_OBSTACLE_COLLISION)
            ),
            'buffer_hazard_fraction': self.joint_buffer.event_fraction(
                EVENT_HAZARD
            ),
            **{
                f'buffer_curriculum_stage_{stage_index}_fraction':
                    self.joint_buffer.stage_fraction(stage_index)
                for stage_index in range(len(CURRICULUM_STAGES))
            },
            **{
                metric_name: self.extra_metric_sums[metric_name]
                / max(1, self.extra_metric_counts[metric_name])
                for metric_name in self.extra_metric_sums
            },
        }
        self.metric_updates = 0
        self.loss_sum = 0.0
        self.q_total_sum = 0.0
        self.local_q_sum = 0.0
        self.gradient_norm_sum = 0.0
        self.absolute_td_error_sum = 0.0
        self.importance_weight_sum = 0.0
        self.gradient_clipped_updates = 0
        self.extra_metric_sums = {}
        self.extra_metric_counts = {}
        return metrics
