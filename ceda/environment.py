"""Grid-world emergency drone dispatch environment."""
import heapq
import math
import numpy as np
import pygame
import random
import time
from collections import deque

from .config import (
    ACTION_DIM,
    ACTION_HOVER,
    ACTION_LAND,
    ACTION_NAMES,
    AGENT_COLLISION_PENALTY,
    APPLICATION_ACUITY_PRIORITY_THRESHOLD,
    APPLICATION_DELIVERY_SUCCESS_THRESHOLD,
    APPLICATION_LOWER_TRIAGE_FLOOR,
    APPLICATION_PRIORITY_FAIRNESS_THRESHOLD,
    APPLICATION_TRIAGE_ORDERING_THRESHOLD,
    APPLICATION_TRIAGE_RESPONSE_THRESHOLD,
    APPLICATION_TRIAGE_SUCCESS_THRESHOLD,
    BATTERY_DEPLETION_PENALTY,
    BATTERY_DRAIN_AT_LANDING_ZONE,
    BATTERY_DRAIN_IN_WIND,
    BATTERY_DRAIN_PER_STEP,
    CELL_SIZE,
    CLEAN_STEP_BONUS,
    CLOSENESS_PENALTY,
    CLOSENESS_RADIUS,
    COLLISION_PENALTY,
    COLLISION_STREAK_CAP,
    COLLISION_STREAK_PENALTY_GROWTH,
    CRITICAL_SURVIVAL_THRESHOLD_RANGE,
    CURRICULUM_STAGES,
    DEAD_LANDING_PENALTY,
    DEFAULT_LANDING_GRACE_STEPS,
    DELIVERY_COMPLETION_BONUS,
    DELIVERY_TRIAGE_ALPHA,
    DOMINATED_AGENT_CONFLICT_PENALTY,
    DOMINATED_OBSTACLE_SELECTION_PENALTY,
    DRONE_STATE_DIM,
    EARLY_LANDING_PENALTY,
    ENERGY_MARGIN_SHAPING_FACTOR,
    ENERGY_STANDBY_HOVER_PENALTY,
    ENERGY_USAGE_PENALTY_PER_UNIT,
    EVENT_COLLISION,
    EVENT_DELIVERY,
    EVENT_HAZARD,
    EVENT_LANDING,
    EVENT_LANDING_PHASE,
    EVENT_OBSTACLE_COLLISION,
    EVENT_PROGRESS,
    EVENT_TERMINAL,
    FAIRNESS_OUTCOME_REWARD,
    GOAL_REWARD,
    GRID_SIZE,
    HAZARD_MAX_RECTANGLE_OVERLAP,
    HAZARD_MAX_SAFE_DETOUR_RATIO,
    HAZARD_PLACEMENT_ATTEMPTS,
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
    LEVEL1_PATIENT_WEIGHT,
    LEVEL2_PATIENT_WEIGHT,
    LEVEL3_PATIENT_WEIGHT,
    LOCAL_GRID_RADIUS,
    LOCAL_GRID_SIZE,
    LOW_BATTERY_PENALTY,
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
    MAX_PATIENT_WEIGHT,
    MAX_STEPS,
    MISSION_FAILURE_PENALTY,
    MISSION_SUCCESS_REWARD,
    MOVEMENT_OFFSETS,
    NUM_AGENTS,
    NUM_INITIAL_PATIENTS,
    NUM_LOW_SIGNAL_ZONE_RECTANGLES,
    NUM_OBSTACLES,
    NUM_WIND_ZONE_RECTANGLES,
    PATIENT_DEATH_PENALTY,
    PATIENT_STATE_DIM,
    POST_DEPLETION_REMINDER_PENALTY,
    POST_DEPLETION_REMINDER_STEPS,
    PRIORITY_DEATH_PENALTY_GROWTH,
    PRIORITY_SERVICE_POTENTIAL_SCALE,
    RESCUE_OUTCOME_LINEAR_REWARD,
    RESCUE_OUTCOME_QUADRATIC_REWARD,
    RESPONSE_TIME_DELIVERY_REWARD,
    RESPONSE_WAIT_PENALTY_PER_PATIENT,
    SAFE_RETURN_BASE_REWARD,
    SAFE_RETURN_BATTERY_BUFFER,
    SAFE_RETURN_QUALITY_REWARD,
    SAFE_RETURN_RESERVE_PENALTY,
    SERIOUS_SURVIVAL_THRESHOLD_RANGE,
    SHAPING_FACTOR,
    STEP_PENALTY,
    SURVIVAL_DECAY_RANGES,
    SURVIVAL_OFFSET_RANGES,
    TRIAGE_CLASS_DELIVERY_TARGETS,
    TRIAGE_ORDERING_OUTCOME_REWARD,
    TRIAGE_RESPONSE_OUTCOME_REWARD,
    WINDOW_SIZE,
    WIND_APPEAR_INTERVAL,
    WIND_DOMINATED_SELECTION_PENALTY,
    WIND_ENTRY_PENALTY,
    WIND_MOVEMENT_FAILURE_PROB,
    WIND_PENALTY,
    WIND_SHORTCUT_SELECTION_PENALTY,
)


# Environment and mission dynamics
class Environment:

    def __init__(
        self,
        fixed_layout,
        episode_max_steps=MAX_STEPS,
        landing_grace_steps=DEFAULT_LANDING_GRACE_STEPS,
    ):
        self.grid_size = GRID_SIZE
        self.cell_size = CELL_SIZE
        self.fixed_layout = fixed_layout
        self.episode_max_steps = episode_max_steps
        self.landing_grace_steps = int(landing_grace_steps)
        self.landing_deadline = -1
        self.landing_completion_step = -1
        self.curriculum_stage = len(CURRICULUM_STAGES) - 1
        self.curriculum_stage_name = CURRICULUM_STAGES[-1]['name']
        self.episode_initial_patients = NUM_INITIAL_PATIENTS
        self.episode_max_patients = MAX_PATIENTS
        self.dynamic_spawning = True
        self.hazard_fraction = 1.0
        default_stage = CURRICULUM_STAGES[-1]
        self.hazard_penalty_scale = float(
            default_stage['hazard_penalty_scale']
        )
        self.episode_patient_timer = int(default_stage['patient_timer'])
        self.patient_spawn_interval = int(default_stage['spawn_interval'])
        self.patient_spawn_jitter = int(default_stage['spawn_jitter'])
        self.minimum_patient_spawn_batch = int(
            default_stage['spawn_batch_min']
        )
        self.maximum_patient_spawn_batch = int(
            default_stage['spawn_batch_max']
        )
        self.final_patient_spawn_step = int(
            default_stage['final_spawn_step']
        )

        
        self.obstacles = set(self.generate_obstacles())
        self.obstacle_raster = self.cells_to_raster(self.obstacles)

        
        self.start_positions = [(2, 2), (2, 26), (4, 38), (6, 52), (8, 64)]
        self.patient_positions = [
            (26, 26), (26, 2), (50, 50), (50, 2),
            (70, 20), (20, 70), (80, 60), (60, 80),
        ]
        self.landing_zones = [
            (96, 96), (96, 90), (92, 92), (92, 96), (94, 94)
        ]

        
        
        
        if (NUM_AGENTS > len(self.start_positions)
                or MAX_PATIENTS > len(self.patient_positions)):
            self.generate_random_positions(
                maximum_path_distance=int(
                    default_stage['maximum_path_distance']
                ),
                active_patient_count=MAX_PATIENTS,
                maximum_landing_path_distance=int(
                    default_stage['maximum_landing_path_distance']
                ),
            )

        self.agents = list(self.start_positions)
        self.batteries = [MAX_BATTERY] * NUM_AGENTS
        self.landed = [False] * NUM_AGENTS
        self.battery_depleted = [False] * NUM_AGENTS
        self.drone_died = [False] * NUM_AGENTS
        self.death_reminder_steps_remaining = [0] * NUM_AGENTS
        self.dead_landing_penalized = [False] * NUM_AGENTS
        self.previous_actions = [ACTION_HOVER] * NUM_AGENTS
        self.previous_displacements = [(0, 0)] * NUM_AGENTS
        self.previous_collision_flags = [False] * NUM_AGENTS
        self.collision_streaks = [0] * NUM_AGENTS
        self.obstacle_collision_streaks = [0] * NUM_AGENTS
        self.collision_pair_streaks = {}
        self.landing_zone_arrival_steps = [-1] * NUM_AGENTS
        self.episode_mode = "full_mission"
        self.curriculum_max_distance = 0
        self.curriculum_max_landing_distance = int(
            default_stage['maximum_landing_path_distance']
        )
        self.curriculum_initial_distances = [0] * NUM_AGENTS
        self.curriculum_start_step = 0
        self.agent_path_lengths = [0] * NUM_AGENTS
        self.agent_unique_positions = [set([self.agents[i]]) for i in range(NUM_AGENTS)]

        self.patients_delivered = [False] * MAX_PATIENTS
        self.patients_actually_delivered = [False] * MAX_PATIENTS
        self.patients_died = [False] * MAX_PATIENTS
        self.patient_timers = [self.episode_patient_timer] * MAX_PATIENTS
        self.patient_initial_timers = (
            [self.episode_patient_timer] * MAX_PATIENTS
        )
        self.patient_weights = [self.random_weight() for _ in range(MAX_PATIENTS)]
        self.initial_patient_weights = self.patient_weights.copy()
        self.updated_patient_weights = [float(value) for value in self.patient_weights]
        self.patient_decay_rates = [0.0] * MAX_PATIENTS
        self.patient_survival_offsets = [0.0] * MAX_PATIENTS
        self.patient_serious_thresholds = [0.0] * MAX_PATIENTS
        self.patient_critical_thresholds = [0.0] * MAX_PATIENTS
        self.patient_survival_probabilities = [1.0] * MAX_PATIENTS
        for patient_idx in range(MAX_PATIENTS):
            self.sample_patient_survival_profile(patient_idx)
        self.patient_active = [i < NUM_INITIAL_PATIENTS for i in range(MAX_PATIENTS)]
        self.patient_spawn_steps = [
            0 if i < NUM_INITIAL_PATIENTS else -1 for i in range(MAX_PATIENTS)
        ]
        self.patient_resolution_steps = [-1] * MAX_PATIENTS
        self.patient_delivery_agents = [-1] * MAX_PATIENTS
        self.episode_step = 0
        self.new_patient_timer = (
            self.sample_spawn_interval()
            if self.dynamic_spawning and not self.all_patients_spawned()
            else 0
        )
        self.first_delivery_step = -1
        self.last_delivery_step = -1
        self.all_patients_resolved_step = -1
        self.irrecoverable_step = -1
        self.termination_reason = "in_progress"

        
        self.wind_zones = set()
        self.wind_rectangles = []
        self.wind_raster = self.cells_to_raster(self.wind_zones)
        self.wind_timer = WIND_APPEAR_INTERVAL
        self.low_signal_zones = set()
        self.low_signal_rectangles = []
        self.low_signal_raster = self.cells_to_raster(self.low_signal_zones)
        self.low_signal_timer = LOW_SIGNAL_APPEAR_INTERVAL
        self.hazard_route_records = []
        self.hazard_route_challenges = []
        self.hazard_reserved_cells = set()
 
        self.astar_paths = self.compute_astar_paths()
        self.hazard_candidates = list({
            position for path in self.astar_paths for position in path
        })
        self.refresh_landing_distance_maps()

    def random_weight(self):
        x = random.randint(1, 3)
        if x == 1: return LEVEL1_PATIENT_WEIGHT
        if x == 2: return LEVEL2_PATIENT_WEIGHT
        return LEVEL3_PATIENT_WEIGHT

    def cells_to_raster(self, cells):

        raster = np.zeros(
            (self.grid_size, self.grid_size), dtype=np.uint8
        )
        if cells:
            coordinates = np.asarray(list(cells), dtype=np.int64)
            raster[coordinates[:, 1], coordinates[:, 0]] = 1
        return raster

    def sample_spawn_interval(self):
        minimum_interval = max(
            1, self.patient_spawn_interval - self.patient_spawn_jitter
        )
        maximum_interval = max(
            minimum_interval,
            self.patient_spawn_interval + self.patient_spawn_jitter,
        )
        sampled_interval = random.randint(
            minimum_interval, maximum_interval
        )
        
        
        steps_until_final_spawn = max(
            1,
            self.final_patient_spawn_step
            - int(getattr(self, 'episode_step', 0)),
        )
        return min(sampled_interval, steps_until_final_spawn)

    def sample_patient_survival_profile(self, patient_idx):

        weight = int(self.initial_patient_weights[patient_idx])
        self.patient_decay_rates[patient_idx] = random.uniform(
            *SURVIVAL_DECAY_RANGES[weight]
        )
        self.patient_survival_offsets[patient_idx] = random.uniform(
            *SURVIVAL_OFFSET_RANGES[weight]
        )
        serious = random.uniform(*SERIOUS_SURVIVAL_THRESHOLD_RANGE)
        critical_upper = min(
            CRITICAL_SURVIVAL_THRESHOLD_RANGE[1], serious - 0.05
        )
        critical = random.uniform(
            CRITICAL_SURVIVAL_THRESHOLD_RANGE[0], critical_upper
        )
        self.patient_serious_thresholds[patient_idx] = serious
        self.patient_critical_thresholds[patient_idx] = critical
        self.patient_survival_probabilities[patient_idx] = 1.0 / (
            1.0 + math.exp(-self.patient_survival_offsets[patient_idx])
        )

    def update_patient_deterioration(self, patient_idx):

        elapsed = max(
            0, self.episode_step - self.patient_spawn_steps[patient_idx]
        )
        exponent = (
            self.patient_decay_rates[patient_idx] * elapsed
            - self.patient_survival_offsets[patient_idx]
        )
        survival = 1.0 / (1.0 + math.exp(min(60.0, exponent)))
        self.patient_survival_probabilities[patient_idx] = survival
        if survival <= self.patient_critical_thresholds[patient_idx]:
            deterioration_class = LEVEL3_PATIENT_WEIGHT
        elif survival <= self.patient_serious_thresholds[patient_idx]:
            deterioration_class = LEVEL2_PATIENT_WEIGHT
        else:
            deterioration_class = LEVEL1_PATIENT_WEIGHT
        
        current_weight = max(
            int(self.initial_patient_weights[patient_idx]),
            deterioration_class,
        )
        self.patient_weights[patient_idx] = current_weight
        self.updated_patient_weights[patient_idx] = float(current_weight)

    def manhattan_distance(self, pos, goal):
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def direction_vector(self, pos, target):
        dx = target[0] - pos[0]
        dy = target[1] - pos[1]
        dist = math.sqrt(dx**2 + dy**2)
        if dist > 0:
            return dx / dist, dy / dist
        return 0.0, 0.0

    def shortest_path_distance_map(self, goal):

        unreachable = self.grid_size * self.grid_size
        distances = np.full(
            (self.grid_size, self.grid_size), unreachable, dtype=np.int16
        )
        if goal in self.obstacles:
            raise RuntimeError(f'Landing zone {goal} overlaps an obstacle')
        distances[goal[0], goal[1]] = 0
        search_queue = deque([goal])
        while search_queue:
            x, y = search_queue.popleft()
            next_distance = int(distances[x, y]) + 1
            for dx, dy in MOVEMENT_OFFSETS:
                neighbor = (x + dx, y + dy)
                if not (
                    0 <= neighbor[0] < self.grid_size
                    and 0 <= neighbor[1] < self.grid_size
                ):
                    continue
                if neighbor in self.obstacles:
                    continue
                if distances[neighbor[0], neighbor[1]] <= next_distance:
                    continue
                distances[neighbor[0], neighbor[1]] = next_distance
                search_queue.append(neighbor)
        return distances

    def refresh_landing_distance_maps(self):

        self.landing_distance_maps = [
            self.shortest_path_distance_map(zone)
            for zone in self.landing_zones
        ]
        unreachable = self.grid_size * self.grid_size
        self.landing_distance_scales = []
        for distance_map in self.landing_distance_maps:
            reachable = distance_map[distance_map < unreachable]
            self.landing_distance_scales.append(
                max(1, int(reachable.max()))
            )

    def movement_success_probability(self, position):

        success_probability = 1.0
        if position in self.low_signal_zones:
            success_probability *= 1.0 - LOW_SIGNAL_FAILURE_PROB
        if position in self.wind_zones:
            success_probability *= 1.0 - WIND_MOVEMENT_FAILURE_PROB
        return max(1e-6, success_probability)

    def expected_transition_battery_cost(self, origin, destination):

        success_probability = self.movement_success_probability(origin)
        expected_failed_attempts = (
            (1.0 - success_probability) / success_probability
        )
        failed_attempt_cost = (
            BATTERY_DRAIN_PER_STEP
            + (BATTERY_DRAIN_IN_WIND if origin in self.wind_zones else 0.0)
        )
        successful_attempt_cost = (
            BATTERY_DRAIN_PER_STEP
            + (
                BATTERY_DRAIN_IN_WIND
                if destination in self.wind_zones else 0.0
            )
        )
        return (
            successful_attempt_cost
            + expected_failed_attempts * failed_attempt_cost
        )

    def return_energy_cost_map(self, goal):

        distances = np.full(
            (self.grid_size, self.grid_size), np.inf, dtype=np.float64
        )
        distances[goal[0], goal[1]] = 0.0
        open_set = [(0.0, goal)]
        while open_set:
            current_cost, current = heapq.heappop(open_set)
            x, y = current
            if current_cost > float(distances[x, y]) + 1e-10:
                continue
            for dx, dy in MOVEMENT_OFFSETS:
                predecessor = (x + dx, y + dy)
                if not (
                    0 <= predecessor[0] < self.grid_size
                    and 0 <= predecessor[1] < self.grid_size
                ):
                    continue
                if predecessor in self.obstacles:
                    continue
                transition_cost = self.expected_transition_battery_cost(
                    predecessor, current
                )
                candidate_cost = current_cost + transition_cost
                if candidate_cost + 1e-8 >= float(
                        distances[predecessor[0], predecessor[1]]):
                    continue
                distances[predecessor[0], predecessor[1]] = candidate_cost
                heapq.heappush(open_set, (candidate_cost, predecessor))
        return distances

    def refresh_return_energy_maps(self):

        self.return_energy_maps = [
            self.return_energy_cost_map(zone) for zone in self.landing_zones
        ]

    def landing_shortest_distance(self, agent_idx, position):
        return int(
            self.landing_distance_maps[agent_idx][position[0], position[1]]
        )

    def required_return_battery(self, agent_idx, position):

        if hasattr(self, 'return_energy_maps'):
            route_energy = float(
                self.return_energy_maps[agent_idx][position[0], position[1]]
            )
        else:
            route_energy = (
                self.landing_shortest_distance(agent_idx, position)
                * BATTERY_DRAIN_PER_STEP
            )
        if not math.isfinite(route_energy):
            return float('inf')
        return route_energy + SAFE_RETURN_BATTERY_BUFFER

    def safe_return_battery_margin(self, agent_idx, position=None):

        if position is None:
            position = self.agents[agent_idx]
        return (
            self.batteries[agent_idx]
            - self.required_return_battery(agent_idx, position)
        )

    def energy_return_required(self, agent_idx, position=None):

        if self.landed[agent_idx] or self.battery_depleted[agent_idx]:
            return False
        return bool(
            self.batteries[agent_idx] <= LOW_BATTERY_THRESHOLD
            or self.safe_return_battery_margin(agent_idx, position)
            <= 0.0
        )

    def landing_permitted(self, agent_idx):

        return bool(
            not self.landed[agent_idx]
            and not self.drone_died[agent_idx]
            and tuple(self.agents[agent_idx])
            == tuple(self.landing_zones[agent_idx])
            and (
                self.all_patients_resolved()
                or self.energy_return_required(agent_idx)
            )
        )

    def largest_traversable_component(self):

        if hasattr(self, '_largest_traversable_component'):
            return self._largest_traversable_component
        unvisited = {
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in self.obstacles
        }
        largest_component = set()
        while unvisited:
            start = unvisited.pop()
            component = {start}
            search_queue = deque([start])
            while search_queue:
                x, y = search_queue.popleft()
                for dx, dy in MOVEMENT_OFFSETS:
                    neighbor = (x + dx, y + dy)
                    if neighbor not in unvisited:
                        continue
                    unvisited.remove(neighbor)
                    component.add(neighbor)
                    search_queue.append(neighbor)
            if len(component) > len(largest_component):
                largest_component = component
        self._largest_traversable_component = frozenset(largest_component)
        return self._largest_traversable_component

    def configure_curriculum_stage(self, stage_index):

        stage_index = int(stage_index)
        if not 0 <= stage_index < len(CURRICULUM_STAGES):
            raise ValueError(f'Invalid curriculum stage {stage_index}')
        stage = CURRICULUM_STAGES[stage_index]
        self.curriculum_stage = stage_index
        self.curriculum_stage_name = str(stage['name'])
        self.episode_initial_patients = int(stage['initial_patients'])
        self.episode_max_patients = int(stage['max_patients'])
        self.dynamic_spawning = bool(stage['dynamic_spawning'])
        self.hazard_fraction = float(stage['hazard_fraction'])
        self.hazard_penalty_scale = float(stage['hazard_penalty_scale'])
        self.curriculum_max_distance = int(stage['maximum_path_distance'])
        self.curriculum_max_landing_distance = int(
            stage['maximum_landing_path_distance']
        )
        self.episode_patient_timer = int(stage['patient_timer'])
        self.patient_spawn_interval = int(stage['spawn_interval'])
        self.patient_spawn_jitter = int(stage['spawn_jitter'])
        self.minimum_patient_spawn_batch = int(stage['spawn_batch_min'])
        self.maximum_patient_spawn_batch = int(stage['spawn_batch_max'])
        self.final_patient_spawn_step = int(stage['final_spawn_step'])
        self.episode_mode = (
            'full_mission'
            if stage_index == len(CURRICULUM_STAGES) - 1
            else f'curriculum_stage_{stage_index}'
        )

    def current_episode_deadline(self):
        return (
            self.landing_deadline
            if self.landing_deadline >= 0 else self.episode_max_steps
        )

    def nearest_undelivered_patient(self, pos):
        best_idx = None
        best_dist = float('inf')
        for p in range(MAX_PATIENTS):
            if not self.patient_active[p]:
                continue
            if not self.patients_delivered[p]:
                d = self.manhattan_distance(pos, self.patient_positions[p])
                if d < best_dist:
                    best_dist = d
                    best_idx = p
        return best_idx

    def generate_obstacles(self):
        protected = {
            (2, 2), (2, 26), (4, 38), (6, 52), (8, 64),
            (26, 26), (26, 2), (50, 50), (50, 2),
            (70, 20), (20, 70), (80, 60), (60, 80),
            (96, 96), (96, 90), (92, 92), (92, 96), (94, 94),
        }
        obstacles = set()

        
        
        
        for y in range(6, 24):
            if y not in [10, 11, 12, 18, 19, 20]:
                obstacles.add((14, y))

        while len(obstacles) < NUM_OBSTACLES:
            x = random.randint(2, self.grid_size - 3)
            y = random.randint(2, self.grid_size - 3)
            if (x, y) not in protected:
                neighbors = [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]
                blocked = sum(
                    1 for n in neighbors
                    if n in obstacles or n[0] < 0 or n[0] >= self.grid_size
                       or n[1] < 0 or n[1] >= self.grid_size
                )
                if blocked < 3:
                    obstacles.add((x, y))

        return list(obstacles)

    def a_star(self, start, goal, additional_blocked=None):

        additional_blocked = set(additional_blocked or ())
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score   = {start: 0}

        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path
            x, y = current
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nb = (x+dx, y+dy)
                if not (0 <= nb[0] < self.grid_size and 0 <= nb[1] < self.grid_size):
                    continue
                if nb in self.obstacles or nb in additional_blocked:
                    continue
                tg = g_score[current] + 1
                if nb not in g_score or tg < g_score[nb]:
                    came_from[nb] = current
                    g_score[nb]   = tg
                    heapq.heappush(open_set, (tg + self.manhattan_distance(nb, goal), nb))
        return []

    def compute_astar_paths(self):

        best_patient_routes = {}
        for agent_idx, ag_pos in enumerate(self.agents):
            parents = {ag_pos: None}
            search_queue = deque([ag_pos])
            while search_queue:
                current = search_queue.popleft()
                x, y = current
                for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                    neighbor = (x + dx, y + dy)
                    if not (
                        0 <= neighbor[0] < self.grid_size
                        and 0 <= neighbor[1] < self.grid_size
                    ):
                        continue
                    if neighbor in self.obstacles or neighbor in parents:
                        continue
                    parents[neighbor] = current
                    search_queue.append(neighbor)

            for patient_idx in range(self.episode_max_patients):
                pat_pos = self.patient_positions[patient_idx]
                if pat_pos not in parents:
                    continue
                path = []
                current = pat_pos
                while current is not None:
                    path.append(current)
                    current = parents[current]
                path.reverse()
                candidate = {
                    'agent': int(agent_idx),
                    'patient': int(patient_idx),
                    'initial_weight': int(
                        self.initial_patient_weights[patient_idx]
                    ),
                    'path': path,
                }
                previous = best_patient_routes.get(patient_idx)
                if (previous is None
                        or len(path) < len(previous['path'])
                        or (
                            len(path) == len(previous['path'])
                            and agent_idx < previous['agent']
                        )):
                    best_patient_routes[patient_idx] = candidate
        self.hazard_route_records = [
            best_patient_routes[patient_idx]
            for patient_idx in sorted(best_patient_routes)
        ]
        return [record['path'] for record in self.hazard_route_records]

    def rectangle_cells(self, center, width, height):

        center_x, center_y = center
        left = max(0, min(center_x - width // 2, self.grid_size - width))
        top = max(0, min(center_y - height // 2, self.grid_size - height))
        rectangle = (left, top, width, height)
        cells = {
            (x, y)
            for x in range(left, left + width)
            for y in range(top, top + height)
        }
        return rectangle, cells

    def generate_hazard_rectangles(self, rectangle_count, hazard_kind):

        rectangle_count = int(rectangle_count)
        if rectangle_count <= 0:
            return set(), []

        route_groups = {weight: [] for weight in (1, 2, 3)}
        for record in getattr(self, 'hazard_route_records', []):
            if len(record['path']) >= 3:
                route_groups[record['initial_weight']].append(record)
        for routes in route_groups.values():
            random.shuffle(routes)
        weight_order = [
            weight for weight in (1, 2, 3) if route_groups[weight]
        ]
        random.shuffle(weight_order)
        all_routes = [
            route for weight in weight_order for route in route_groups[weight]
        ]

        protected = set(self.start_positions)
        protected.update(self.patient_positions[:self.episode_max_patients])
        protected.update(self.landing_zones)
        reserved_cells = set(getattr(self, 'hazard_reserved_cells', set()))
        cells = set()
        rectangles = []
        challenge_records = []
        for rectangle_index in range(rectangle_count):
            accepted = None
            for _attempt in range(HAZARD_PLACEMENT_ATTEMPTS):
                if not all_routes:
                    break
                desired_weight = weight_order[
                    rectangle_index % len(weight_order)
                ]
                
                
                
                candidate_routes = (
                    route_groups[desired_weight]
                    if _attempt < int(0.75 * HAZARD_PLACEMENT_ATTEMPTS)
                    else all_routes
                )
                route = candidate_routes[
                    (rectangle_index + _attempt) % len(candidate_routes)
                ]
                path = route['path']
                route_fraction = random.uniform(
                    HAZARD_ROUTE_MIN_FRACTION,
                    HAZARD_ROUTE_MAX_FRACTION,
                )
                path_index = int(round(route_fraction * (len(path) - 1)))
                path_index = max(1, min(len(path) - 2, path_index))
                
                
                
                
                
                route_steps = max(1, len(path) - 1)
                if self.curriculum_stage == 0:
                    maximum_width = min(
                        HAZARD_RECTANGLE_MAX_WIDTH,
                        max(2, route_steps // 3),
                    )
                    maximum_height = min(
                        HAZARD_RECTANGLE_MAX_HEIGHT,
                        max(2, route_steps // 3),
                    )
                    minimum_width = 2
                    minimum_height = 2
                else:
                    minimum_width = HAZARD_RECTANGLE_MIN_WIDTH
                    maximum_width = HAZARD_RECTANGLE_MAX_WIDTH
                    minimum_height = HAZARD_RECTANGLE_MIN_HEIGHT
                    maximum_height = HAZARD_RECTANGLE_MAX_HEIGHT
                width = random.randint(minimum_width, maximum_width)
                height = random.randint(minimum_height, maximum_height)
                rectangle, rectangle_cell_set = self.rectangle_cells(
                    path[path_index], width, height
                )
                if rectangle_cell_set & protected:
                    continue
                overlap_fraction = (
                    len(rectangle_cell_set & reserved_cells)
                    / max(1, len(rectangle_cell_set))
                )
                if overlap_fraction > HAZARD_MAX_RECTANGLE_OVERLAP:
                    continue
                path_intersection = [
                    position for position in path
                    if position in rectangle_cell_set
                ]
                if not path_intersection:
                    continue
                safe_path = self.a_star(
                    path[0],
                    path[-1],
                    additional_blocked=(
                        reserved_cells | cells | rectangle_cell_set
                    ),
                )
                if not safe_path:
                    continue
                baseline_steps = max(1, len(path) - 1)
                safe_steps = max(1, len(safe_path) - 1)
                detour_ratio = safe_steps / baseline_steps
                if detour_ratio > HAZARD_MAX_SAFE_DETOUR_RATIO:
                    continue
                accepted = (
                    route,
                    rectangle,
                    rectangle_cell_set,
                    path_intersection,
                    safe_steps,
                    detour_ratio,
                    route_fraction,
                )
                break
            if accepted is None:
                continue
            (
                route,
                rectangle,
                rectangle_cell_set,
                path_intersection,
                safe_steps,
                detour_ratio,
                route_fraction,
            ) = accepted
            rectangles.append(rectangle)
            cells.update(rectangle_cell_set)
            reserved_cells.update(rectangle_cell_set)
            challenge_records.append({
                'hazard_kind': str(hazard_kind),
                'agent': int(route['agent']),
                'patient': int(route['patient']),
                'initial_weight': int(route['initial_weight']),
                'baseline_path_steps': int(len(route['path']) - 1),
                'safe_detour_steps': int(safe_steps),
                'safe_detour_ratio': float(detour_ratio),
                'route_fraction': float(route_fraction),
                'path_intersection_cells': int(len(path_intersection)),
                'rectangle': [int(value) for value in rectangle],
                'safe_detour_exists': True,
            })
        self.hazard_reserved_cells = reserved_cells
        self.hazard_route_challenges.extend(challenge_records)
        return cells, rectangles

    def update_wind_zones(self, force=False):
        if self.wind_timer > 0:
            if not force:
                self.wind_timer -= 1
                if self.wind_timer > 0:
                    return
        rectangle_count = int(round(
            NUM_WIND_ZONE_RECTANGLES * self.hazard_fraction
        ))
        self.hazard_reserved_cells = set()
        self.hazard_route_challenges = []
        self.wind_zones, self.wind_rectangles = (
            self.generate_hazard_rectangles(rectangle_count, 'wind')
        )
        self.wind_raster = self.cells_to_raster(self.wind_zones)
        self.wind_timer = WIND_APPEAR_INTERVAL

    def update_low_signal_zones(self, force=False):
        if self.low_signal_timer > 0:
            if not force:
                self.low_signal_timer -= 1
                if self.low_signal_timer > 0:
                    return
        rectangle_count = int(round(
            NUM_LOW_SIGNAL_ZONE_RECTANGLES * self.hazard_fraction
        ))
        self.low_signal_zones, self.low_signal_rectangles = (
            self.generate_hazard_rectangles(rectangle_count, 'low_signal')
        )
        self.low_signal_raster = self.cells_to_raster(
            self.low_signal_zones
        )
        self.low_signal_timer = LOW_SIGNAL_APPEAR_INTERVAL

    def get_state(self):
        if any(
                bool(self.drone_died[agent_idx])
                != bool(self.battery_depleted[agent_idx])
                for agent_idx in range(NUM_AGENTS)):
            raise RuntimeError(
                'Drone died flags diverged from battery-depletion status'
            )
        drones = np.zeros((NUM_AGENTS, DRONE_STATE_DIM), dtype=np.float32)
        local_grids = np.zeros(
            (NUM_AGENTS, 3, LOCAL_GRID_SIZE, LOCAL_GRID_SIZE),
            dtype=np.uint8,
        )
        action_masks = np.zeros((NUM_AGENTS, ACTION_DIM), dtype=np.uint8)

        
        
        
        
        radius = LOCAL_GRID_RADIUS
        padded_local_layers = np.stack([
            np.pad(
                self.obstacle_raster,
                radius,
                mode='constant',
                constant_values=1,
            ),
            np.pad(self.wind_raster, radius, mode='constant'),
            np.pad(self.low_signal_raster, radius, mode='constant'),
        ])

        for agent_idx in range(NUM_AGENTS):
            x, y = self.agents[agent_idx]
            lz_x, lz_y = self.landing_zones[agent_idx]
            previous_action_one_hot = [0.0] * ACTION_DIM
            previous_action_one_hot[self.previous_actions[agent_idx]] = 1.0
            drones[agent_idx] = [
                x / self.grid_size,
                y / self.grid_size,
                self.batteries[agent_idx] / MAX_BATTERY,
                1.0 if self.landed[agent_idx] else 0.0,
                
                
                1.0 if self.drone_died[agent_idx] else 0.0,
                lz_x / self.grid_size,
                lz_y / self.grid_size,
                float(self.previous_displacements[agent_idx][0]),
                float(self.previous_displacements[agent_idx][1]),
                1.0 if self.previous_collision_flags[agent_idx] else 0.0,
                min(1.0, self.collision_streaks[agent_idx] / COLLISION_STREAK_CAP),
                *previous_action_one_hot,
                self.landing_shortest_distance(agent_idx, (x, y))
                / self.landing_distance_scales[agent_idx],
                float(np.clip(
                    self.safe_return_battery_margin(agent_idx, (x, y))
                    / MAX_BATTERY,
                    -1.0,
                    1.0,
                )),
                1.0 if (x, y) in self.wind_zones else 0.0,
                1.0 if (x, y) in self.low_signal_zones else 0.0,
                1.0 if (
                    self.all_patients_resolved()
                    or self.energy_return_required(agent_idx, (x, y))
                ) else 0.0,
            ]
            if self.landed[agent_idx] or self.drone_died[agent_idx]:
                action_masks[agent_idx, ACTION_HOVER] = 1
            elif self.landing_permitted(agent_idx):
                
                
                action_masks[agent_idx, ACTION_LAND] = 1
            else:
                action_masks[agent_idx, :ACTION_HOVER + 1] = 1
                action_masks[agent_idx, ACTION_HOVER] = 1

            local_grids[agent_idx] = padded_local_layers[
                :,
                y:y + LOCAL_GRID_SIZE,
                x:x + LOCAL_GRID_SIZE,
            ]

        patients = np.zeros((MAX_PATIENTS, PATIENT_STATE_DIM), dtype=np.float32)
        patient_masks = np.zeros(MAX_PATIENTS, dtype=np.uint8)
        pending_patient_masks = np.zeros(MAX_PATIENTS, dtype=np.uint8)
        for patient_idx in range(MAX_PATIENTS):
            if not self.patient_active[patient_idx]:
                continue

            patient_masks[patient_idx] = 1
            px, py = self.patient_positions[patient_idx]
            pending = not self.patients_delivered[patient_idx]
            pending_patient_masks[patient_idx] = int(pending)
            elapsed_response_fraction = float(np.clip(
                (
                    self.episode_step
                    - self.patient_spawn_steps[patient_idx]
                ) / max(1, self.patient_initial_timers[patient_idx]),
                0.0,
                1.0,
            ))
            patients[patient_idx] = [
                px / self.grid_size,
                py / self.grid_size,
                max(0.0, self.patient_timers[patient_idx]) / MAX_PATIENT_TIMER,
                self.patient_weights[patient_idx] / MAX_PATIENT_WEIGHT,
                self.initial_patient_weights[patient_idx] / MAX_PATIENT_WEIGHT,
                1.0,
                1.0 if pending else 0.0,
                1.0 if self.patients_actually_delivered[patient_idx] else 0.0,
                1.0 if self.patients_died[patient_idx] else 0.0,
                elapsed_response_fraction,
            ]

        spawned_count = sum(self.patient_active)
        resolved_count = sum(self.patients_delivered)
        delivered_count = sum(self.patients_actually_delivered)
        died_count = sum(self.patients_died)
        pending_count = spawned_count - resolved_count
        service_state = self.triage_service_state()
        mission = np.asarray([
            min(1.0, self.episode_step / max(1, self.current_episode_deadline())),
            max(0.0, self.new_patient_timer) / max(
                1,
                self.patient_spawn_interval + self.patient_spawn_jitter,
            ),
            spawned_count / MAX_PATIENTS,
            pending_count / MAX_PATIENTS,
            delivered_count / MAX_PATIENTS,
            died_count / MAX_PATIENTS,
            sum(self.landed) / NUM_AGENTS,
            1.0 if self.all_patients_spawned() else 0.0,
            1.0 if self.all_patients_resolved() else 0.0,
            service_state[1]['debt_fraction'],
            service_state[2]['debt_fraction'],
            service_state[3]['debt_fraction'],
        ], dtype=np.float32)

        return {
            'drones': drones,
            'patients': patients,
            'patient_masks': patient_masks,
            'pending_patient_masks': pending_patient_masks,
            'local_grids': local_grids,
            'mission': mission,
            'action_masks': action_masks,
        }

    def all_patients_spawned(self):
        return all(
            self.patient_active[patient_idx]
            for patient_idx in range(self.episode_max_patients)
        )

    def all_patients_resolved(self):
        return self.all_patients_spawned() and all(
            self.patients_delivered[patient_idx]
            for patient_idx in range(self.episode_max_patients)
        )

    def all_patients_delivered_successfully(self):
        return self.all_patients_spawned() and all(
            self.patients_actually_delivered[patient_idx]
            for patient_idx in range(self.episode_max_patients)
        )

    def perfect_rescue(self):
        return self.all_patients_delivered_successfully()

    def triage_service_state(self):

        result = {}
        for weight in (1, 2, 3):
            spawned = sum(
                self.patient_active[patient_idx]
                and self.initial_patient_weights[patient_idx] == weight
                for patient_idx in range(self.episode_max_patients)
            )
            delivered = sum(
                self.patient_active[patient_idx]
                and self.initial_patient_weights[patient_idx] == weight
                and self.patients_actually_delivered[patient_idx]
                for patient_idx in range(self.episode_max_patients)
            )
            target_count = TRIAGE_CLASS_DELIVERY_TARGETS[weight] * spawned
            debt_count = max(0.0, target_count - delivered)
            result[weight] = {
                'spawned': int(spawned),
                'delivered': int(delivered),
                'target_count': float(target_count),
                'debt_count': float(debt_count),
                'debt_fraction': float(
                    debt_count / max(1.0, target_count)
                ),
                'target_attainment': float(
                    min(1.0, delivered / max(1.0, target_count))
                ),
            }
        return result

    def priority_service_potential(self):

        service_state = self.triage_service_state()
        return float(sum(
            (weight / MAX_PATIENT_WEIGHT)
            * min(
                service_state[weight]['delivered'],
                service_state[weight]['target_count'],
            )
            / MAX_PATIENTS
            for weight in (1, 2, 3)
        ))

    def rescue_success(self):
        if not self.all_patients_resolved():
            return False
        outcome = self.mission_outcome_metrics()
        return bool(
            outcome['delivery_utilization']
            >= APPLICATION_DELIVERY_SUCCESS_THRESHOLD
            and outcome['triage_efficiency']
            >= APPLICATION_TRIAGE_SUCCESS_THRESHOLD
            and outcome['lower_triage_delivery_floor']
            >= APPLICATION_LOWER_TRIAGE_FLOOR
            and outcome['acuity_priority_score']
            >= APPLICATION_ACUITY_PRIORITY_THRESHOLD
            and outcome['priority_fairness_attainment']
            >= APPLICATION_PRIORITY_FAIRNESS_THRESHOLD
            and outcome['triage_delivery_ordering_score']
            >= APPLICATION_TRIAGE_ORDERING_THRESHOLD
            and outcome['triage_response_time_ordering_score']
            >= APPLICATION_TRIAGE_RESPONSE_THRESHOLD
        )

    def safe_return_complete(self):
        return self.all_patients_resolved() and all(self.landed)

    def mission_success(self):
        return self.rescue_success() and self.safe_return_complete()

    def mission_outcome_metrics(self):

        spawned = [
            patient_idx for patient_idx in range(self.episode_max_patients)
            if self.patient_active[patient_idx]
        ]
        delivered_count = sum(
            self.patients_actually_delivered[patient_idx]
            for patient_idx in spawned
        )
        died_count = sum(self.patients_died[patient_idx] for patient_idx in spawned)
        weighted_spawned = float(sum(
            self.initial_patient_weights[patient_idx]
            for patient_idx in spawned
        ))
        weighted_delivered = float(sum(
            self.initial_patient_weights[patient_idx]
            for patient_idx in spawned
            if self.patients_actually_delivered[patient_idx]
        ))
        delivery_utilization = (
            delivered_count / len(spawned) if spawned else 0.0
        )
        triage_efficiency = (
            weighted_delivered / weighted_spawned
            if weighted_spawned > 0.0 else 0.0
        )
        rescue_quality = (
            (1.0 - DELIVERY_TRIAGE_ALPHA) * delivery_utilization
            + DELIVERY_TRIAGE_ALPHA * triage_efficiency
        )
        spawned_by_weight = {weight: 0 for weight in (1, 2, 3)}
        delivered_by_weight = {weight: 0 for weight in (1, 2, 3)}
        died_by_weight = {weight: 0 for weight in (1, 2, 3)}
        response_times = {weight: [] for weight in (1, 2, 3)}
        response_time_ratios = {weight: [] for weight in (1, 2, 3)}
        patient_outcomes = []
        for patient_idx in spawned:
            weight = int(self.initial_patient_weights[patient_idx])
            spawned_by_weight[weight] += 1
            delivered = bool(self.patients_actually_delivered[patient_idx])
            died = bool(self.patients_died[patient_idx])
            if delivered:
                delivered_by_weight[weight] += 1
            elif died:
                died_by_weight[weight] += 1
            response_time = (
                max(
                    0,
                    self.patient_resolution_steps[patient_idx]
                    - self.patient_spawn_steps[patient_idx],
                )
                if self.patient_resolution_steps[patient_idx] >= 0 else None
            )
            response_time_ratio = (
                response_time
                / max(1, self.patient_initial_timers[patient_idx])
                if response_time is not None else None
            )
            if delivered and response_time is not None:
                response_times[weight].append(response_time)
                response_time_ratios[weight].append(response_time_ratio)
            patient_outcomes.append(
                (weight, delivered, response_time_ratio)
            )

        present_weights = [
            weight for weight in (1, 2, 3)
            if spawned_by_weight[weight] > 0
        ]
        class_delivery_rates = {
            weight: (
                delivered_by_weight[weight] / spawned_by_weight[weight]
                if spawned_by_weight[weight] > 0 else 1.0
            )
            for weight in (1, 2, 3)
        }
        target_fulfillment = {
            weight: (
                min(
                    1.0,
                    class_delivery_rates[weight]
                    / TRIAGE_CLASS_DELIVERY_TARGETS[weight],
                )
                if spawned_by_weight[weight] > 0 else 1.0
            )
            for weight in (1, 2, 3)
        }
        present_fulfillment = [
            target_fulfillment[weight] for weight in present_weights
        ]
        priority_jain_denominator = len(present_fulfillment) * sum(
            value * value for value in present_fulfillment
        )
        priority_normalized_jain = (
            sum(present_fulfillment) ** 2 / priority_jain_denominator
            if priority_jain_denominator > 0.0 else 0.0
        )
        priority_target_attainment = (
            float(np.mean(present_fulfillment))
            if present_fulfillment else 0.0
        )
        priority_fairness_attainment = (
            priority_normalized_jain * priority_target_attainment
        )
        mean_response_ratios = {
            weight: (
                float(np.mean(response_time_ratios[weight]))
                if response_time_ratios[weight] else 1.0
            )
            for weight in (1, 2, 3)
        }
        mean_response_times = {
            weight: (
                float(np.mean(response_times[weight]))
                if response_times[weight] else -1.0
            )
            for weight in (1, 2, 3)
        }
        median_response_times = {
            weight: (
                float(np.median(response_times[weight]))
                if response_times[weight] else -1.0
            )
            for weight in (1, 2, 3)
        }
        p90_response_times = {
            weight: (
                float(np.percentile(response_times[weight], 90))
                if response_times[weight] else -1.0
            )
            for weight in (1, 2, 3)
        }
        first_response_times = {
            weight: (
                float(min(response_times[weight]))
                if response_times[weight] else -1.0
            )
            for weight in (1, 2, 3)
        }
        all_delivered_response_times = [
            response_time
            for weight in (1, 2, 3)
            for response_time in response_times[weight]
        ]
        w3_before_w1_points = 0.0
        w3_before_w1_pairs = 0
        for high_response in response_times[3]:
            for low_response in response_times[1]:
                w3_before_w1_pairs += 1
                if high_response < low_response:
                    w3_before_w1_points += 1.0
                elif high_response == low_response:
                    w3_before_w1_points += 0.5
        w3_before_w1_fraction = (
            w3_before_w1_points / w3_before_w1_pairs
            if w3_before_w1_pairs else 0.5
        )

        
        
        
        
        
        
        
        ordering_points = 0.0
        rate_ordering_points = 0.0
        response_ordering_points = 0.0
        ordering_pairs = 0
        response_tiebreak_pairs = 0
        for high_weight in present_weights:
            for low_weight in present_weights:
                if high_weight <= low_weight:
                    continue
                ordering_pairs += 1
                difference = (
                    class_delivery_rates[high_weight]
                    - class_delivery_rates[low_weight]
                )
                if difference > 1e-8:
                    ordering_points += 1.0
                    rate_ordering_points += 1.0
                elif abs(difference) <= 1e-8:
                    rate_ordering_points += 0.5
                    high_has_response = bool(
                        response_time_ratios[high_weight]
                    )
                    low_has_response = bool(
                        response_time_ratios[low_weight]
                    )
                    if high_has_response and low_has_response:
                        response_tiebreak_pairs += 1
                        response_difference = (
                            mean_response_ratios[low_weight]
                            - mean_response_ratios[high_weight]
                        )
                        if response_difference > 1e-8:
                            ordering_points += 1.0
                        elif abs(response_difference) <= 1e-8:
                            ordering_points += 0.5
                    else:
                        
                        ordering_points += 0.5

                high_has_response = bool(response_time_ratios[high_weight])
                low_has_response = bool(response_time_ratios[low_weight])
                if high_has_response and low_has_response:
                    response_difference = (
                        mean_response_ratios[low_weight]
                        - mean_response_ratios[high_weight]
                    )
                    if response_difference > 1e-8:
                        response_ordering_points += 1.0
                    elif abs(response_difference) <= 1e-8:
                        response_ordering_points += 0.5
                else:
                    response_ordering_points += 0.5
        triage_delivery_ordering_score = (
            ordering_points / ordering_pairs if ordering_pairs else 0.5
        )
        triage_delivery_rate_ordering_score = (
            rate_ordering_points / ordering_pairs
            if ordering_pairs else 0.5
        )
        triage_response_time_ordering_score = (
            response_ordering_points / ordering_pairs
            if ordering_pairs else 0.5
        )
        lower_present_weights = [
            weight for weight in (1, 2)
            if spawned_by_weight[weight] > 0
        ]
        lower_triage_floor = min(
            (class_delivery_rates[weight] for weight in lower_present_weights),
            default=1.0,
        )
        present_rates = [class_delivery_rates[weight] for weight in present_weights]
        class_delivery_gap = (
            max(present_rates) - min(present_rates)
            if present_rates else 0.0
        )
        jain_denominator = len(present_rates) * sum(
            rate * rate for rate in present_rates
        )
        class_jain_fairness = (
            sum(present_rates) ** 2 / jain_denominator
            if jain_denominator > 0.0 else 1.0
        )

        priority_points = 0.0
        priority_pairs = 0
        for high_weight, high_delivered, high_time in patient_outcomes:
            for low_weight, low_delivered, low_time in patient_outcomes:
                if high_weight <= low_weight:
                    continue
                priority_pairs += 1
                if high_delivered and not low_delivered:
                    priority_points += 1.0
                elif high_delivered and low_delivered:
                    if high_time < low_time:
                        priority_points += 1.0
                    elif high_time == low_time:
                        priority_points += 0.5
                elif not high_delivered and not low_delivered:
                    priority_points += 0.5
        acuity_priority_score = (
            priority_points / priority_pairs if priority_pairs else 0.5
        )
        workload = [
            sum(agent_idx == owner for owner in self.patient_delivery_agents)
            for agent_idx in range(NUM_AGENTS)
        ]
        workload_denominator = NUM_AGENTS * sum(
            value * value for value in workload
        )
        workload_jain_fairness = (
            sum(workload) ** 2 / workload_denominator
            if workload_denominator > 0 else 1.0
        )
        return {
            'delivery_utilization': float(delivery_utilization),
            'triage_efficiency': float(triage_efficiency),
            'rescue_quality': float(rescue_quality),
            'death_fraction': float(died_count / len(spawned) if spawned else 0.0),
            'spawned_count': int(len(spawned)),
            'delivered_count': int(delivered_count),
            'died_count': int(died_count),
            'weighted_spawned': float(weighted_spawned),
            'weighted_delivered': float(weighted_delivered),
            'acuity_priority_score': float(acuity_priority_score),
            'minimum_class_delivery_rate': float(
                min(present_rates) if present_rates else 1.0
            ),
            'lower_triage_delivery_floor': float(lower_triage_floor),
            'class_delivery_rate_gap': float(class_delivery_gap),
            'class_delivery_jain_fairness': float(class_jain_fairness),
            'priority_normalized_jain_fairness': float(
                priority_normalized_jain
            ),
            'priority_target_attainment': float(priority_target_attainment),
            'priority_fairness_attainment': float(
                priority_fairness_attainment
            ),
            'triage_delivery_ordering_score': float(
                triage_delivery_ordering_score
            ),
            'triage_delivery_rate_ordering_score': float(
                triage_delivery_rate_ordering_score
            ),
            'triage_response_time_ordering_score': float(
                triage_response_time_ordering_score
            ),
            'triage_ordering_pairs': int(ordering_pairs),
            'triage_response_tiebreak_pairs': int(
                response_tiebreak_pairs
            ),
            'high_vs_low_response_advantage': float(
                mean_response_ratios[1] - mean_response_ratios[3]
            ),
            'w3_vs_w1_response_advantage_steps': float(
                mean_response_times[1] - mean_response_times[3]
                if mean_response_times[1] >= 0.0
                and mean_response_times[3] >= 0.0 else 0.0
            ),
            'w3_before_w1_response_fraction': float(
                w3_before_w1_fraction
            ),
            'w3_before_w1_response_pairs': int(w3_before_w1_pairs),
            'mean_delivered_response_time': float(
                np.mean(all_delivered_response_times)
                if all_delivered_response_times else -1.0
            ),
            'delivery_workload_jain_fairness': float(workload_jain_fairness),
            'perfect_rescue': bool(self.perfect_rescue()),
            **{
                f'spawned_w{weight}': int(spawned_by_weight[weight])
                for weight in (1, 2, 3)
            },
            **{
                f'delivered_w{weight}': int(delivered_by_weight[weight])
                for weight in (1, 2, 3)
            },
            **{
                f'died_w{weight}': int(died_by_weight[weight])
                for weight in (1, 2, 3)
            },
            **{
                f'delivery_rate_w{weight}': float(class_delivery_rates[weight])
                for weight in (1, 2, 3)
            },
            **{
                f'delivery_target_w{weight}': float(
                    TRIAGE_CLASS_DELIVERY_TARGETS[weight]
                )
                for weight in (1, 2, 3)
            },
            **{
                f'target_fulfillment_w{weight}': float(
                    target_fulfillment[weight]
                )
                for weight in (1, 2, 3)
            },
            **{
                f'mean_response_ratio_w{weight}': float(
                    mean_response_ratios[weight]
                )
                for weight in (1, 2, 3)
            },
            **{
                f'mean_response_time_w{weight}': float(
                    mean_response_times[weight]
                )
                for weight in (1, 2, 3)
            },
            **{
                f'median_response_time_w{weight}': float(
                    median_response_times[weight]
                )
                for weight in (1, 2, 3)
            },
            **{
                f'p90_response_time_w{weight}': float(
                    p90_response_times[weight]
                )
                for weight in (1, 2, 3)
            },
            **{
                f'first_response_time_w{weight}': float(
                    first_response_times[weight]
                )
                for weight in (1, 2, 3)
            },
            **{
                f'response_count_w{weight}': int(len(response_times[weight]))
                for weight in (1, 2, 3)
            },
        }

    def rescue_outcome_reward(self):
        quality = self.mission_outcome_metrics()['rescue_quality']
        return (
            RESCUE_OUTCOME_LINEAR_REWARD * quality
            + RESCUE_OUTCOME_QUADRATIC_REWARD * quality * quality
        )

    def fairness_outcome_reward(self):

        fairness = self.mission_outcome_metrics()[
            'priority_fairness_attainment'
        ]
        return FAIRNESS_OUTCOME_REWARD * fairness

    def triage_ordering_outcome_reward(self):

        ordering = self.mission_outcome_metrics()[
            'triage_delivery_ordering_score'
        ]
        return TRIAGE_ORDERING_OUTCOME_REWARD * ordering

    def triage_response_outcome_reward(self):

        response_ordering = self.mission_outcome_metrics()[
            'triage_response_time_ordering_score'
        ]
        return TRIAGE_RESPONSE_OUTCOME_REWARD * (
            2.0 * response_ordering - 1.0
        )

    def safe_return_reward(self):
        quality = self.mission_outcome_metrics()['rescue_quality']
        return SAFE_RETURN_BASE_REWARD + SAFE_RETURN_QUALITY_REWARD * quality

    def mission_phase(self):
        if self.all_patients_resolved():
            return "landing"
        return "rescue"

    def fleet_potential_components(self):

        operational_agents = [
            i for i in range(NUM_AGENTS)
            if not self.landed[i] and not self.battery_depleted[i]
        ]
        energy_return_agents = [
            agent_idx for agent_idx in operational_agents
            if self.energy_return_required(agent_idx)
        ]
        service_agents = [
            agent_idx for agent_idx in operational_agents
            if agent_idx not in energy_return_agents
        ]
        pending_patients = [
            p for p in range(MAX_PATIENTS)
            if self.patient_active[p] and not self.patients_delivered[p]
        ]
        max_grid_distance = max(1.0, 2.0 * (self.grid_size - 1))
        outcome = self.mission_outcome_metrics()
        coverage_cost = 0.0
        landing_progress = 0.0
        coverage_assignment = []
        navigation_targets = []
        agent_navigation_potential = [0.0] * NUM_AGENTS

        if service_agents and pending_patients:
            distances = []
            candidate_pairs = sorted(
                (
                    self.manhattan_distance(
                        self.agents[agent_idx],
                        self.patient_positions[patient_idx],
                    ),
                    self.patient_timers[patient_idx],
                    agent_idx,
                    patient_idx,
                )
                for agent_idx in service_agents
                for patient_idx in pending_patients
            )
            assigned_agents = set()
            assigned_patients = set()
            for _, _, agent_idx, patient_idx in candidate_pairs:
                if (agent_idx in assigned_agents
                        or patient_idx in assigned_patients):
                    continue
                assigned_agents.add(agent_idx)
                assigned_patients.add(patient_idx)
                distance_cells = self.manhattan_distance(
                    self.agents[agent_idx], self.patient_positions[patient_idx]
                )
                distances.append(distance_cells)
                agent_navigation_potential[agent_idx] = -float(distance_cells)
                coverage_assignment.append({
                    'agent': int(agent_idx),
                    'patient': int(patient_idx),
                    'distance_cells': int(distance_cells),
                    'normalized_cost': float(distance_cells / max_grid_distance),
                })
                navigation_targets.append({
                    'agent': int(agent_idx),
                    'kind': 'patient',
                    'index': int(patient_idx),
                    'position': list(self.patient_positions[patient_idx]),
                })
                if (len(assigned_agents) == len(service_agents)
                        or len(assigned_patients) == len(pending_patients)):
                    break
            coverage_cost = float(np.mean(distances)) / max_grid_distance

        landing_navigation_agents = (
            operational_agents
            if self.all_patients_resolved() else energy_return_agents
        )
        if landing_navigation_agents:
            landing_distances = []
            for agent_idx in landing_navigation_agents:
                distance_cells = self.landing_shortest_distance(
                    agent_idx, self.agents[agent_idx]
                )
                landing_distances.append(distance_cells)
                agent_navigation_potential[agent_idx] = -float(distance_cells)
                navigation_targets.append({
                    'agent': int(agent_idx),
                    'kind': (
                        'landing_zone' if self.all_patients_resolved()
                        else 'energy_return'
                    ),
                    'index': int(agent_idx),
                    'position': list(self.landing_zones[agent_idx]),
                })
            if self.all_patients_resolved():
                landed_fraction = sum(self.landed) / NUM_AGENTS
                approach_fraction = 1.0 - min(
                    1.0, float(np.mean(landing_distances)) / max_grid_distance
                )
                landing_progress = (
                    0.5 * landed_fraction + 0.5 * approach_fraction
                )

        total = (
            outcome['rescue_quality'] - outcome['death_fraction'] - coverage_cost
            + landing_progress
        )
        return {
            'delivered': float(outcome['delivery_utilization']),
            'triage': float(outcome['triage_efficiency']),
            'rescue_quality': float(outcome['rescue_quality']),
            'dead': float(outcome['death_fraction']),
            'coverage_cost': float(coverage_cost),
            'coverage_assignment': coverage_assignment,
            'navigation_targets': navigation_targets,
            'energy_return_agents': [
                int(agent_idx) for agent_idx in energy_return_agents
            ],
            'landing_progress': float(landing_progress),
            'agent_navigation': [
                float(value) for value in agent_navigation_potential
            ],
            'total': float(total),
        }

    def fleet_potential(self):
        return self.fleet_potential_components()['total']

    def step(self, actions):
        
        step_start_ns = time.perf_counter_ns()
        if len(actions) != NUM_AGENTS:
            raise ValueError(
                f'Expected {NUM_AGENTS} actions, received {len(actions)}'
            )
        actions = [int(action) for action in actions]
        if any(action < 0 or action >= ACTION_DIM for action in actions):
            raise ValueError(
                f'Every action must be an integer from 0 through {ACTION_DIM - 1}'
            )

        self.episode_step += 1
        old_phase = self.mission_phase()
        landing_ready_at_start = [
            self.landing_permitted(agent_idx)
            for agent_idx in range(NUM_AGENTS)
        ]
        for agent_idx, landing_ready in enumerate(landing_ready_at_start):
            if (landing_ready
                    and self.landing_zone_arrival_steps[agent_idx] < 0):
                self.landing_zone_arrival_steps[agent_idx] = max(
                    0, self.episode_step - 1
                )
        old_potential = self.fleet_potential_components()
        energy_return_agents_at_start = set(
            old_potential['energy_return_agents']
        )
        if old_phase == 'landing':
            energy_return_agents_at_start.update(
                agent_idx for agent_idx in range(NUM_AGENTS)
                if not self.landed[agent_idx]
                and not self.battery_depleted[agent_idx]
            )

        step_data = {
            'wind_entries': [0] * NUM_AGENTS,
            'wind_exposure_steps': [0] * NUM_AGENTS,
            'wind_exits': [0] * NUM_AGENTS,
            'wind_failures': [0] * NUM_AGENTS,
            'low_signal_entries': [0] * NUM_AGENTS,
            'low_signal_exposure_steps': [0] * NUM_AGENTS,
            'low_signal_exits': [0] * NUM_AGENTS,
            'low_signal_failures': [0] * NUM_AGENTS,
            'operational_agent_steps': 0,
            'movement_actions': 0,
            'wind_command_attempts': 0,
            'low_signal_command_attempts': 0,
            'wind_avoidance_opportunities': 0,
            'wind_hazard_selections': 0,
            'wind_dominated_hazard_selections': 0,
            'wind_shortcut_hazard_selections': 0,
            'low_signal_avoidance_opportunities': 0,
            'low_signal_hazard_selections': 0,
            'low_signal_dominated_hazard_selections': 0,
            'low_signal_shortcut_hazard_selections': 0,
            'wind_entry_progress_cells': 0.0,
            'low_signal_entry_progress_cells': 0.0,
            'wind_zone_refreshed': 0,
            'low_signal_zone_refreshed': 0,
            'wind_refresh_onset_agents': [0] * NUM_AGENTS,
            'low_signal_refresh_onset_agents': [0] * NUM_AGENTS,
            'battery_depletion_events': [],
            'death_penalty_applications': [0] * NUM_AGENTS,
            'death_reminder_penalty_applications': [0] * NUM_AGENTS,
            'dead_landing_events': [],
            'battery_drain_by_agent': [0.0] * NUM_AGENTS,
            'wind_battery_drain_by_agent': [0.0] * NUM_AGENTS,
            'landing_standby_steps': [0] * NUM_AGENTS,
            'energy_return_mode_flags': [
                int(agent_idx in energy_return_agents_at_start)
                for agent_idx in range(NUM_AGENTS)
            ],
            'energy_return_progress_flags': [0] * NUM_AGENTS,
            'energy_return_regress_flags': [0] * NUM_AGENTS,
            'energy_margin_delta_by_agent': [0.0] * NUM_AGENTS,
            'safe_return_margin_before': [
                float(self.safe_return_battery_margin(agent_idx))
                if not self.landed[agent_idx]
                and not self.battery_depleted[agent_idx] else 0.0
                for agent_idx in range(NUM_AGENTS)
            ],
            'safe_return_margin_after': [0.0] * NUM_AGENTS,
            'reserve_violation_flags': [0] * NUM_AGENTS,
            'obstacle_collisions': 0,
            'obstacle_collision_flags': [0] * NUM_AGENTS,
            'obstacle_collision_events': [],
            'obstacle_action_opportunities': [0] * NUM_AGENTS,
            'obstacle_action_selected': [0] * NUM_AGENTS,
            'dominated_obstacle_selections': [0] * NUM_AGENTS,
            'dominated_agent_conflict_selections': [0] * NUM_AGENTS,
            'agent_collisions': 0,
            'closeness_pairs': 0,
            'same_destination_collisions': 0,
            'head_on_collisions': 0,
            'collision_pairs': [],
            'agent_collision_flags': [0] * NUM_AGENTS,
            'patient_spawn_events': [],
            'patient_weight_escalation_events': [],
            'patient_delivery_events': [],
            'patient_death_events': [],
            'landing_events': [],
            'landing_zone_arrival_events': [],
            'landing_zone_departure_events': [],
            'landing_only_action_flags': [
                int(value) for value in landing_ready_at_start
            ],
            'forced_terminal_landing_actions': [0] * NUM_AGENTS,
            'hover_actions': sum(action == ACTION_HOVER for action in actions),
            'land_actions': sum(action == ACTION_LAND for action in actions),
            'landing_progress_actions_available': [0] * NUM_AGENTS,
            'landing_distance_reduced': [0] * NUM_AGENTS,
            'landing_distance_increased': [0] * NUM_AGENTS,
            'landing_distance_unchanged': [0] * NUM_AGENTS,
            'landing_hover_with_progress_available': [0] * NUM_AGENTS,
            'phase_before': old_phase,
            'death_positive_shaping_prevented': 0,
            'hazard_penalty_scale': float(self.hazard_penalty_scale),
            'response_wait_cost': 0.0,
        }
        reward_components = {
            'step': STEP_PENALTY,
            'clean': 0.0,
            'delivery': 0.0,
            'patient_death': 0.0,
            'obstacle_collision': 0.0,
            'agent_collision': 0.0,
            'battery': 0.0,
            'wind': 0.0,
            'low_signal': 0.0,
            'wind_routing': 0.0,
            'low_signal_routing': 0.0,
            'low_battery': 0.0,
            'energy_navigation': 0.0,
            'response_time': 0.0,
            'landing': 0.0,
            'hover': 0.0,
            'closeness': 0.0,
            'potential': 0.0,
            'rescue_outcome': 0.0,
            'fairness': 0.0,
            'triage_ordering': 0.0,
            'triage_response': 0.0,
            'safe_return': 0.0,
            'mission': 0.0,
        }
        
        
        
        local_rewards = np.zeros(NUM_AGENTS, dtype=np.float32)

        
        
        
        for agent_idx in range(NUM_AGENTS):
            if self.death_reminder_steps_remaining[agent_idx] <= 0:
                continue
            reward_components['battery'] += POST_DEPLETION_REMINDER_PENALTY
            local_rewards[agent_idx] += POST_DEPLETION_REMINDER_PENALTY
            step_data['death_penalty_applications'][agent_idx] = 1
            step_data[
                'death_reminder_penalty_applications'
            ][agent_idx] = 1
            self.death_reminder_steps_remaining[agent_idx] -= 1

        old_positions = [tuple(pos) for pos in self.agents]
        operational_at_start = [
            i for i in range(NUM_AGENTS)
            if not self.landed[i] and not self.battery_depleted[i]
        ]
        step_data['operational_agent_steps'] = len(operational_at_start)
        clean_step = [False] * NUM_AGENTS
        obstacle_agents = []
        new_positions = []

        occupied_at_start = {
            agent_idx: {
                tuple(self.agents[other_idx])
                for other_idx in range(NUM_AGENTS) if other_idx != agent_idx
            }
            for agent_idx in operational_at_start
        }
        wind_avoidance_agents = set()
        low_signal_avoidance_agents = set()
        wind_best_safe_progress = {}
        low_signal_best_safe_progress = {}
        best_collision_free_progress = {}
        chosen_progress = {}
        navigation_targets = {
            int(target['agent']): tuple(target['position'])
            for target in old_potential['navigation_targets']
        }
        for agent_idx in operational_at_start:
            x, y = old_positions[agent_idx]
            current_landing_distance = self.landing_shortest_distance(
                agent_idx, old_positions[agent_idx]
            )
            valid_destinations = []
            for dx, dy in MOVEMENT_OFFSETS:
                candidate = (x + dx, y + dy)
                if (candidate in self.obstacles
                        or not (0 <= candidate[0] < self.grid_size
                                and 0 <= candidate[1] < self.grid_size)):
                    step_data['obstacle_action_opportunities'][agent_idx] += 1
                if (0 <= candidate[0] < self.grid_size
                        and 0 <= candidate[1] < self.grid_size
                        and candidate not in self.obstacles
                        and candidate not in occupied_at_start[agent_idx]):
                    valid_destinations.append(candidate)
                if (old_phase == 'landing'
                        and 0 <= candidate[0] < self.grid_size
                        and 0 <= candidate[1] < self.grid_size
                        and candidate not in occupied_at_start[agent_idx]
                        and candidate not in self.obstacles
                        and self.landing_shortest_distance(
                            agent_idx, candidate
                        ) < current_landing_distance):
                    step_data[
                        'landing_progress_actions_available'
                    ][agent_idx] += 1
            target = navigation_targets.get(agent_idx)
            best_collision_free_progress[agent_idx] = max(
                [0] + [
                    (
                        self.manhattan_distance((x, y), target)
                        - self.manhattan_distance(cell, target)
                        if target is not None else 0
                    )
                    for cell in valid_destinations
                ]
            )
            if (any(cell in self.wind_zones for cell in valid_destinations)
                    and any(cell not in self.wind_zones
                            for cell in valid_destinations)):
                wind_avoidance_agents.add(agent_idx)
                target = navigation_targets.get(agent_idx)
                wind_best_safe_progress[agent_idx] = max(
                    (
                        self.manhattan_distance((x, y), target)
                        - self.manhattan_distance(cell, target)
                        if target is not None else 0
                    )
                    for cell in valid_destinations
                    if cell not in self.wind_zones
                )
            if (any(cell in self.low_signal_zones
                    for cell in valid_destinations)
                    and any(cell not in self.low_signal_zones
                            for cell in valid_destinations)):
                low_signal_avoidance_agents.add(agent_idx)
                target = navigation_targets.get(agent_idx)
                low_signal_best_safe_progress[agent_idx] = max(
                    (
                        self.manhattan_distance((x, y), target)
                        - self.manhattan_distance(cell, target)
                        if target is not None else 0
                    )
                    for cell in valid_destinations
                    if cell not in self.low_signal_zones
                )
        step_data['wind_avoidance_opportunities'] = len(
            wind_avoidance_agents
        )
        step_data['low_signal_avoidance_opportunities'] = len(
            low_signal_avoidance_agents
        )

        for agent_idx, action in enumerate(actions):
            x, y = self.agents[agent_idx]
            if self.landed[agent_idx]:
                new_positions.append((x, y))
                continue

            if self.drone_died[agent_idx]:
                
                
                
                if (action == ACTION_LAND
                        and not self.dead_landing_penalized[agent_idx]):
                    reward_components['landing'] += DEAD_LANDING_PENALTY
                    local_rewards[agent_idx] += DEAD_LANDING_PENALTY
                    self.dead_landing_penalized[agent_idx] = True
                    dead_event = {
                        'agent': agent_idx,
                        'step': self.episode_step,
                        'position': [x, y],
                        'at_assigned_zone': bool(
                            (x, y) == tuple(self.landing_zones[agent_idx])
                        ),
                        'penalty': float(DEAD_LANDING_PENALTY),
                        'reason': 'land_action_after_drone_death',
                    }
                    step_data['dead_landing_events'].append(dead_event)
                    step_data['landing_events'].append({
                        'agent': agent_idx,
                        'successful': False,
                        'reward': float(DEAD_LANDING_PENALTY),
                        'forced_by_terminal_action_mask': False,
                        'post_death': True,
                        'energy_return_landing': False,
                        'zone_arrival_step': int(
                            self.landing_zone_arrival_steps[agent_idx]
                        ),
                        'steps_from_zone_arrival': -1,
                    })
                new_positions.append((x, y))
                continue

            if action == ACTION_LAND:
                forced_terminal_landing = bool(
                    landing_ready_at_start[agent_idx]
                )
                if forced_terminal_landing:
                    step_data['forced_terminal_landing_actions'][agent_idx] = 1
                energy_return_landing = bool(
                    not self.all_patients_resolved()
                    and (x, y) == tuple(self.landing_zones[agent_idx])
                    and self.energy_return_required(agent_idx, (x, y))
                )
                if self.landing_permitted(agent_idx):
                    self.landed[agent_idx] = True
                    landing_reward = LANDING_REWARD
                elif (x, y) == self.landing_zones[agent_idx]:
                    
                    landing_reward = EARLY_LANDING_PENALTY
                else:
                    landing_reward = LAND_WRONG_PENALTY
                reward_components['landing'] += landing_reward
                local_rewards[agent_idx] += landing_reward
                step_data['landing_events'].append({
                    'agent': agent_idx,
                    'successful': bool(self.landed[agent_idx]),
                    'reward': float(landing_reward),
                    'forced_by_terminal_action_mask': (
                        forced_terminal_landing
                    ),
                    'post_death': False,
                    'energy_return_landing': energy_return_landing,
                    'zone_arrival_step': int(
                        self.landing_zone_arrival_steps[agent_idx]
                    ),
                    'steps_from_zone_arrival': int(
                        self.episode_step
                        - self.landing_zone_arrival_steps[agent_idx]
                        if self.landing_zone_arrival_steps[agent_idx] >= 0
                        else -1
                    ),
                })
                new_positions.append((x, y))
                continue

            clean_step[agent_idx] = True
            if action == ACTION_HOVER:
                new_x, new_y = x, y
                energy_standby = bool(
                    old_phase == 'rescue'
                    and agent_idx in energy_return_agents_at_start
                    and (x, y) == tuple(self.landing_zones[agent_idx])
                )
                if energy_standby:
                    hover_penalty = ENERGY_STANDBY_HOVER_PENALTY
                else:
                    hover_penalty = (
                        LANDING_HOVER_PENALTY
                        if old_phase == 'landing' else HOVER_PENALTY
                    )
                hover_cost = hover_penalty
                reward_components['hover'] += hover_cost
                local_rewards[agent_idx] += hover_cost
                if (old_phase == 'landing'
                        and step_data['landing_progress_actions_available'][
                            agent_idx
                        ] > 0):
                    step_data[
                        'landing_hover_with_progress_available'
                    ][agent_idx] = 1
            else:
                intended_dx, intended_dy = MOVEMENT_OFFSETS[action]
                intended_position = (x + intended_dx, y + intended_dy)
                step_data['movement_actions'] += 1
                intended_destination_valid = bool(
                    0 <= intended_position[0] < self.grid_size
                    and 0 <= intended_position[1] < self.grid_size
                    and intended_position not in self.obstacles
                    and intended_position
                    not in occupied_at_start.get(agent_idx, set())
                )
                target = navigation_targets.get(agent_idx)
                intended_progress = (
                    self.manhattan_distance((x, y), target)
                    - self.manhattan_distance(intended_position, target)
                    if target is not None else 0
                )
                chosen_progress[agent_idx] = intended_progress
                if (agent_idx in wind_avoidance_agents
                        and intended_destination_valid
                        and intended_position in self.wind_zones):
                    step_data['wind_hazard_selections'] += 1
                    wind_shortcut = bool(
                        intended_progress
                        > wind_best_safe_progress[agent_idx]
                    )
                    selection_penalty = (
                        WIND_SHORTCUT_SELECTION_PENALTY
                        if wind_shortcut
                        else WIND_DOMINATED_SELECTION_PENALTY
                    ) * self.hazard_penalty_scale
                    selection_name = (
                        'wind_shortcut_hazard_selections'
                        if wind_shortcut
                        else 'wind_dominated_hazard_selections'
                    )
                    step_data[selection_name] += 1
                    reward_components['wind_routing'] += selection_penalty
                    local_rewards[agent_idx] += selection_penalty
                if (agent_idx in low_signal_avoidance_agents
                        and intended_destination_valid
                        and intended_position in self.low_signal_zones):
                    step_data['low_signal_hazard_selections'] += 1
                    low_signal_shortcut = bool(
                        intended_progress
                        > low_signal_best_safe_progress[agent_idx]
                    )
                    selection_penalty = (
                        LOW_SIGNAL_SHORTCUT_SELECTION_PENALTY
                        if low_signal_shortcut
                        else LOW_SIGNAL_DOMINATED_SELECTION_PENALTY
                    ) * self.hazard_penalty_scale
                    selection_name = (
                        'low_signal_shortcut_hazard_selections'
                        if low_signal_shortcut
                        else 'low_signal_dominated_hazard_selections'
                    )
                    step_data[selection_name] += 1
                    reward_components[
                        'low_signal_routing'
                    ] += selection_penalty
                    local_rewards[agent_idx] += selection_penalty
                if (intended_position in self.obstacles
                        or not (0 <= intended_position[0] < self.grid_size
                                and 0 <= intended_position[1] < self.grid_size)):
                    step_data['obstacle_action_selected'][agent_idx] = 1
                    if (
                        best_collision_free_progress.get(agent_idx, 0)
                        >= intended_progress
                    ):
                        step_data[
                            'dominated_obstacle_selections'
                        ][agent_idx] = 1
                        reward_components[
                            'obstacle_collision'
                        ] += DOMINATED_OBSTACLE_SELECTION_PENALTY
                        local_rewards[agent_idx] += (
                            DOMINATED_OBSTACLE_SELECTION_PENALTY
                        )
                in_low_signal = (x, y) in self.low_signal_zones
                in_wind = (x, y) in self.wind_zones
                step_data['low_signal_command_attempts'] += int(in_low_signal)
                step_data['wind_command_attempts'] += int(in_wind)
                low_signal_failure = (
                    in_low_signal
                    and random.random() < LOW_SIGNAL_FAILURE_PROB
                )
                wind_failure = (
                    in_wind
                    and random.random() < WIND_MOVEMENT_FAILURE_PROB
                )
                if low_signal_failure or wind_failure:
                    new_x, new_y = x, y
                    step_data['low_signal_failures'][agent_idx] = int(
                        low_signal_failure
                    )
                    step_data['wind_failures'][agent_idx] = int(wind_failure)
                    clean_step[agent_idx] = False
                else:
                    dx, dy = MOVEMENT_OFFSETS[action]
                    new_x, new_y = x + dx, y + dy

                if (new_x < 0 or new_x >= self.grid_size
                        or new_y < 0 or new_y >= self.grid_size
                        or (new_x, new_y) in self.obstacles):
                    step_data['obstacle_collisions'] += 1
                    obstacle_agents.append(agent_idx)
                    step_data['obstacle_collision_flags'][agent_idx] = 1
                    obstacle_streak = (
                        self.obstacle_collision_streaks[agent_idx] + 1
                    )
                    step_data['obstacle_collision_events'].append({
                        'agent': agent_idx,
                        'action': action,
                        'action_name': ACTION_NAMES[action],
                        'position': [x, y],
                        'attempted_position': [new_x, new_y],
                        'boundary': bool(
                            new_x < 0 or new_x >= self.grid_size
                            or new_y < 0 or new_y >= self.grid_size
                        ),
                        'streak': obstacle_streak,
                        'repeated': bool(obstacle_streak > 1),
                    })
                    clean_step[agent_idx] = False
                    new_x, new_y = x, y
            new_positions.append((new_x, new_y))

        active = [
            i for i in range(NUM_AGENTS)
            if not self.landed[i] and not self.battery_depleted[i]
        ]
        collision_groups = {}
        for agent_idx in active:
            collision_groups.setdefault(new_positions[agent_idx], []).append(
                agent_idx
            )

        same_destination_pairs = set()
        for agents_at_position in collision_groups.values():
            for left in range(len(agents_at_position)):
                for right in range(left + 1, len(agents_at_position)):
                    same_destination_pairs.add(tuple(sorted((
                        agents_at_position[left], agents_at_position[right]
                    ))))

        head_on_pairs = set()
        for left in range(len(active)):
            for right in range(left + 1, len(active)):
                agent_a = active[left]
                agent_b = active[right]
                if (new_positions[agent_a] == old_positions[agent_b]
                        and new_positions[agent_b] == old_positions[agent_a]
                        and old_positions[agent_a] != old_positions[agent_b]):
                    head_on_pairs.add((agent_a, agent_b))

        collision_pairs = same_destination_pairs | head_on_pairs
        colliding_agents = {
            agent_idx for pair in collision_pairs for agent_idx in pair
        }
        for agent_idx in colliding_agents:
            new_positions[agent_idx] = old_positions[agent_idx]
            clean_step[agent_idx] = False

        step_data['agent_collisions'] = len(collision_pairs)
        step_data['same_destination_collisions'] = len(same_destination_pairs)
        step_data['head_on_collisions'] = len(head_on_pairs)
        step_data['collision_pairs'] = [list(pair) for pair in sorted(collision_pairs)]
        step_data['agent_collision_flags'] = [
            int(agent_idx in colliding_agents) for agent_idx in range(NUM_AGENTS)
        ]

        new_pair_streaks = {}
        for pair in collision_pairs:
            streak = self.collision_pair_streaks.get(pair, 0) + 1
            new_pair_streaks[pair] = streak
        self.collision_pair_streaks = new_pair_streaks

        for pair in collision_pairs:
            pair_streak = new_pair_streaks[pair]
            
            
            
            
            multiplier = 1.0 + COLLISION_STREAK_PENALTY_GROWTH * min(
                pair_streak - 1, COLLISION_STREAK_CAP
            )
            pair_penalty = AGENT_COLLISION_PENALTY * multiplier
            reward_components['agent_collision'] += pair_penalty
            for agent_idx in pair:
                local_rewards[agent_idx] += pair_penalty / 2.0
                if (
                    best_collision_free_progress.get(agent_idx, 0)
                    >= chosen_progress.get(agent_idx, 0)
                ):
                    step_data[
                        'dominated_agent_conflict_selections'
                    ][agent_idx] = 1
                    reward_components['agent_collision'] += (
                        DOMINATED_AGENT_CONFLICT_PENALTY
                    )
                    local_rewards[agent_idx] += (
                        DOMINATED_AGENT_CONFLICT_PENALTY
                    )

        obstacle_agent_set = set(obstacle_agents)
        for agent_idx in range(NUM_AGENTS):
            self.obstacle_collision_streaks[agent_idx] = (
                self.obstacle_collision_streaks[agent_idx] + 1
                if agent_idx in obstacle_agent_set else 0
            )
        if operational_at_start and obstacle_agents:
            for agent_idx in obstacle_agents:
                obstacle_multiplier = (
                    1.0 + COLLISION_STREAK_PENALTY_GROWTH * min(
                        self.obstacle_collision_streaks[agent_idx] - 1,
                        COLLISION_STREAK_CAP
                    )
                )
                obstacle_penalty = COLLISION_PENALTY * obstacle_multiplier
                reward_components['obstacle_collision'] += obstacle_penalty
                local_rewards[agent_idx] += obstacle_penalty

        for agent_idx, landing_ready in enumerate(landing_ready_at_start):
            if (landing_ready
                    and not self.landed[agent_idx]
                    and tuple(new_positions[agent_idx])
                    != tuple(self.landing_zones[agent_idx])):
                step_data['landing_zone_departure_events'].append({
                    'agent': agent_idx,
                    'step': self.episode_step,
                    'action': actions[agent_idx],
                    'action_name': ACTION_NAMES[actions[agent_idx]],
                    'from': list(old_positions[agent_idx]),
                    'to': list(new_positions[agent_idx]),
                })
                self.landing_zone_arrival_steps[agent_idx] = -1

        self.agents = new_positions
        for agent_idx in range(NUM_AGENTS):
            displacement = (
                self.agents[agent_idx][0] - old_positions[agent_idx][0],
                self.agents[agent_idx][1] - old_positions[agent_idx][1],
            )
            self.previous_displacements[agent_idx] = displacement
            self.previous_actions[agent_idx] = actions[agent_idx]
            had_collision = (
                agent_idx in colliding_agents
                or agent_idx in obstacle_agent_set
            )
            self.previous_collision_flags[agent_idx] = had_collision
            self.collision_streaks[agent_idx] = (
                self.collision_streaks[agent_idx] + 1
                if had_collision else 0
            )
            self.agent_path_lengths[agent_idx] += (
                abs(displacement[0]) + abs(displacement[1])
            )
            self.agent_unique_positions[agent_idx].add(self.agents[agent_idx])

        for agent_idx in range(NUM_AGENTS):
            if self.landed[agent_idx] or self.battery_depleted[agent_idx]:
                continue

            was_in_wind = old_positions[agent_idx] in self.wind_zones
            in_wind = self.agents[agent_idx] in self.wind_zones
            step_data['wind_entries'][agent_idx] = int(
                in_wind and not was_in_wind
            )
            step_data['wind_exits'][agent_idx] = int(
                was_in_wind and not in_wind
            )
            landing_standby = bool(
                old_phase == 'rescue'
                and actions[agent_idx] == ACTION_HOVER
                and agent_idx in energy_return_agents_at_start
                and tuple(self.agents[agent_idx])
                == tuple(self.landing_zones[agent_idx])
            )
            base_battery_drain = (
                BATTERY_DRAIN_AT_LANDING_ZONE
                if landing_standby else BATTERY_DRAIN_PER_STEP
            )
            wind_battery_drain = BATTERY_DRAIN_IN_WIND if in_wind else 0.0
            total_battery_drain = base_battery_drain + wind_battery_drain
            self.batteries[agent_idx] -= total_battery_drain
            step_data['battery_drain_by_agent'][agent_idx] = float(
                total_battery_drain
            )
            step_data['wind_battery_drain_by_agent'][agent_idx] = float(
                wind_battery_drain
            )
            step_data['landing_standby_steps'][agent_idx] = int(
                landing_standby
            )
            energy_usage_penalty = (
                ENERGY_USAGE_PENALTY_PER_UNIT * total_battery_drain
            )
            reward_components['battery'] += energy_usage_penalty
            local_rewards[agent_idx] += energy_usage_penalty

            if in_wind:
                penalty = WIND_PENALTY * self.hazard_penalty_scale
                if step_data['wind_entries'][agent_idx]:
                    penalty += (
                        WIND_ENTRY_PENALTY * self.hazard_penalty_scale
                    )
                reward_components['wind'] += penalty
                local_rewards[agent_idx] += penalty
                step_data['wind_exposure_steps'][agent_idx] = 1
                clean_step[agent_idx] = False

            was_in_low_signal = (
                old_positions[agent_idx] in self.low_signal_zones
            )
            in_low_signal = self.agents[agent_idx] in self.low_signal_zones
            step_data['low_signal_entries'][agent_idx] = int(
                in_low_signal and not was_in_low_signal
            )
            step_data['low_signal_exits'][agent_idx] = int(
                was_in_low_signal and not in_low_signal
            )
            if in_low_signal:
                penalty = LOW_SIGNAL_PENALTY * self.hazard_penalty_scale
                if step_data['low_signal_entries'][agent_idx]:
                    penalty += (
                        LOW_SIGNAL_ENTRY_PENALTY
                        * self.hazard_penalty_scale
                    )
                reward_components['low_signal'] += penalty
                local_rewards[agent_idx] += penalty
                step_data['low_signal_exposure_steps'][agent_idx] = 1
                clean_step[agent_idx] = False

            if 0 < self.batteries[agent_idx] < LOW_BATTERY_THRESHOLD:
                penalty = LOW_BATTERY_PENALTY
                reward_components['low_battery'] += penalty
                local_rewards[agent_idx] += penalty

            safe_return_margin = self.safe_return_battery_margin(agent_idx)
            step_data['safe_return_margin_after'][agent_idx] = float(
                safe_return_margin
            )
            energy_margin_delta = (
                safe_return_margin
                - step_data['safe_return_margin_before'][agent_idx]
            )
            step_data['energy_margin_delta_by_agent'][agent_idx] = float(
                energy_margin_delta
            )
            if agent_idx in energy_return_agents_at_start:
                energy_navigation_reward = (
                    ENERGY_MARGIN_SHAPING_FACTOR
                    * float(np.clip(energy_margin_delta, -1.0, 1.0))
                )
                reward_components[
                    'energy_navigation'
                ] += energy_navigation_reward
                local_rewards[agent_idx] += energy_navigation_reward
                step_data['energy_return_progress_flags'][agent_idx] = int(
                    energy_margin_delta > 1e-8
                )
                step_data['energy_return_regress_flags'][agent_idx] = int(
                    energy_margin_delta < -1e-8
                )
            if safe_return_margin < 0.0:
                reward_components[
                    'low_battery'
                ] += SAFE_RETURN_RESERVE_PENALTY
                local_rewards[agent_idx] += SAFE_RETURN_RESERVE_PENALTY
                step_data['reserve_violation_flags'][agent_idx] = 1

            if self.batteries[agent_idx] <= 0:
                reward_components['battery'] += BATTERY_DEPLETION_PENALTY
                local_rewards[agent_idx] += BATTERY_DEPLETION_PENALTY
                self.batteries[agent_idx] = 0
                self.battery_depleted[agent_idx] = True
                self.drone_died[agent_idx] = True
                self.death_reminder_steps_remaining[
                    agent_idx
                ] = POST_DEPLETION_REMINDER_STEPS
                step_data['death_penalty_applications'][agent_idx] = 1
                died_at_assigned_zone = bool(
                    tuple(self.agents[agent_idx])
                    == tuple(self.landing_zones[agent_idx])
                )
                step_data['battery_depletion_events'].append({
                    'agent': agent_idx,
                    'step': self.episode_step,
                    'position': list(self.agents[agent_idx]),
                    'battery_drain': float(total_battery_drain),
                    'wind_battery_drain': float(wind_battery_drain),
                    'safe_return_margin': float(safe_return_margin),
                    'drone_died': True,
                    'died_at_assigned_landing_zone': died_at_assigned_zone,
                    'full_death_penalty': float(BATTERY_DEPLETION_PENALTY),
                    'scheduled_reminder_penalties': int(
                        POST_DEPLETION_REMINDER_STEPS
                    ),
                })
                if (died_at_assigned_zone
                        and not self.dead_landing_penalized[agent_idx]):
                    
                    
                    
                    reward_components['landing'] += DEAD_LANDING_PENALTY
                    local_rewards[agent_idx] += DEAD_LANDING_PENALTY
                    self.dead_landing_penalized[agent_idx] = True
                    dead_event = {
                        'agent': agent_idx,
                        'step': self.episode_step,
                        'position': list(self.agents[agent_idx]),
                        'at_assigned_zone': True,
                        'penalty': float(DEAD_LANDING_PENALTY),
                        'reason': 'arrived_at_pad_on_depletion_transition',
                    }
                    step_data['dead_landing_events'].append(dead_event)
                    step_data['landing_events'].append({
                        'agent': agent_idx,
                        'successful': False,
                        'reward': float(DEAD_LANDING_PENALTY),
                        'forced_by_terminal_action_mask': False,
                        'post_death': True,
                        'energy_return_landing': False,
                        'zone_arrival_step': -1,
                        'steps_from_zone_arrival': -1,
                    })
                clean_step[agent_idx] = False

        if operational_at_start:
            clean_unit_reward = CLEAN_STEP_BONUS / len(operational_at_start)
            for agent_idx in operational_at_start:
                if clean_step[agent_idx]:
                    reward_components['clean'] += clean_unit_reward
                    local_rewards[agent_idx] += clean_unit_reward

        if self.dynamic_spawning and not self.all_patients_spawned():
            self.new_patient_timer -= 1
        if (self.dynamic_spawning
                and not self.all_patients_spawned()
                and self.new_patient_timer <= 0):
            remaining_patients = sum(
                not self.patient_active[patient_idx]
                for patient_idx in range(self.episode_max_patients)
            )
            maximum_interval = (
                self.patient_spawn_interval + self.patient_spawn_jitter
            )
            future_spawn_events = max(0, (
                self.final_patient_spawn_step - self.episode_step
            ) // max(1, maximum_interval))
            if self.episode_step >= self.final_patient_spawn_step:
                
                
                minimum_spawn = remaining_patients
                maximum_spawn = remaining_patients
            else:
                maximum_spawn = min(
                    self.maximum_patient_spawn_batch, remaining_patients
                )
                minimum_spawn = min(
                    maximum_spawn,
                    max(
                        self.minimum_patient_spawn_batch,
                        remaining_patients
                        - self.maximum_patient_spawn_batch
                        * future_spawn_events,
                    ),
                ) if maximum_spawn else 0
            spawn_count = (
                random.randint(minimum_spawn, maximum_spawn)
                if maximum_spawn else 0
            )
            for _ in range(spawn_count):
                for patient_idx in range(self.episode_max_patients):
                    if not self.patient_active[patient_idx]:
                        self.patient_active[patient_idx] = True
                        self.patient_timers[
                            patient_idx
                        ] = self.episode_patient_timer
                        self.patient_initial_timers[
                            patient_idx
                        ] = self.episode_patient_timer
                        
                        
                        
                        
                        self.patient_weights[patient_idx] = (
                            self.initial_patient_weights[patient_idx]
                        )
                        self.updated_patient_weights[patient_idx] = (
                            float(self.patient_weights[patient_idx])
                        )
                        self.sample_patient_survival_profile(patient_idx)
                        self.patients_died[patient_idx] = False
                        self.patient_spawn_steps[patient_idx] = self.episode_step
                        step_data['patient_spawn_events'].append(patient_idx)
                        break
            self.new_patient_timer = (
                self.sample_spawn_interval()
                if not self.all_patients_spawned() else 0
            )

        for patient_idx in range(self.episode_max_patients):
            if (not self.patient_active[patient_idx]
                    or self.patients_delivered[patient_idx]):
                continue
            self.patient_timers[patient_idx] -= 1
            if self.patient_timers[patient_idx] <= 0:
                
                
                
                
                initial_weight = self.initial_patient_weights[patient_idx]
                death_penalty = PATIENT_DEATH_PENALTY * (
                    1.0
                    + PRIORITY_DEATH_PENALTY_GROWTH * (initial_weight - 1)
                )
                reward_components['patient_death'] += death_penalty
                self.patients_delivered[patient_idx] = True
                self.patients_died[patient_idx] = True
                self.patient_resolution_steps[patient_idx] = self.episode_step
                step_data['patient_death_events'].append({
                    'patient': patient_idx,
                    'initial_weight': self.initial_patient_weights[patient_idx],
                    'final_weight': self.patient_weights[patient_idx],
                    'initial_timer': self.patient_initial_timers[patient_idx],
                    'response_time_ratio': 1.0,
                    'response_time_steps': int(
                        self.episode_step
                        - self.patient_spawn_steps[patient_idx]
                    ),
                    'survival_probability': float(
                        self.patient_survival_probabilities[patient_idx]
                    ),
                    'death_penalty': float(death_penalty),
                    'step': self.episode_step,
                })
                continue

            previous_weight = int(self.patient_weights[patient_idx])
            self.update_patient_deterioration(patient_idx)
            if self.patient_weights[patient_idx] > previous_weight:
                step_data['patient_weight_escalation_events'].append({
                    'patient': patient_idx,
                    'step': self.episode_step,
                    'elapsed_steps': int(
                        self.episode_step
                        - self.patient_spawn_steps[patient_idx]
                    ),
                    'timer_remaining': int(
                        self.patient_timers[patient_idx]
                    ),
                    'from_weight': previous_weight,
                    'to_weight': int(self.patient_weights[patient_idx]),
                    'survival_probability': float(
                        self.patient_survival_probabilities[patient_idx]
                    ),
                })

        
        
        
        
        
        
        
        response_wait_cost = 0.0
        for patient_idx in range(self.episode_max_patients):
            if (not self.patient_active[patient_idx]
                    or self.patients_delivered[patient_idx]):
                continue
            response_fraction = float(np.clip(
                (
                    self.episode_step
                    - self.patient_spawn_steps[patient_idx]
                ) / max(1, self.patient_initial_timers[patient_idx]),
                0.0,
                1.0,
            ))
            priority_fraction = (
                self.initial_patient_weights[patient_idx]
                / MAX_PATIENT_WEIGHT
            )
            response_wait_cost += (
                RESPONSE_WAIT_PENALTY_PER_PATIENT
                * priority_fraction
                * response_fraction
            )
        reward_components['response_time'] += response_wait_cost
        step_data['response_wait_cost'] = float(response_wait_cost)

        for agent_idx in range(NUM_AGENTS):
            if self.landed[agent_idx]:
                continue
            for patient_idx in range(self.episode_max_patients):
                if (not self.patient_active[patient_idx]
                        or self.patients_delivered[patient_idx]):
                    continue
                if self.agents[agent_idx] != self.patient_positions[patient_idx]:
                    continue
                timer_ratio = (
                    self.patient_timers[patient_idx]
                    / max(1, self.patient_initial_timers[patient_idx])
                )
                response_time_ratio = float(np.clip(
                    1.0 - timer_ratio, 0.0, 1.0
                ))
                initial_priority_fraction = (
                    self.initial_patient_weights[patient_idx]
                    / MAX_PATIENT_WEIGHT
                )
                delivery_reward = (
                    DELIVERY_COMPLETION_BONUS
                    + GOAL_REWARD * timer_ratio
                    * self.initial_patient_weights[patient_idx]
                )
                response_reward = (
                    RESPONSE_TIME_DELIVERY_REWARD
                    * initial_priority_fraction
                    * (1.0 - response_time_ratio) ** 2
                )
                service_potential_before = self.priority_service_potential()
                reward_components['delivery'] += delivery_reward
                reward_components['response_time'] += response_reward
                local_rewards[agent_idx] += delivery_reward
                local_rewards[agent_idx] += response_reward
                self.patients_delivered[patient_idx] = True
                self.patients_actually_delivered[patient_idx] = True
                self.patient_resolution_steps[patient_idx] = self.episode_step
                self.patient_delivery_agents[patient_idx] = agent_idx
                if self.first_delivery_step < 0:
                    self.first_delivery_step = self.episode_step
                self.last_delivery_step = self.episode_step
                service_potential_after = self.priority_service_potential()
                priority_service_reward = (
                    PRIORITY_SERVICE_POTENTIAL_SCALE
                    * max(
                        0.0,
                        service_potential_after - service_potential_before,
                    )
                )
                reward_components['fairness'] += priority_service_reward
                local_rewards[agent_idx] += priority_service_reward
                step_data['patient_delivery_events'].append({
                    'patient': patient_idx,
                    'agent': agent_idx,
                    'step': self.episode_step,
                    'timer_remaining': self.patient_timers[patient_idx],
                    'initial_timer': self.patient_initial_timers[patient_idx],
                    'response_time_ratio': float(
                        response_time_ratio
                    ),
                    'response_time_steps': int(
                        self.episode_step
                        - self.patient_spawn_steps[patient_idx]
                    ),
                    'initial_weight': self.initial_patient_weights[patient_idx],
                    'current_weight': self.patient_weights[patient_idx],
                    'survival_probability': float(
                        self.patient_survival_probabilities[patient_idx]
                    ),
                    'delivery_reward': float(delivery_reward),
                    'response_reward': float(response_reward),
                    'priority_service_reward': float(
                        priority_service_reward
                    ),
                    'priority_service_potential_before': float(
                        service_potential_before
                    ),
                    'priority_service_potential_after': float(
                        service_potential_after
                    ),
                    'reward': float(
                        delivery_reward
                        + response_reward
                        + priority_service_reward
                    ),
                })

        
        
        
        for agent_idx in range(NUM_AGENTS):
            landing_ready_now = self.landing_permitted(agent_idx)
            if (landing_ready_now
                    and self.landing_zone_arrival_steps[agent_idx] < 0):
                self.landing_zone_arrival_steps[agent_idx] = self.episode_step
                step_data['landing_zone_arrival_events'].append({
                    'agent': agent_idx,
                    'step': self.episode_step,
                    'position': list(self.agents[agent_idx]),
                    'energy_return_arrival': bool(
                        not self.all_patients_resolved()
                    ),
                })

        available = [
            i for i in range(NUM_AGENTS)
            if not self.landed[i] and not self.battery_depleted[i]
        ]
        minimum_agent_distance = 2 * self.grid_size
        for left in range(len(available)):
            for right in range(left + 1, len(available)):
                agent_a = available[left]
                agent_b = available[right]
                distance = self.manhattan_distance(
                    self.agents[agent_a], self.agents[agent_b]
                )
                minimum_agent_distance = min(minimum_agent_distance, distance)
                if 0 < distance <= CLOSENESS_RADIUS:
                    pair_penalty = CLOSENESS_PENALTY
                    reward_components['closeness'] += pair_penalty
                    local_rewards[agent_a] += pair_penalty / 2.0
                    local_rewards[agent_b] += pair_penalty / 2.0
                    step_data['closeness_pairs'] += 1
        step_data['minimum_agent_distance'] = (
            minimum_agent_distance if len(available) > 1 else -1
        )

        resolution_transition = (
            self.all_patients_resolved()
            and self.all_patients_resolved_step < 0
        )
        if resolution_transition:
            self.all_patients_resolved_step = self.episode_step
            self.landing_deadline = (
                self.all_patients_resolved_step + self.landing_grace_steps
            )
            
            
            reward_components['rescue_outcome'] += self.rescue_outcome_reward()
            reward_components['fairness'] += self.fairness_outcome_reward()
            reward_components[
                'triage_ordering'
            ] += self.triage_ordering_outcome_reward()
            reward_components[
                'triage_response'
            ] += self.triage_response_outcome_reward()
        failed_patient_outcome = (
            self.all_patients_resolved()
            and not self.rescue_success()
        )
        if failed_patient_outcome and self.irrecoverable_step < 0:
            self.irrecoverable_step = self.episode_step

        rescue_success = self.rescue_success()
        safe_return = self.safe_return_complete()
        success = self.mission_success()
        if safe_return and self.landing_completion_step < 0:
            self.landing_completion_step = self.episode_step
        fleet_inactive = all(
            self.landed[i] or self.battery_depleted[i]
            for i in range(NUM_AGENTS)
        )
        fleet_inactive_with_losses = bool(
            fleet_inactive
            and self.all_patients_resolved()
            and any(self.drone_died)
        )
        rescue_timeout = (
            not self.all_patients_resolved()
            and self.episode_step >= self.episode_max_steps
        )
        landing_timeout = (
            self.all_patients_resolved()
            and self.episode_step >= self.current_episode_deadline()
        )
        
        
        
        
        
        done = (
            safe_return
            or fleet_inactive_with_losses
            or rescue_timeout
            or landing_timeout
        )
        if success:
            self.termination_reason = "mission_success"
        elif safe_return:
            self.termination_reason = (
                "safe_return_below_application_thresholds"
                if self.perfect_rescue()
                else "safe_return_with_patient_losses"
            )
        elif fleet_inactive_with_losses:
            self.termination_reason = "fleet_exhausted_after_outcome"
        elif rescue_timeout:
            self.termination_reason = "rescue_timeout"
        elif landing_timeout:
            self.termination_reason = "landing_timeout"
        else:
            self.termination_reason = "in_progress"

        post_step_potential = self.fleet_potential_components()

        local_navigation_delta = np.zeros(NUM_AGENTS, dtype=np.float32)
        navigation_events = []
        for target in old_potential['navigation_targets']:
            agent_idx = int(target['agent'])
            target_position = tuple(target['position'])
            old_distance = self.manhattan_distance(
                old_positions[agent_idx], target_position
            )
            new_distance = self.manhattan_distance(
                self.agents[agent_idx], target_position
            )
            distance_delta = float(old_distance - new_distance)
            if distance_delta < -1.0 or distance_delta > 1.0:
                raise RuntimeError(
                    'A one-step navigation distance changed by more than one'
                )
            local_navigation_delta[agent_idx] = distance_delta
            if old_phase == 'landing':
                if distance_delta > 0.0:
                    step_data['landing_distance_reduced'][agent_idx] = 1
                elif distance_delta < 0.0:
                    step_data['landing_distance_increased'][agent_idx] = 1
                else:
                    step_data['landing_distance_unchanged'][agent_idx] = 1
            navigation_events.append({
                'agent': agent_idx,
                'kind': str(target['kind']),
                'index': int(target['index']),
                'old_distance': int(old_distance),
                'new_distance': int(new_distance),
                'distance_delta': float(distance_delta),
            })
        local_potential_rewards = SHAPING_FACTOR * local_navigation_delta
        step_data['wind_entry_progress_cells'] = float(sum(
            max(0.0, float(local_navigation_delta[agent_idx]))
            * step_data['wind_entries'][agent_idx]
            for agent_idx in range(NUM_AGENTS)
        ))
        step_data['low_signal_entry_progress_cells'] = float(sum(
            max(0.0, float(local_navigation_delta[agent_idx]))
            * step_data['low_signal_entries'][agent_idx]
            for agent_idx in range(NUM_AGENTS)
        ))
        local_rewards += local_potential_rewards
        reward_components['potential'] = float(local_potential_rewards.sum())
        potential_delta = float(local_navigation_delta.sum())
        raw_potential_change = potential_delta
        new_potential = post_step_potential
        step_data['navigation_events'] = navigation_events

        if safe_return:
            reward_components['safe_return'] += self.safe_return_reward()
            if success:
                reward_components['mission'] += MISSION_SUCCESS_REWARD
        elif done:
            delivered_fraction = (
                sum(
                    self.patients_actually_delivered[:self.episode_max_patients]
                ) / self.episode_max_patients
            )
            landed_fraction = (
                sum(self.landed) / NUM_AGENTS
                if self.all_patients_resolved() else 0.0
            )
            remaining_failure = max(
                0.0,
                1.0 - 0.75 * delivered_fraction - 0.25 * landed_fraction
            )
            reward_components['mission'] += (
                MISSION_FAILURE_PENALTY * remaining_failure
            )

        team_reward = float(sum(reward_components.values()))
        unattributed_reward = team_reward - float(local_rewards.sum())
        local_rewards += unattributed_reward / NUM_AGENTS
        if not np.isclose(local_rewards.sum(), team_reward, atol=1e-5):
            raise RuntimeError('Per-agent rewards do not sum to team reward')

        event_flags = 0
        if step_data['patient_delivery_events']:
            event_flags |= EVENT_DELIVERY
        if collision_pairs:
            event_flags |= EVENT_COLLISION
        if raw_potential_change > 1e-8:
            event_flags |= EVENT_PROGRESS
        if any(event['successful'] for event in step_data['landing_events']):
            event_flags |= EVENT_LANDING
        if done:
            event_flags |= EVENT_TERMINAL
        if old_phase == 'landing':
            event_flags |= EVENT_LANDING_PHASE
        if obstacle_agents:
            event_flags |= EVENT_OBSTACLE_COLLISION
        if (
                step_data['wind_hazard_selections']
                or step_data['low_signal_hazard_selections']
                or any(step_data['wind_entries'])
                or any(step_data['low_signal_entries'])
                or any(step_data['wind_exposure_steps'])
                or any(step_data['low_signal_exposure_steps'])):
            event_flags |= EVENT_HAZARD
        
        
        previous_wind_zones = set(self.wind_zones)
        previous_low_signal_zones = set(self.low_signal_zones)
        wind_refresh_due = self.wind_timer <= 1
        low_signal_refresh_due = self.low_signal_timer <= 1
        self.update_wind_zones()
        self.update_low_signal_zones()
        if wind_refresh_due or low_signal_refresh_due:
            self.refresh_return_energy_maps()
        step_data['wind_zone_refreshed'] = int(wind_refresh_due)
        step_data['low_signal_zone_refreshed'] = int(low_signal_refresh_due)
        if wind_refresh_due:
            step_data['wind_refresh_onset_agents'] = [
                int(
                    not self.landed[agent_idx]
                    and not self.battery_depleted[agent_idx]
                    and
                    tuple(self.agents[agent_idx]) not in previous_wind_zones
                    and tuple(self.agents[agent_idx]) in self.wind_zones
                )
                for agent_idx in range(NUM_AGENTS)
            ]
        if low_signal_refresh_due:
            step_data['low_signal_refresh_onset_agents'] = [
                int(
                    not self.landed[agent_idx]
                    and not self.battery_depleted[agent_idx]
                    and tuple(self.agents[agent_idx])
                    not in previous_low_signal_zones
                    and tuple(self.agents[agent_idx])
                    in self.low_signal_zones
                )
                for agent_idx in range(NUM_AGENTS)
            ]
        next_states = self.get_state()
        step_data.update({
            'team_reward': team_reward,
            'local_rewards': local_rewards.tolist(),
            'reward_components': reward_components,
            'potential_before': old_potential,
            'potential_after': new_potential,
            'potential_delta': float(potential_delta),
            'raw_potential_change': float(raw_potential_change),
            'local_potential_rewards': local_potential_rewards.tolist(),
            'phase_after': self.mission_phase(),
            'termination_reason': self.termination_reason,
            'event_flags': int(event_flags),
            'max_collision_streak': max(self.collision_streaks, default=0),
            'max_agent_collision_streak': max(
                new_pair_streaks.values(), default=0
            ),
            'max_obstacle_collision_streak': max(
                self.obstacle_collision_streaks, default=0
            ),
            'environment_step_latency_ms': (
                time.perf_counter_ns() - step_start_ns
            ) / 1_000_000.0,
        })
        rewards = [team_reward / NUM_AGENTS] * NUM_AGENTS
        return next_states, rewards, done, step_data

  
    def generate_random_positions(
        self, maximum_path_distance=0, active_patient_count=MAX_PATIENTS,
        maximum_landing_path_distance=0,
    ):

        total_needed = NUM_AGENTS + MAX_PATIENTS + NUM_AGENTS
        main_component = self.largest_traversable_component()
        eligible_positions = [
            position for position in main_component
            if 1 <= position[0] < self.grid_size - 1
            and 1 <= position[1] < self.grid_size - 1
        ]
        if len(eligible_positions) < total_needed:
            raise RuntimeError(
                'Largest traversable component cannot hold every mission entity'
            )

        def choose(candidates, count, selected, preferred_spacing=5):
            for minimum_distance in range(preferred_spacing, 0, -1):
                for _ in range(30):
                    shuffled = list(candidates)
                    random.shuffle(shuffled)
                    result = []
                    for position in shuffled:
                        if position in selected or position in result:
                            continue
                        if any(
                            self.manhattan_distance(position, existing)
                            < minimum_distance
                            for existing in selected + result
                        ):
                            continue
                        result.append(position)
                        if len(result) == count:
                            return result
            raise RuntimeError(
                f'Unable to place {count} curriculum entities in connected space'
            )

        starts = choose(
            eligible_positions, NUM_AGENTS, [], preferred_spacing=10
        )
        selected = list(starts)
        maximum_path_distance = max(0, int(maximum_path_distance))
        maximum_landing_path_distance = max(
            0, int(maximum_landing_path_distance)
        )
        active_patient_count = max(
            1, min(MAX_PATIENTS, int(active_patient_count))
        )
        start_distance_maps = [
            self.shortest_path_distance_map(start) for start in starts
        ]

        if maximum_path_distance > 0:
            bounded_patient_candidates = [
                position for position in eligible_positions
                if 1 <= min(
                    int(distance_map[position[0], position[1]])
                    for distance_map in start_distance_maps
                ) <= maximum_path_distance
            ]
            active_patients = choose(
                bounded_patient_candidates,
                active_patient_count,
                selected,
                preferred_spacing=4,
            )
        else:
            active_patients = choose(
                eligible_positions, active_patient_count,
                selected,
                preferred_spacing=8,
            )
        selected.extend(active_patients)

        landing_zones = []
        for agent_idx, distance_map in enumerate(start_distance_maps):
            candidates = eligible_positions
            if maximum_landing_path_distance > 0:
                candidates = [
                    position for position in eligible_positions
                    if 1 <= int(distance_map[position[0], position[1]])
                    <= maximum_landing_path_distance
                ]
            landing_zone = choose(
                candidates, 1, selected + landing_zones,
                preferred_spacing=4,
            )[0]
            landing_zones.append(landing_zone)
        selected.extend(landing_zones)

        inactive_count = MAX_PATIENTS - active_patient_count
        inactive_patients = choose(
            eligible_positions,
            inactive_count,
            selected,
            preferred_spacing=4,
        ) if inactive_count else []
        patients = active_patients + inactive_patients

        self.start_positions = starts
        self.patient_positions = patients
        self.landing_zones = landing_zones

    def reset(self, curriculum_stage=None):
        stage_index = (
            len(CURRICULUM_STAGES) - 1
            if curriculum_stage is None else int(curriculum_stage)
        )
        self.configure_curriculum_stage(stage_index)
        if not self.fixed_layout:
            self.generate_random_positions(
                maximum_path_distance=self.curriculum_max_distance,
                active_patient_count=self.episode_max_patients,
                maximum_landing_path_distance=(
                    self.curriculum_max_landing_distance
                ),
            )

        self.refresh_landing_distance_maps()

        self.agents = list(self.start_positions)
        self.batteries = [MAX_BATTERY] * NUM_AGENTS 
        self.landed = [False] * NUM_AGENTS
        self.battery_depleted = [False] * NUM_AGENTS
        self.drone_died = [False] * NUM_AGENTS
        self.death_reminder_steps_remaining = [0] * NUM_AGENTS
        self.dead_landing_penalized = [False] * NUM_AGENTS
        self.previous_actions = [ACTION_HOVER] * NUM_AGENTS
        self.previous_displacements = [(0, 0)] * NUM_AGENTS
        self.previous_collision_flags = [False] * NUM_AGENTS
        self.collision_streaks = [0] * NUM_AGENTS
        self.obstacle_collision_streaks = [0] * NUM_AGENTS
        self.collision_pair_streaks = {}
        self.landing_zone_arrival_steps = [-1] * NUM_AGENTS
        
        self.curriculum_initial_distances = [
            self.landing_shortest_distance(agent_index, position)
            for agent_index, position in enumerate(self.start_positions)
        ]
        self.curriculum_start_step = 0
        self.agent_path_lengths = [0] * NUM_AGENTS
        self.agent_unique_positions = [
            set([self.agents[i]]) for i in range(NUM_AGENTS)
        ]

        self.patients_delivered = [False] * MAX_PATIENTS
        self.patients_actually_delivered = [False] * MAX_PATIENTS
        self.patients_died = [False] * MAX_PATIENTS
        self.patient_timers = [self.episode_patient_timer] * MAX_PATIENTS
        self.patient_initial_timers = (
            [self.episode_patient_timer] * MAX_PATIENTS
        )
        self.patient_weights = [self.random_weight() for _ in range(MAX_PATIENTS)]
        self.initial_patient_weights = self.patient_weights.copy()
        self.updated_patient_weights = [float(value) for value in self.patient_weights]
        self.patient_decay_rates = [0.0] * MAX_PATIENTS
        self.patient_survival_offsets = [0.0] * MAX_PATIENTS
        self.patient_serious_thresholds = [0.0] * MAX_PATIENTS
        self.patient_critical_thresholds = [0.0] * MAX_PATIENTS
        self.patient_survival_probabilities = [1.0] * MAX_PATIENTS
        for patient_idx in range(MAX_PATIENTS):
            self.sample_patient_survival_profile(patient_idx)
        self.patient_active = [
            i < self.episode_initial_patients
            for i in range(MAX_PATIENTS)
        ]
        self.patient_spawn_steps = [
            0 if i < self.episode_initial_patients else -1
            for i in range(MAX_PATIENTS)
        ]
        self.patient_resolution_steps = [-1] * MAX_PATIENTS
        self.patient_delivery_agents = [-1] * MAX_PATIENTS
        self.episode_step = 0
        self.new_patient_timer = (
            self.sample_spawn_interval()
            if self.dynamic_spawning and not self.all_patients_spawned()
            else 0
        )
        self.first_delivery_step = -1
        self.last_delivery_step = -1
        self.all_patients_resolved_step = -1
        self.irrecoverable_step = -1
        self.landing_deadline = -1
        self.landing_completion_step = -1
        self.termination_reason = "in_progress"

        self.wind_zones = set()
        self.wind_rectangles = []
        self.wind_raster = self.cells_to_raster(self.wind_zones)
        self.wind_timer = WIND_APPEAR_INTERVAL
        self.low_signal_zones = set()
        self.low_signal_rectangles = []
        self.low_signal_raster = self.cells_to_raster(self.low_signal_zones)
        self.low_signal_timer = LOW_SIGNAL_APPEAR_INTERVAL

        self.astar_paths = self.compute_astar_paths()
        self.hazard_candidates = list({
            position for path in self.astar_paths for position in path
        })
        
        
        self.update_wind_zones(force=True)
        self.update_low_signal_zones(force=True)
        self.refresh_return_energy_maps()

        return self.get_state()

    
    
    

    
    
    
    
    

    
    
    
    
    

    
    
    
    
    

    
    
    
    
    

    
    
    
    
    
    

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
            
    
    
    
    
            
    
    
    
    

    
    
    
    
    
    
    
    
    

    
    
    
    
    
    
    
    
    
    

    

        
    def render(self, screen):
        screen.fill((255, 255, 255))
        font_small = pygame.font.SysFont("arial", 7)

        def indexed_color(index, saturation=80, value=80):

            color = pygame.Color(0)
            color.hsva = (
                (index * 137.508) % 360,
                saturation,
                value,
                100
            )
            return color.r, color.g, color.b

        
        for x in range(0, WINDOW_SIZE, self.cell_size):
            pygame.draw.line(screen, (200,200,200), (x,0), (x,WINDOW_SIZE))
        for y in range(0, WINDOW_SIZE, self.cell_size):
            pygame.draw.line(screen, (200,200,200), (0,y), (WINDOW_SIZE,y))

        
        for obs in self.obstacles:
            pygame.draw.rect(screen, (0,0,0),
                pygame.Rect(obs[0]*self.cell_size, obs[1]*self.cell_size,
                            self.cell_size, self.cell_size))

        
        for wz in self.wind_zones:
            pygame.draw.rect(screen, (255,165,0),
                pygame.Rect(wz[0]*self.cell_size, wz[1]*self.cell_size,
                            self.cell_size, self.cell_size))

        
        for lsz in self.low_signal_zones:
            pygame.draw.rect(screen, (138,43,226),
                pygame.Rect(lsz[0]*self.cell_size, lsz[1]*self.cell_size,
                            self.cell_size, self.cell_size))

        
        
        for index, landing_zone in enumerate(self.landing_zones):
            zone_rect = pygame.Rect(
                landing_zone[0] * self.cell_size,
                landing_zone[1] * self.cell_size,
                self.cell_size,
                self.cell_size
            )
            zone_fill = indexed_color(index, saturation=25, value=100)
            zone_border = indexed_color(index, saturation=80, value=80)

            pygame.draw.rect(screen, zone_fill, zone_rect)
            pygame.draw.rect(screen, zone_border, zone_rect, 2)

            zone_label = font_small.render(
                f"LZ{index + 1}",
                True,
                (0, 0, 0)
            )
            screen.blit(
                zone_label,
                (zone_rect.x + 1, zone_rect.y + 1)
            )

        
        for p in range(MAX_PATIENTS):
            if not self.patient_active[p]:
                continue
            pp = self.patient_positions[p]
            if self.patients_delivered[p]:
                color = (180, 180, 180)   
            else:
                ratio = (
                    self.patient_timers[p]
                    / max(1, self.patient_initial_timers[p])
                )
                if ratio > 0.6:
                    color = (255, 120, 120)   
                elif ratio > 0.3:
                    color = (255, 200, 50)    
                else:
                    color = (220, 0, 0)      
            pygame.draw.rect(screen, color,
                pygame.Rect(pp[0]*self.cell_size, pp[1]*self.cell_size,
                            self.cell_size, self.cell_size))
            
            
            weight_text = f"W:{self.patient_weights[p]}"
            surf_weight = font_small.render(weight_text, True, (50, 50, 50))
            screen.blit(surf_weight, (pp[0]*self.cell_size, pp[1]*self.cell_size))
            
            if not self.patients_delivered[p]:
                timer_text = f"T:{self.patient_timers[p]}"
                surf_timer = font_small.render(timer_text, True, (0,0,0))
                screen.blit(surf_timer, (pp[0]*self.cell_size, pp[1]*self.cell_size + 8))

        
        
        for agent_index, position in enumerate(self.agents):
            landed = (
                agent_index < len(self.landed)
                and self.landed[agent_index]
            )

            battery = (
                self.batteries[agent_index]
                if agent_index < len(self.batteries)
                else 0
            )

            agent_color = indexed_color(
                agent_index,
                saturation=85,
                value=35 if landed else 80
            )

            center = (
                position[0] * self.cell_size + self.cell_size // 2,
                position[1] * self.cell_size + self.cell_size // 2
            )
            radius = max(2, self.cell_size // 3)

            pygame.draw.circle(
                screen,
                agent_color,
                center,
                radius
            )
            pygame.draw.circle(
                screen,
                (255, 255, 255),
                center,
                radius,
                2
            )

            
            agent_label = font_small.render(
                str(agent_index + 1),
                True,
                (255, 255, 255)
            )
            label_rect = agent_label.get_rect(center=center)
            screen.blit(agent_label, label_rect)

            
            battery_percentage = max(
                0.0,
                min(1.0, battery / MAX_BATTERY)
            )

            bar_width = self.cell_size - 2
            bar_height = 3
            bar_x = position[0] * self.cell_size + 1
            bar_y = max(0, position[1] * self.cell_size - 5)

            pygame.draw.rect(
                screen,
                (100, 100, 100),
                (bar_x, bar_y, bar_width, bar_height)
            )

            if battery_percentage > 0:
                if battery_percentage > 0.5:
                    battery_color = (0, 255, 0)
                elif battery_percentage > 0.2:
                    battery_color = (255, 255, 0)
                else:
                    battery_color = (255, 0, 0)

                pygame.draw.rect(
                    screen,
                    battery_color,
                    (
                        bar_x,
                        bar_y,
                        int(bar_width * battery_percentage),
                        bar_height
                    )
                )

        pygame.display.flip()
