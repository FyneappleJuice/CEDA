"""Configuration constants: grid world, rewards, hyperparameters and curriculum."""
import os
import sys

HEADLESS_MODE = (
    "--headless" in sys.argv
    or os.environ.get("CEDA_HEADLESS", "").lower() in {"1", "true", "yes"}
    or (sys.platform.startswith("linux") and not os.environ.get("DISPLAY"))
)

if HEADLESS_MODE:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

MODEL_VERSION = "CEDA-FGCS"

GRID_SIZE = 100
CELL_SIZE = 10
WINDOW_SIZE = GRID_SIZE * CELL_SIZE

NUM_OBSTACLES = 800
NUM_WIND_ZONE_RECTANGLES = 6
NUM_LOW_SIGNAL_ZONE_RECTANGLES = 5
HAZARD_RECTANGLE_MIN_WIDTH = 6
HAZARD_RECTANGLE_MAX_WIDTH = 12
HAZARD_RECTANGLE_MIN_HEIGHT = 6
HAZARD_RECTANGLE_MAX_HEIGHT = 10

HAZARD_ROUTE_MIN_FRACTION = 0.30
HAZARD_ROUTE_MAX_FRACTION = 0.75
HAZARD_MAX_RECTANGLE_OVERLAP = 0.20
HAZARD_MAX_SAFE_DETOUR_RATIO = 1.50
HAZARD_PLACEMENT_ATTEMPTS = 24
WIND_APPEAR_INTERVAL = 1500
LOW_SIGNAL_APPEAR_INTERVAL = 1500

LOCAL_GRID_RADIUS = 10
LOCAL_GRID_SIZE = 2 * LOCAL_GRID_RADIUS + 1

MAX_PATIENT_TIMER = 300

NUM_AGENTS = 5
NUM_INITIAL_PATIENTS = 20
MAX_PATIENTS = 50
NEW_PATIENT_SPAWN_INTERVAL = 60
PATIENT_SPAWN_INTERVAL_JITTER = 5
MIN_PATIENT_SPAWN_INTERVAL = (
    NEW_PATIENT_SPAWN_INTERVAL - PATIENT_SPAWN_INTERVAL_JITTER
)
MAX_PATIENT_SPAWN_INTERVAL = (
    NEW_PATIENT_SPAWN_INTERVAL + PATIENT_SPAWN_INTERVAL_JITTER
)
FINAL_PATIENT_SPAWN_STEP = 400
MIN_PATIENT_SPAWN_BATCH = 4
MAX_PATIENT_SPAWN_BATCH = 6
LEVEL1_PATIENT_WEIGHT = 1
LEVEL2_PATIENT_WEIGHT = 2
LEVEL3_PATIENT_WEIGHT = 3
MAX_PATIENT_WEIGHT = 3

SURVIVAL_DECAY_RANGES = {
    1: (0.02, 0.05),
    2: (0.05, 0.10),
    3: (0.10, 0.20),
}
SURVIVAL_OFFSET_RANGES = {
    1: (3.0, 5.0),
    2: (2.0, 3.5),
    3: (1.0, 2.5),
}
SERIOUS_SURVIVAL_THRESHOLD_RANGE = (0.40, 0.70)
CRITICAL_SURVIVAL_THRESHOLD_RANGE = (0.10, 0.30)

ACTION_NORTH = 0
ACTION_SOUTH = 1
ACTION_WEST = 2
ACTION_EAST = 3
ACTION_HOVER = 4
ACTION_LAND = 5
ACTION_DIM = 6
ACTION_NAMES = ("north", "south", "west", "east", "hover", "land")
MOVEMENT_OFFSETS = ((0, -1), (0, 1), (-1, 0), (1, 0))
DRONE_STATE_DIM = 16 + ACTION_DIM
PATIENT_STATE_DIM = 10

NUM_EPISODES = 12000
MAX_STEPS = 800
DEFAULT_LANDING_GRACE_STEPS = 400

MAX_BATTERY = 100.0
BATTERY_DRAIN_PER_STEP = 0.20
BATTERY_DRAIN_IN_WIND = 2.30
BATTERY_DRAIN_AT_LANDING_ZONE = 0.02
LOW_BATTERY_THRESHOLD = 20.0
SAFE_RETURN_BATTERY_BUFFER = 18.0

ENERGY_RETURN_TRIGGER_MARGIN = 0.0
RETURN_ENERGY_RISK_MULTIPLIER = 1.0

POST_DEPLETION_REMINDER_STEPS = 2
POST_DEPLETION_REMINDER_PENALTY = -20.0

DEAD_LANDING_PENALTY = -300.0
LOW_SIGNAL_FAILURE_PROB = 0.5
WIND_MOVEMENT_FAILURE_PROB = 0.15

LEARNING_RATE = 5.0e-5
GAMMA = 0.995
BATCH_SIZE = 256
BUFFER_CAPACITY = 500000
REPLAY_WARMUP = 50000
N_STEP = 5
PER_ALPHA = 0.4
PER_BETA_START = 0.4
PER_BETA_END = 1.0
PER_EPSILON = 1e-5
PER_PRIORITY_MAX = 15.0
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_MID = 0.15

EPSILON_MID_STEP = 1250000
EPSILON_END_STEP = 3000000

CURRICULUM_EPSILON_RESET = 0.25
CURRICULUM_EPSILON_FLOOR = 0.03
CURRICULUM_EPSILON_DECAY_EPISODES = 750
TARGET_UPDATE_STEPS = 625
GRADIENT_CLIP = 7.5
TRAIN_EVERY_STEPS = 32
UPDATES_PER_TRAIN = 1
TD_REWARD_SCALE = 0.05
LOCAL_TD_LOSS_WEIGHT = 0.25
REPLAY_UNIFORM_FRACTION = 0.20
REPLAY_RESCUE_FRACTION = 0.60
REPLAY_LANDING_FRACTION = 0.20
ATTENTION_DIAGNOSTIC_INTERVAL = 250
ROLLOUT_WORKERS = 8
ROLLOUT_CHUNK_STEPS = 64
ROLLOUT_QUEUE_SIZE = 16
POLICY_MAX_LAG = 8

CURRICULUM_STAGES = (
    {
        'stage': 0, 'name': 'five_patient_navigation_100x100',
        'initial_patients': 5, 'max_patients': 5,
        'dynamic_spawning': False, 'maximum_path_distance': 20,
        'maximum_landing_path_distance': 20,
        'patient_timer': 300, 'spawn_interval': 60,
        'spawn_jitter': 5, 'spawn_batch_min': 4, 'spawn_batch_max': 6,
        'final_spawn_step': 400,
        'hazard_fraction': 0.50, 'hazard_penalty_scale': 0.25,
        'minimum_episodes': 250,
        'maximum_episodes': 750, 'delivery_gate': 0.70,
        'triage_gate': 0.70, 'landing_gate': 0.85,
        'lower_triage_gate': 0.50, 'collision_rate_gate': 0.020,
        'acuity_priority_gate': 0.0, 'priority_fairness_gate': 0.65,
        'triage_ordering_gate': 0.0,
        'wind_avoidance_gate': 0.50, 'low_signal_avoidance_gate': 0.50,
        'minimum_hazard_opportunities': 20,
        'response_ordering_gate': 0.0,
        'battery_depletion_free_gate': 0.90,
        'reserve_violation_gate': 0.050,
    },
    {
        'stage': 1, 'name': 'twenty_five_patient_cross_layer_100x100',
        'initial_patients': 15, 'max_patients': 25,
        'dynamic_spawning': True, 'maximum_path_distance': 64,
        'maximum_landing_path_distance': 45,
        'patient_timer': 260, 'spawn_interval': 45,
        'spawn_jitter': 4, 'spawn_batch_min': 5, 'spawn_batch_max': 7,
        'final_spawn_step': 120,
        'hazard_fraction': 1.00, 'hazard_penalty_scale': 0.90,
        'minimum_episodes': 500,
        'maximum_episodes': 1750, 'delivery_gate': 0.68,
        'triage_gate': 0.72, 'landing_gate': 0.85,
        'lower_triage_gate': 0.40, 'collision_rate_gate': 0.010,
        'acuity_priority_gate': 0.50, 'priority_fairness_gate': 0.65,
        'triage_ordering_gate': 0.50,
        'wind_avoidance_gate': 0.90, 'low_signal_avoidance_gate': 0.90,
        'minimum_hazard_opportunities': 50,
        'response_ordering_gate': 0.55,
        'battery_depletion_free_gate': 0.93,
        'reserve_violation_gate': 0.030,
    },
    {
        'stage': 2, 'name': 'full_5_drone_50_patient_100x100_cross_layer',
        'initial_patients': NUM_INITIAL_PATIENTS, 'max_patients': MAX_PATIENTS,
        'dynamic_spawning': True, 'maximum_path_distance': 0,
        'maximum_landing_path_distance': 50,
        'patient_timer': 220, 'spawn_interval': 25,
        'spawn_jitter': 2, 'spawn_batch_min': 8, 'spawn_batch_max': 10,
        'final_spawn_step': 90,
        'hazard_fraction': 1.00, 'hazard_penalty_scale': 1.75,
        'minimum_episodes': 0,
        'maximum_episodes': NUM_EPISODES, 'delivery_gate': 0.70,
        'triage_gate': 0.75, 'landing_gate': 0.85,
        'lower_triage_gate': 0.40, 'collision_rate_gate': 0.003,
        'acuity_priority_gate': 0.53, 'priority_fairness_gate': 0.70,
        'triage_ordering_gate': 0.54,
        'wind_avoidance_gate': 0.98, 'low_signal_avoidance_gate': 0.98,
        'minimum_hazard_opportunities': 75,
        'response_ordering_gate': 0.62,
        'battery_depletion_free_gate': 0.97,
        'reserve_violation_gate': 0.010,
    },
)
CURRICULUM_REQUIRED_PASSES = 2
CURRICULUM_FORCE_PROMOTION_AT_MAXIMUM = True
CURRICULUM_CURRENT_PROBABILITY = 0.80
CURRICULUM_PREVIOUS_PROBABILITY = 0.10
CURRICULUM_FULL_PROBABILITY = 0.10

for _stage in CURRICULUM_STAGES:
    _landing_radius = int(_stage['maximum_landing_path_distance'])
    _required_start_return_battery = (
        _landing_radius
        * BATTERY_DRAIN_PER_STEP
        * RETURN_ENERGY_RISK_MULTIPLIER
        + SAFE_RETURN_BATTERY_BUFFER
        + ENERGY_RETURN_TRIGGER_MARGIN
    )
    if _required_start_return_battery > MAX_BATTERY + 1e-9:
        raise RuntimeError(
            f"Curriculum stage {_stage['stage']} requires "
            f"{_required_start_return_battery:.3f} battery units to keep its "
            f"start-to-pad route above the return trigger, exceeding the "
            f"{MAX_BATTERY:.3f}-unit budget"
        )
del _stage, _landing_radius, _required_start_return_battery

EVALUATION_EVERY_EPISODES = 250
EVALUATION_EPISODES = 20

EVALUATION_TRACE_EPISODES = 1
EVALUATION_TRACE_MAX_RECORDS = 128
MAX_RECORDED_OBSTACLE_EVENTS_PER_EPISODE = 128

ENTITY_EMBED_DIM = 64
ATTENTION_HEADS = 4
SET_ATTENTION_BLOCKS = 2
SELF_EMBED_DIM = 128
GRID_EMBED_DIM = 64
AGENT_ID_EMBED_DIM = 16
CENTRAL_GRID_EMBED_DIM = 32
MISSION_STATE_DIM = 12
FUSION_HIDDEN_DIM = 256
MIXER_EMBED_DIM = 64
GLOBAL_EMBED_DIM = 128
AGENT_MIX_CONTEXT_DIM = 128

DELIVERY_TRIAGE_ALPHA = 0.50
GOAL_REWARD = 10.0
DELIVERY_COMPLETION_BONUS = 5.0
STEP_PENALTY = -0.02
CLEAN_STEP_BONUS = 0.01
COLLISION_PENALTY = -45.0
AGENT_COLLISION_PENALTY = -45.0
DOMINATED_OBSTACLE_SELECTION_PENALTY = -8.0
DOMINATED_AGENT_CONFLICT_PENALTY = -8.0
BATTERY_DEPLETION_PENALTY = -100.0
LOW_BATTERY_PENALTY = -0.1
ENERGY_USAGE_PENALTY_PER_UNIT = -0.05
SAFE_RETURN_RESERVE_PENALTY = -3.00
ENERGY_MARGIN_SHAPING_FACTOR = 5.0
WIND_PENALTY = -3.00
LOW_SIGNAL_PENALTY = -4.00
WIND_ENTRY_PENALTY = -4.00
LOW_SIGNAL_ENTRY_PENALTY = -5.00

WIND_DOMINATED_SELECTION_PENALTY = -6.00
WIND_SHORTCUT_SELECTION_PENALTY = -3.00
LOW_SIGNAL_DOMINATED_SELECTION_PENALTY = -8.00
LOW_SIGNAL_SHORTCUT_SELECTION_PENALTY = -4.00

SHAPING_FACTOR = 0.5
PATIENT_DEATH_PENALTY = -30.0
RESPONSE_WAIT_PENALTY_PER_PATIENT = -0.015
RESPONSE_TIME_DELIVERY_REWARD = 12.0
LANDING_REWARD = 30.0
EARLY_LANDING_PENALTY = -2.0
LAND_WRONG_PENALTY = -0.1
RESCUE_OUTCOME_LINEAR_REWARD = 100.0
RESCUE_OUTCOME_QUADRATIC_REWARD = 100.0
SAFE_RETURN_BASE_REWARD = 20.0
SAFE_RETURN_QUALITY_REWARD = 50.0
MISSION_SUCCESS_REWARD = 125.0
MISSION_FAILURE_PENALTY = -40.0
FAIRNESS_OUTCOME_REWARD = 50.0
TRIAGE_ORDERING_OUTCOME_REWARD = 50.0
TRIAGE_RESPONSE_OUTCOME_REWARD = 100.0

PRIORITY_SERVICE_POTENTIAL_SCALE = 300.0
PRIORITY_DEATH_PENALTY_GROWTH = 0.25
APPLICATION_DELIVERY_SUCCESS_THRESHOLD = 0.70
APPLICATION_TRIAGE_SUCCESS_THRESHOLD = 0.80
APPLICATION_LOWER_TRIAGE_FLOOR = 0.40
APPLICATION_ACUITY_PRIORITY_THRESHOLD = 0.55

TRIAGE_CLASS_DELIVERY_TARGETS = {
    1: 0.50,
    2: 0.70,
    3: 0.90,
}
APPLICATION_PRIORITY_FAIRNESS_THRESHOLD = 0.60
APPLICATION_TRIAGE_ORDERING_THRESHOLD = 0.55
APPLICATION_TRIAGE_RESPONSE_THRESHOLD = 0.60
CLOSENESS_PENALTY = -0.5
CLOSENESS_RADIUS  = 4
HOVER_PENALTY = -1.0
LANDING_HOVER_PENALTY = -1.0
ENERGY_STANDBY_HOVER_PENALTY = -0.02
COLLISION_STREAK_CAP = 4
COLLISION_STREAK_PENALTY_GROWTH = 1.0
MIXER_MIN_RAW_WEIGHT = 0.10
REWARD_COMPONENT_NAMES = (
    'step', 'clean', 'delivery', 'patient_death',
    'obstacle_collision', 'agent_collision', 'battery',
    'wind', 'low_signal', 'wind_routing', 'low_signal_routing',
    'low_battery', 'energy_navigation', 'response_time', 'landing', 'hover',
    'closeness', 'potential', 'rescue_outcome', 'fairness',
    'triage_ordering', 'triage_response', 'safe_return', 'mission'
)

EVENT_DELIVERY = 1
EVENT_COLLISION = 2
EVENT_PROGRESS = 4
EVENT_LANDING = 8
EVENT_TERMINAL = 16
EVENT_LANDING_PHASE = 32
EVENT_OBSTACLE_COLLISION = 64
EVENT_HAZARD = 128
EVENT_PRIORITY_MULTIPLIERS = {
    EVENT_DELIVERY: 1.75,
    EVENT_COLLISION: 4.00,
    EVENT_PROGRESS: 1.10,
    EVENT_LANDING: 2.0,
    EVENT_TERMINAL: 1.10,
    
    
    EVENT_LANDING_PHASE: 1.0,
    EVENT_OBSTACLE_COLLISION: 4.50,
    
    
    EVENT_HAZARD: 4.00,
}

