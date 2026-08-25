#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace wvs_core {

struct PointConfig {
    float x = 0.0F;
    float y = 0.0F;
};

struct ObstacleConfig {
    float x = 0.0F;
    float y = 0.0F;
    float radius = 1.0F;
};

struct EnvConfig {
    int width = 100;
    int height = 100;
    int max_episode_steps = 500;
    int seed = 42;

    float wolf_max_accel = 0.6F;
    float sheep_max_accel = 0.7F;
    float wolf_max_speed = 10.0F;
    float sheep_max_speed = 8.03F;
    float wolf_radius = 5.0F;
    float sheep_radius = 3.0F;
    float natural_speed_decay = 0.1F;
    float collision_bounce = 0.0F;

    int obstacle_count = 0;
    float obstacle_radius_min = 10.0F;
    float obstacle_radius_max = 20.0F;
    float min_spawn_distance = 50.0F;
    float spawn_margin = 20.0F;
    std::optional<PointConfig> wolf_spawn;
    std::optional<PointConfig> sheep_spawn;
    std::optional<std::vector<ObstacleConfig>> manual_obstacles;
};

struct ObsConfig {
    int ray_count = 16;
    int fov_sector_count = 16;
    int fov_samples_per_sector = 5;
    float sensor_range = 180.0F;
    float near_range = 80.0F;
    float reference_episode_steps = 500.0F;
    float global_max_agent_speed = 10.0F;
    float global_max_relative_speed = 20.0F;
    int token_feature_dim = 8;
    int token_count = 35;
};

struct RewardConfig {
    float catch_reward = 60.0F;
    float sheep_die_penalty = -60.0F;
    float escape_reward = 25.0F;
    float wolf_timeout_penalty = -8.0F;

    float wolf_alive_penalty = -0.005F;
    float sheep_alive_reward = 0.02F;
    float wolf_crash_penalty = 0.0F;
    float sheep_crash_penalty = -6.0F;

    float wolf_distance_coef = 16.0F;
    float wolf_near_distance_coef = 8.0F;
    float wolf_near_distance_range = 60.0F;
    float wolf_near_distance_power = 2.0F;
    float sheep_distance_coef = 6.0F;
    float sheep_near_danger_coef = 8.0F;
    float sheep_near_danger_range = 60.0F;
    float sheep_near_danger_power = 2.0F;
    float sheep_clearance_coef = 2.0F;
    float wolf_wall_stick_penalty = -0.005F;
    float sheep_wall_stick_penalty = -0.02F;
    float wall_stick_penalty_range = 12.0F;
    float wall_stick_penalty_power = 2.0F;
};

}  // namespace wvs_core
