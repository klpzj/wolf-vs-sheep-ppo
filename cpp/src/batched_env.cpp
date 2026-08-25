#include "wvs_core/batched_env.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

#include <pybind11/stl.h>

namespace py = pybind11;

namespace wvs_core {
namespace {

constexpr int kRoleCount = 2;
constexpr int kActionDim = 2;
constexpr std::int32_t kResultRunning = 0;
constexpr std::int32_t kResultCaught = 1;
constexpr std::int32_t kResultTimeout = 2;
constexpr std::int32_t kResultBothCrashed = 3;
constexpr std::int32_t kResultWolfCrashed = 4;
constexpr std::int32_t kResultSheepCrashed = 5;
constexpr float kPi = 3.14159265358979323846F;
constexpr float kSelfToken = 0.0F;
constexpr float kOpponentToken = 1.0F;
constexpr float kTimeToken = 2.0F;
constexpr float kRayToken = 3.0F;
constexpr float kFovToken = 4.0F;

float norm2(float x, float y) {
    return std::sqrt(x * x + y * y);
}

float dot2(float ax, float ay, float bx, float by) {
    return ax * bx + ay * by;
}

float clamp_float(float value, float low, float high) {
    return std::max(low, std::min(value, high));
}

float safe_norm(float value, float scale) {
    return value / std::max(1e-6F, scale);
}

float clip_unit(float value) {
    return clamp_float(value, -1.0F, 1.0F);
}

float collision_bounce(const EnvConfig& cfg) {
    return clamp_float(cfg.collision_bounce, 0.0F, 1.0F);
}

float sequence_float(const py::handle& value, py::ssize_t index, const char* label) {
    py::sequence seq;
    try {
        seq = py::reinterpret_borrow<py::sequence>(value);
    } catch (const py::cast_error&) {
        throw py::value_error(std::string(label) + " must be a sequence");
    }
    if (py::len(seq) < index + 1) {
        throw py::value_error(std::string(label) + " must contain at least two values");
    }
    return seq[index].cast<float>();
}

std::array<float, 2> state_vector(const py::dict& state, const char* key) {
    py::str py_key(key);
    if (!state.contains(py_key)) {
        throw py::value_error(std::string("state missing key: ") + key);
    }
    return {sequence_float(state[py_key], 0, key), sequence_float(state[py_key], 1, key)};
}

PointConfig parse_point_handle(const py::handle& value, const char* label) {
    if (py::isinstance<py::dict>(value)) {
        py::dict dict = py::reinterpret_borrow<py::dict>(value);
        if (!dict.contains(py::str("x")) || !dict.contains(py::str("y"))) {
            throw py::value_error(std::string(label) + " must include x and y");
        }
        return {dict[py::str("x")].cast<float>(), dict[py::str("y")].cast<float>()};
    }
    return {sequence_float(value, 0, label), sequence_float(value, 1, label)};
}

ObstacleConfig parse_obstacle_handle(const py::handle& value, const char* label) {
    if (py::isinstance<py::dict>(value)) {
        py::dict dict = py::reinterpret_borrow<py::dict>(value);
        if (!dict.contains(py::str("x")) || !dict.contains(py::str("y"))) {
            throw py::value_error(std::string(label) + " must include x and y");
        }
        const py::str radius_key = dict.contains(py::str("radius")) ? py::str("radius") : py::str("r");
        if (!dict.contains(radius_key)) {
            throw py::value_error(std::string(label) + " must include radius");
        }
        return {
            dict[py::str("x")].cast<float>(),
            dict[py::str("y")].cast<float>(),
            dict[radius_key].cast<float>(),
        };
    }
    return {
        sequence_float(value, 0, label),
        sequence_float(value, 1, label),
        sequence_float(value, 2, label),
    };
}

std::array<float, 2> action_to_accel(const float* action, float max_accel) {
    float x = action[0];
    float y = action[1];
    if (!std::isfinite(x)) {
        x = std::isnan(x) ? 0.0F : (x > 0.0F ? 1.0F : -1.0F);
    }
    if (!std::isfinite(y)) {
        y = std::isnan(y) ? 0.0F : (y > 0.0F ? 1.0F : -1.0F);
    }
    const float norm = norm2(x, y);
    if (norm > 1.0F && norm > 1e-8F) {
        x /= norm;
        y /= norm;
    }
    return {x * max_accel, y * max_accel};
}

struct AxisReflection {
    float pos;
    float vel;
    bool hit;
    float crash_speed_sq;
};

AxisReflection reflect_axis_position(float pos, float vel, float low, float high, float bounce) {
    if (low >= high) {
        return {low, 0.0F, pos <= low || pos >= high, vel * vel};
    }

    if (bounce <= 1e-8F) {
        if (pos <= low) {
            const float crash_speed_sq = vel < 0.0F ? vel * vel : 0.0F;
            return {low, vel < 0.0F ? 0.0F : vel, true, crash_speed_sq};
        }
        if (pos >= high) {
            const float crash_speed_sq = vel > 0.0F ? vel * vel : 0.0F;
            return {high, vel > 0.0F ? 0.0F : vel, true, crash_speed_sq};
        }
        return {pos, vel, false, 0.0F};
    }

    bool hit_boundary = false;
    float crash_speed_sq = 0.0F;
    float reflected_pos = pos;
    float reflected_vel = vel;

    for (int idx = 0; idx < 8; ++idx) {
        if (reflected_pos < low) {
            hit_boundary = true;
            if (reflected_vel < 0.0F) {
                crash_speed_sq += reflected_vel * reflected_vel;
                reflected_vel = -reflected_vel * bounce;
            }
            reflected_pos = low + (low - reflected_pos);
        } else if (reflected_pos > high) {
            hit_boundary = true;
            if (reflected_vel > 0.0F) {
                crash_speed_sq += reflected_vel * reflected_vel;
                reflected_vel = -reflected_vel * bounce;
            }
            reflected_pos = high - (reflected_pos - high);
        } else {
            break;
        }
    }

    if (reflected_pos < low || reflected_pos > high) {
        const float span = high - low;
        const float period = 2.0F * span;
        float offset = std::fmod(reflected_pos - low, period);
        if (offset < 0.0F) {
            offset += period;
        }
        reflected_pos = low + (offset <= span ? offset : period - offset);
        reflected_vel = clamp_float(reflected_vel, -std::abs(vel), std::abs(vel));
    }

    if (reflected_pos <= low) {
        reflected_pos = low;
        if (reflected_vel < 0.0F) {
            crash_speed_sq += reflected_vel * reflected_vel;
            reflected_vel = -reflected_vel * bounce;
        }
        hit_boundary = true;
    } else if (reflected_pos >= high) {
        reflected_pos = high;
        if (reflected_vel > 0.0F) {
            crash_speed_sq += reflected_vel * reflected_vel;
            reflected_vel = -reflected_vel * bounce;
        }
        hit_boundary = true;
    }

    return {reflected_pos, reflected_vel, hit_boundary, crash_speed_sq};
}

float uniform_float(std::mt19937_64& rng, float low, float high) {
    std::uniform_real_distribution<float> dist(low, high);
    return dist(rng);
}

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

std::uint64_t episode_seed(std::uint64_t seed, int env_index, std::uint64_t reset_count) {
    std::uint64_t value = seed;
    value ^= static_cast<std::uint64_t>(env_index) * 0xBF58476D1CE4E5B9ULL;
    value ^= reset_count * 0x94D049BB133111EBULL;
    return splitmix64(value);
}

float distance_to_point(float ax, float ay, float bx, float by) {
    return norm2(ax - bx, ay - by);
}

bool point_clear_of_obstacles(float x, float y, float radius, const std::vector<ObstacleConfig>& obstacles) {
    for (const ObstacleConfig& obstacle : obstacles) {
        if (distance_to_point(x, y, obstacle.x, obstacle.y) <= radius + obstacle.radius) {
            return false;
        }
    }
    return true;
}

void validate_manual_point(const PointConfig& point, const char* label, float radius, const EnvConfig& cfg) {
    if (
        point.x < radius || point.x > static_cast<float>(cfg.width) - radius || point.y < radius ||
        point.y > static_cast<float>(cfg.height) - radius
    ) {
        throw py::value_error(std::string(label) + " must be inside the arena with room for its radius");
    }
}

void validate_manual_obstacles(const std::vector<ObstacleConfig>& obstacles, const EnvConfig& cfg) {
    for (std::size_t idx = 0; idx < obstacles.size(); ++idx) {
        const ObstacleConfig& obstacle = obstacles[idx];
        if (obstacle.radius <= 0.0F) {
            throw py::value_error("manual obstacle radius must be positive");
        }
        if (
            obstacle.x < obstacle.radius || obstacle.x > static_cast<float>(cfg.width) - obstacle.radius ||
            obstacle.y < obstacle.radius || obstacle.y > static_cast<float>(cfg.height) - obstacle.radius
        ) {
            throw py::value_error("manual obstacle must be inside the arena");
        }
        for (std::size_t other_idx = 0; other_idx < idx; ++other_idx) {
            const ObstacleConfig& other = obstacles[other_idx];
            if (distance_to_point(obstacle.x, obstacle.y, other.x, other.y) <= obstacle.radius + other.radius) {
                throw py::value_error("manual obstacles overlap");
            }
        }
    }
}

std::pair<bool, float> move_entity(EntityState& entity, float accel_x, float accel_y, const EnvConfig& cfg) {
    entity.vel_x = entity.vel_x * (1.0F - cfg.natural_speed_decay);
    entity.vel_y = entity.vel_y * (1.0F - cfg.natural_speed_decay);
    entity.vel_x += accel_x;
    entity.vel_y += accel_y;

    const float speed = norm2(entity.vel_x, entity.vel_y);
    if (speed > entity.max_speed && speed > 1e-8F) {
        entity.vel_x = entity.vel_x / speed * entity.max_speed;
        entity.vel_y = entity.vel_y / speed * entity.max_speed;
    }

    entity.pos_x += entity.vel_x;
    entity.pos_y += entity.vel_y;

    bool hit_boundary = false;
    float boundary_radial_speed_sq = 0.0F;
    const float min_x = entity.radius;
    const float max_x = static_cast<float>(cfg.width) - entity.radius;
    const float min_y = entity.radius;
    const float max_y = static_cast<float>(cfg.height) - entity.radius;

    const float bounce = collision_bounce(cfg);
    const AxisReflection x_reflection = reflect_axis_position(entity.pos_x, entity.vel_x, min_x, max_x, bounce);
    const AxisReflection y_reflection = reflect_axis_position(entity.pos_y, entity.vel_y, min_y, max_y, bounce);
    entity.pos_x = x_reflection.pos;
    entity.vel_x = x_reflection.vel;
    entity.pos_y = y_reflection.pos;
    entity.vel_y = y_reflection.vel;
    hit_boundary = x_reflection.hit || y_reflection.hit;
    boundary_radial_speed_sq = x_reflection.crash_speed_sq + y_reflection.crash_speed_sq;

    return {hit_boundary, std::sqrt(boundary_radial_speed_sq)};
}

bool entities_collide(const EntityState& a, const EntityState& b) {
    return norm2(a.pos_x - b.pos_x, a.pos_y - b.pos_y) <= (a.radius + b.radius);
}

bool swept_entities_collide(
    float a_start_x,
    float a_start_y,
    const EntityState& a,
    float b_start_x,
    float b_start_y,
    const EntityState& b
) {
    const float rel_start_x = b_start_x - a_start_x;
    const float rel_start_y = b_start_y - a_start_y;
    const float rel_end_x = b.pos_x - a.pos_x;
    const float rel_end_y = b.pos_y - a.pos_y;
    const float rel_delta_x = rel_end_x - rel_start_x;
    const float rel_delta_y = rel_end_y - rel_start_y;
    const float radius_sum = a.radius + b.radius;
    const float delta_norm_sq = dot2(rel_delta_x, rel_delta_y, rel_delta_x, rel_delta_y);
    float min_dist = 0.0F;
    if (delta_norm_sq <= 1e-8F) {
        min_dist = norm2(rel_start_x, rel_start_y);
    } else {
        const float t = clamp_float(-dot2(rel_start_x, rel_start_y, rel_delta_x, rel_delta_y) / delta_norm_sq, 0.0F, 1.0F);
        min_dist = norm2(rel_start_x + t * rel_delta_x, rel_start_y + t * rel_delta_y);
    }
    return min_dist <= radius_sum;
}

std::pair<bool, float> resolve_circle_collision(EntityState& entity, const ObstacleState& obstacle, const EnvConfig& cfg) {
    float diff_x = entity.pos_x - obstacle.pos_x;
    float diff_y = entity.pos_y - obstacle.pos_y;
    float dist = norm2(diff_x, diff_y);
    const float min_dist = entity.radius + obstacle.radius;
    if (dist >= min_dist) {
        return {false, 0.0F};
    }
    if (dist < 1e-8F) {
        diff_x = 1.0F;
        diff_y = 0.0F;
        dist = 1.0F;
    }

    const float normal_x = diff_x / dist;
    const float normal_y = diff_y / dist;
    const float velocity_towards_obstacle = dot2(entity.vel_x, entity.vel_y, normal_x, normal_y);
    const float radial_speed = std::max(0.0F, -velocity_towards_obstacle);
    entity.pos_x += normal_x * (min_dist - dist);
    entity.pos_y += normal_y * (min_dist - dist);

    if (velocity_towards_obstacle < 0.0F) {
        const float impulse = (1.0F + collision_bounce(cfg)) * velocity_towards_obstacle;
        entity.vel_x -= impulse * normal_x;
        entity.vel_y -= impulse * normal_y;
    }
    return {true, radial_speed};
}

float wall_clearance(const EntityState& entity, const EnvConfig& cfg) {
    const float clearance = std::min(
        std::min(entity.pos_x - entity.radius, static_cast<float>(cfg.width) - entity.radius - entity.pos_x),
        std::min(entity.pos_y - entity.radius, static_cast<float>(cfg.height) - entity.radius - entity.pos_y)
    );
    return std::max(0.0F, clearance);
}

float cast_ray_distance(
    float pos_x,
    float pos_y,
    float dir_x,
    float dir_y,
    const EnvConfig& cfg,
    const std::vector<ObstacleState>& obstacles,
    float max_distance
) {
    float min_dist = max_distance;

    for (const ObstacleState& obstacle : obstacles) {
        if (norm2(pos_x - obstacle.pos_x, pos_y - obstacle.pos_y) <= obstacle.radius) {
            return 0.0F;
        }
    }

    if (dir_x < -1e-6F) {
        const float d = -pos_x / dir_x;
        if (d < min_dist) {
            min_dist = d;
        }
    } else if (dir_x > 1e-6F) {
        const float d = (static_cast<float>(cfg.width) - pos_x) / dir_x;
        if (d < min_dist) {
            min_dist = d;
        }
    }

    if (dir_y < -1e-6F) {
        const float d = -pos_y / dir_y;
        if (d < min_dist) {
            min_dist = d;
        }
    } else if (dir_y > 1e-6F) {
        const float d = (static_cast<float>(cfg.height) - pos_y) / dir_y;
        if (d < min_dist) {
            min_dist = d;
        }
    }

    for (const ObstacleState& obstacle : obstacles) {
        const float offset_x = obstacle.pos_x - pos_x;
        const float offset_y = obstacle.pos_y - pos_y;
        const float t_ca = dot2(offset_x, offset_y, dir_x, dir_y);
        if (t_ca < 0.0F) {
            continue;
        }
        const float d2 = dot2(offset_x, offset_y, offset_x, offset_y) - t_ca * t_ca;
        const float radius_sq = obstacle.radius * obstacle.radius;
        if (d2 > radius_sq) {
            continue;
        }
        const float thc = std::sqrt(std::max(0.0F, radius_sq - d2));
        const float t0 = t_ca - thc;
        if (0.0F < t0 && t0 < min_dist) {
            min_dist = t0;
        }
    }

    return min_dist;
}

std::pair<float, int> cast_ray(
    float pos_x,
    float pos_y,
    float dir_x,
    float dir_y,
    const EnvConfig& cfg,
    const std::vector<ObstacleState>& obstacles,
    float max_distance
) {
    float min_dist = max_distance;
    int hit_type = 0;

    for (const ObstacleState& obstacle : obstacles) {
        if (norm2(pos_x - obstacle.pos_x, pos_y - obstacle.pos_y) <= obstacle.radius) {
            return {0.0F, 2};
        }
    }

    if (dir_x < -1e-6F) {
        const float d = -pos_x / dir_x;
        if (d < min_dist) {
            min_dist = d;
            hit_type = 1;
        }
    } else if (dir_x > 1e-6F) {
        const float d = (static_cast<float>(cfg.width) - pos_x) / dir_x;
        if (d < min_dist) {
            min_dist = d;
            hit_type = 1;
        }
    }

    if (dir_y < -1e-6F) {
        const float d = -pos_y / dir_y;
        if (d < min_dist) {
            min_dist = d;
            hit_type = 1;
        }
    } else if (dir_y > 1e-6F) {
        const float d = (static_cast<float>(cfg.height) - pos_y) / dir_y;
        if (d < min_dist) {
            min_dist = d;
            hit_type = 1;
        }
    }

    for (const ObstacleState& obstacle : obstacles) {
        const float offset_x = obstacle.pos_x - pos_x;
        const float offset_y = obstacle.pos_y - pos_y;
        const float t_ca = dot2(offset_x, offset_y, dir_x, dir_y);
        if (t_ca < 0.0F) {
            continue;
        }
        const float d2 = dot2(offset_x, offset_y, offset_x, offset_y) - t_ca * t_ca;
        const float radius_sq = obstacle.radius * obstacle.radius;
        if (d2 > radius_sq) {
            continue;
        }
        const float thc = std::sqrt(std::max(0.0F, radius_sq - d2));
        const float t0 = t_ca - thc;
        if (0.0F < t0 && t0 < min_dist) {
            min_dist = t0;
            hit_type = 2;
        }
    }

    return {min_dist, hit_type};
}

float min_clearance_norm(
    const EntityState& entity,
    const EnvConfig& env_cfg,
    const ObsConfig& obs_cfg,
    const std::vector<ObstacleState>& obstacles
) {
    const int ray_count = std::max(1, obs_cfg.ray_count);
    const float sensor_range = std::max(1.0F, obs_cfg.sensor_range);
    float min_distance = sensor_range;
    for (int idx = 0; idx < ray_count; ++idx) {
        const float angle = 2.0F * kPi * static_cast<float>(idx) / static_cast<float>(ray_count);
        const float distance = cast_ray_distance(
            entity.pos_x,
            entity.pos_y,
            std::cos(angle),
            std::sin(angle),
            env_cfg,
            obstacles,
            sensor_range
        );
        min_distance = std::min(min_distance, distance);
    }
    return min_distance / sensor_range;
}

void write_token(float* out, int token_index, const std::array<float, 8>& values) {
    const std::size_t offset = static_cast<std::size_t>(token_index) * 8;
    for (std::size_t idx = 0; idx < values.size(); ++idx) {
        out[offset + idx] = values[idx];
    }
}

void build_observation_for_role(
    float* out,
    const EntityState& self_entity,
    const EntityState& opponent,
    float last_accel_x,
    float last_accel_y,
    bool is_wolf,
    int step_count,
    const EnvConfig& env_cfg,
    const ObsConfig& obs_cfg,
    const std::vector<ObstacleState>& obstacles
) {
    const float catch_radius = env_cfg.wolf_radius + env_cfg.sheep_radius;
    const float agent_speed_norm = obs_cfg.global_max_agent_speed;
    const float relative_speed_norm = obs_cfg.global_max_relative_speed;
    const float near_range = obs_cfg.near_range;
    const float sensor_range = obs_cfg.sensor_range;
    const float role_sign = is_wolf ? 1.0F : -1.0F;
    const float self_speed = norm2(self_entity.vel_x, self_entity.vel_y);

    write_token(
        out,
        0,
        {
            kSelfToken,
            clip_unit(safe_norm(self_entity.vel_x, agent_speed_norm)),
            clip_unit(safe_norm(self_entity.vel_y, agent_speed_norm)),
            clip_unit(safe_norm(self_speed, agent_speed_norm)),
            clip_unit(safe_norm(self_entity.radius, catch_radius)),
            clip_unit(last_accel_x),
            clip_unit(last_accel_y),
            role_sign,
        }
    );

    const float rel_x = opponent.pos_x - self_entity.pos_x;
    const float rel_y = opponent.pos_y - self_entity.pos_y;
    const float rel_vel_x = opponent.vel_x - self_entity.vel_x;
    const float rel_vel_y = opponent.vel_y - self_entity.vel_y;
    const float dist = norm2(rel_x, rel_y);
    const float direction_x = dist > 1e-8F ? rel_x / dist : 0.0F;
    const float direction_y = dist > 1e-8F ? rel_y / dist : 0.0F;
    const float catch_gap = std::max(0.0F, dist - catch_radius);
    const float closing_speed = -dot2(rel_vel_x, rel_vel_y, direction_x, direction_y);

    write_token(
        out,
        1,
        {
            kOpponentToken,
            clip_unit(safe_norm(rel_x, near_range)),
            clip_unit(safe_norm(rel_y, near_range)),
            clamp_float(safe_norm(dist, near_range), 0.0F, 1.0F),
            clamp_float(safe_norm(catch_gap, near_range), 0.0F, 1.0F),
            clip_unit(safe_norm(rel_vel_x, relative_speed_norm)),
            clip_unit(safe_norm(rel_vel_y, relative_speed_norm)),
            clip_unit(safe_norm(closing_speed, relative_speed_norm)),
        }
    );

    const float elapsed = static_cast<float>(step_count);
    const float limit = static_cast<float>(env_cfg.max_episode_steps);
    const float reference_steps = obs_cfg.reference_episode_steps;
    const float remaining = std::max(0.0F, limit - elapsed);
    write_token(
        out,
        2,
        {
            kTimeToken,
            clamp_float(safe_norm(elapsed, reference_steps), 0.0F, 2.0F),
            clamp_float(safe_norm(remaining, reference_steps), 0.0F, 2.0F),
            clamp_float(safe_norm(limit, reference_steps), 0.0F, 2.0F),
            clamp_float(safe_norm(elapsed, limit), 0.0F, 1.0F),
            clamp_float(safe_norm(remaining, limit), 0.0F, 1.0F),
            0.0F,
            0.0F,
        }
    );

    int token_index = 3;
    for (int idx = 0; idx < obs_cfg.ray_count; ++idx) {
        const float angle = 2.0F * kPi * static_cast<float>(idx) / static_cast<float>(obs_cfg.ray_count);
        const auto ray = cast_ray(
            self_entity.pos_x,
            self_entity.pos_y,
            std::cos(angle),
            std::sin(angle),
            env_cfg,
            obstacles,
            sensor_range
        );
        const float distance_norm = clamp_float(safe_norm(ray.first, sensor_range), 0.0F, 1.0F);
        const float hit_boundary = ray.second == 1 ? 1.0F : 0.0F;
        const float hit_obstacle = ray.second == 2 ? 1.0F : 0.0F;
        write_token(
            out,
            token_index++,
            {
                kRayToken,
                std::cos(angle),
                std::sin(angle),
                distance_norm,
                std::max(hit_boundary, hit_obstacle),
                hit_boundary,
                hit_obstacle,
                0.0F,
            }
        );
    }

    const int sectors = std::max(1, obs_cfg.fov_sector_count);
    const int samples = std::max(1, obs_cfg.fov_samples_per_sector);
    const float sector_width = 2.0F * kPi / static_cast<float>(sectors);
    for (int sector_idx = 0; sector_idx < sectors; ++sector_idx) {
        const float center = 2.0F * kPi * static_cast<float>(sector_idx) / static_cast<float>(sectors);
        float nearest = sensor_range;
        int hit_any_count = 0;
        int boundary_count = 0;
        int obstacle_count = 0;
        for (int sample_idx = 0; sample_idx < samples; ++sample_idx) {
            const float alpha = samples == 1 ? -0.5F : -0.5F + static_cast<float>(sample_idx) / static_cast<float>(samples - 1);
            const float angle = center + alpha * sector_width;
            const auto ray = cast_ray(
                self_entity.pos_x,
                self_entity.pos_y,
                std::cos(angle),
                std::sin(angle),
                env_cfg,
                obstacles,
                sensor_range
            );
            nearest = std::min(nearest, ray.first);
            if (ray.second != 0) {
                hit_any_count += 1;
            }
            if (ray.second == 1) {
                boundary_count += 1;
            }
            if (ray.second == 2) {
                obstacle_count += 1;
            }
        }
        const float sample_count = static_cast<float>(samples);
        write_token(
            out,
            token_index++,
            {
                kFovToken,
                std::cos(center),
                std::sin(center),
                clamp_float(safe_norm(nearest, sensor_range), 0.0F, 1.0F),
                static_cast<float>(hit_any_count) / sample_count,
                static_cast<float>(boundary_count) / sample_count,
                static_cast<float>(obstacle_count) / sample_count,
                0.0F,
            }
        );
    }
}

float near_catch_potential(float distance, float catch_radius, float near_range, float power) {
    if (near_range <= 1e-8F) {
        return 0.0F;
    }
    const float gap = std::max(0.0F, distance - catch_radius);
    const float closeness = clamp_float(1.0F - gap / near_range, 0.0F, 1.0F);
    return std::pow(closeness, std::max(1.0F, power));
}

float wall_stick_potential(float clearance, float penalty_range, float power) {
    if (penalty_range <= 1e-8F) {
        return 0.0F;
    }
    const float closeness = clamp_float(1.0F - clearance / penalty_range, 0.0F, 1.0F);
    return std::pow(closeness, std::max(1.0F, power));
}

std::array<float, 2> compute_rewards(
    float prev_norm_dist,
    float next_norm_dist,
    float prev_raw_dist,
    float next_raw_dist,
    float catch_radius,
    float prev_sheep_clearance,
    float next_sheep_clearance,
    float next_wolf_wall_clearance,
    float next_sheep_wall_clearance,
    bool caught,
    bool timeout,
    bool wolf_crashed,
    bool sheep_crashed,
    float wolf_crash_speed,
    float sheep_crash_speed,
    const RewardConfig& cfg
) {
    float wolf_reward = cfg.wolf_alive_penalty;
    float sheep_reward = cfg.sheep_alive_reward;

    wolf_reward += cfg.wolf_distance_coef * (prev_norm_dist - next_norm_dist);
    if (catch_radius > 0.0F) {
        const float prev_near = near_catch_potential(
            prev_raw_dist,
            catch_radius,
            cfg.wolf_near_distance_range,
            cfg.wolf_near_distance_power
        );
        const float next_near = near_catch_potential(
            next_raw_dist,
            catch_radius,
            cfg.wolf_near_distance_range,
            cfg.wolf_near_distance_power
        );
        wolf_reward += cfg.wolf_near_distance_coef * (next_near - prev_near);
    }

    sheep_reward += cfg.sheep_distance_coef * (next_norm_dist - prev_norm_dist);
    if (catch_radius > 0.0F) {
        const float prev_danger = near_catch_potential(
            prev_raw_dist,
            catch_radius,
            cfg.sheep_near_danger_range,
            cfg.sheep_near_danger_power
        );
        const float next_danger = near_catch_potential(
            next_raw_dist,
            catch_radius,
            cfg.sheep_near_danger_range,
            cfg.sheep_near_danger_power
        );
        sheep_reward += cfg.sheep_near_danger_coef * (prev_danger - next_danger);
    }
    sheep_reward += cfg.sheep_clearance_coef * (next_sheep_clearance - prev_sheep_clearance);

    wolf_reward += cfg.wolf_wall_stick_penalty *
                   wall_stick_potential(next_wolf_wall_clearance, cfg.wall_stick_penalty_range, cfg.wall_stick_penalty_power);
    sheep_reward += cfg.sheep_wall_stick_penalty *
                    wall_stick_potential(next_sheep_wall_clearance, cfg.wall_stick_penalty_range, cfg.wall_stick_penalty_power);

    if (wolf_crashed) {
        wolf_reward += cfg.wolf_crash_penalty * std::max(0.0F, wolf_crash_speed);
    }
    if (sheep_crashed) {
        sheep_reward += cfg.sheep_crash_penalty * std::max(0.0F, sheep_crash_speed);
    }

    if (caught) {
        wolf_reward += cfg.catch_reward;
        sheep_reward += cfg.sheep_die_penalty;
    } else if (timeout) {
        wolf_reward += cfg.wolf_timeout_penalty;
        sheep_reward += cfg.escape_reward;
    }

    return {wolf_reward, sheep_reward};
}

template <typename T>
T read_value(const py::dict& dict, const char* key, T current_value) {
    py::str py_key(key);
    if (!dict.contains(py_key) || dict[py_key].is_none()) {
        return current_value;
    }
    return dict[py_key].cast<T>();
}

void reject_unknown_keys(
    const py::dict& dict,
    const std::unordered_set<std::string>& allowed_keys,
    const char* config_name
) {
    for (const auto& item : dict) {
        std::string key;
        try {
            key = item.first.cast<std::string>();
        } catch (const py::cast_error&) {
            throw py::value_error(std::string(config_name) + " keys must be strings");
        }
        if (allowed_keys.find(key) == allowed_keys.end()) {
            throw py::value_error(std::string("Unknown ") + config_name + " key: " + key);
        }
    }
}

EnvConfig parse_env_config(const py::dict& dict) {
    static const std::unordered_set<std::string> allowed = {
        "width",
        "height",
        "max_episode_steps",
        "seed",
        "wolf_max_accel",
        "sheep_max_accel",
        "wolf_max_speed",
        "sheep_max_speed",
        "wolf_radius",
        "sheep_radius",
        "natural_speed_decay",
        "collision_bounce",
        "obstacle_count",
        "obstacle_radius_min",
        "obstacle_radius_max",
        "min_spawn_distance",
        "spawn_margin",
        "wolf_spawn",
        "sheep_spawn",
        "manual_obstacles",
    };
    reject_unknown_keys(dict, allowed, "EnvConfig");

    EnvConfig cfg;
    cfg.width = read_value(dict, "width", cfg.width);
    cfg.height = read_value(dict, "height", cfg.height);
    cfg.max_episode_steps = read_value(dict, "max_episode_steps", cfg.max_episode_steps);
    cfg.seed = read_value(dict, "seed", cfg.seed);
    cfg.wolf_max_accel = read_value(dict, "wolf_max_accel", cfg.wolf_max_accel);
    cfg.sheep_max_accel = read_value(dict, "sheep_max_accel", cfg.sheep_max_accel);
    cfg.wolf_max_speed = read_value(dict, "wolf_max_speed", cfg.wolf_max_speed);
    cfg.sheep_max_speed = read_value(dict, "sheep_max_speed", cfg.sheep_max_speed);
    cfg.wolf_radius = read_value(dict, "wolf_radius", cfg.wolf_radius);
    cfg.sheep_radius = read_value(dict, "sheep_radius", cfg.sheep_radius);
    cfg.natural_speed_decay = read_value(dict, "natural_speed_decay", cfg.natural_speed_decay);
    cfg.collision_bounce = read_value(dict, "collision_bounce", cfg.collision_bounce);
    cfg.obstacle_count = read_value(dict, "obstacle_count", cfg.obstacle_count);
    cfg.obstacle_radius_min = read_value(dict, "obstacle_radius_min", cfg.obstacle_radius_min);
    cfg.obstacle_radius_max = read_value(dict, "obstacle_radius_max", cfg.obstacle_radius_max);
    cfg.min_spawn_distance = read_value(dict, "min_spawn_distance", cfg.min_spawn_distance);
    cfg.spawn_margin = read_value(dict, "spawn_margin", cfg.spawn_margin);
    if (dict.contains(py::str("wolf_spawn")) && !dict[py::str("wolf_spawn")].is_none()) {
        cfg.wolf_spawn = parse_point_handle(dict[py::str("wolf_spawn")], "wolf_spawn");
    }
    if (dict.contains(py::str("sheep_spawn")) && !dict[py::str("sheep_spawn")].is_none()) {
        cfg.sheep_spawn = parse_point_handle(dict[py::str("sheep_spawn")], "sheep_spawn");
    }
    if (dict.contains(py::str("manual_obstacles")) && !dict[py::str("manual_obstacles")].is_none()) {
        py::sequence obstacle_seq = py::reinterpret_borrow<py::sequence>(dict[py::str("manual_obstacles")]);
        std::vector<ObstacleConfig> obstacles;
        obstacles.reserve(static_cast<std::size_t>(py::len(obstacle_seq)));
        for (py::ssize_t idx = 0; idx < py::len(obstacle_seq); ++idx) {
            obstacles.push_back(parse_obstacle_handle(obstacle_seq[idx], "manual_obstacles"));
        }
        cfg.manual_obstacles = obstacles;
        cfg.obstacle_count = static_cast<int>(obstacles.size());
    }

    if (cfg.width <= 0 || cfg.height <= 0) {
        throw py::value_error("EnvConfig width and height must be positive");
    }
    if (cfg.max_episode_steps <= 0) {
        throw py::value_error("EnvConfig max_episode_steps must be positive");
    }
    if (cfg.wolf_radius <= 0.0F || cfg.sheep_radius <= 0.0F) {
        throw py::value_error("EnvConfig radii must be positive");
    }
    if (cfg.collision_bounce < 0.0F || cfg.collision_bounce > 1.0F) {
        throw py::value_error("EnvConfig collision_bounce must be between 0 and 1");
    }
    if (cfg.obstacle_count < 0) {
        throw py::value_error("EnvConfig obstacle_count must be non-negative");
    }
    return cfg;
}

ObsConfig parse_obs_config(const py::dict& dict) {
    static const std::unordered_set<std::string> allowed = {
        "ray_count",
        "fov_sector_count",
        "fov_samples_per_sector",
        "sensor_range",
        "near_range",
        "reference_episode_steps",
        "global_max_agent_speed",
        "global_max_relative_speed",
        "token_feature_dim",
        "token_count",
    };
    reject_unknown_keys(dict, allowed, "ObsConfig");

    ObsConfig cfg;
    cfg.ray_count = std::max(1, read_value(dict, "ray_count", cfg.ray_count));
    cfg.fov_sector_count = std::max(1, read_value(dict, "fov_sector_count", cfg.fov_sector_count));
    cfg.fov_samples_per_sector = std::max(1, read_value(dict, "fov_samples_per_sector", cfg.fov_samples_per_sector));
    cfg.sensor_range = read_value(dict, "sensor_range", cfg.sensor_range);
    cfg.near_range = read_value(dict, "near_range", cfg.near_range);
    cfg.reference_episode_steps = read_value(dict, "reference_episode_steps", cfg.reference_episode_steps);
    cfg.global_max_agent_speed = read_value(dict, "global_max_agent_speed", cfg.global_max_agent_speed);
    cfg.global_max_relative_speed = read_value(dict, "global_max_relative_speed", cfg.global_max_relative_speed);
    cfg.token_feature_dim = 8;
    cfg.token_count = 3 + cfg.ray_count + cfg.fov_sector_count;

    if (cfg.sensor_range <= 0.0F || cfg.near_range <= 0.0F) {
        throw py::value_error("ObsConfig ranges must be positive");
    }
    if (cfg.reference_episode_steps <= 0.0F) {
        throw py::value_error("ObsConfig reference_episode_steps must be positive");
    }
    return cfg;
}

RewardConfig parse_reward_config(const py::dict& dict) {
    static const std::unordered_set<std::string> allowed = {
        "catch_reward",
        "sheep_die_penalty",
        "escape_reward",
        "wolf_timeout_penalty",
        "wolf_alive_penalty",
        "sheep_alive_reward",
        "wolf_crash_penalty",
        "sheep_crash_penalty",
        "wolf_distance_coef",
        "wolf_near_distance_coef",
        "wolf_near_distance_range",
        "wolf_near_distance_power",
        "sheep_distance_coef",
        "sheep_near_danger_coef",
        "sheep_near_danger_range",
        "sheep_near_danger_power",
        "sheep_clearance_coef",
        "wolf_wall_stick_penalty",
        "sheep_wall_stick_penalty",
        "wall_stick_penalty_range",
        "wall_stick_penalty_power",
    };
    reject_unknown_keys(dict, allowed, "RewardConfig");

    RewardConfig cfg;
    cfg.catch_reward = read_value(dict, "catch_reward", cfg.catch_reward);
    cfg.sheep_die_penalty = read_value(dict, "sheep_die_penalty", cfg.sheep_die_penalty);
    cfg.escape_reward = read_value(dict, "escape_reward", cfg.escape_reward);
    cfg.wolf_timeout_penalty = read_value(dict, "wolf_timeout_penalty", cfg.wolf_timeout_penalty);
    cfg.wolf_alive_penalty = read_value(dict, "wolf_alive_penalty", cfg.wolf_alive_penalty);
    cfg.sheep_alive_reward = read_value(dict, "sheep_alive_reward", cfg.sheep_alive_reward);
    cfg.wolf_crash_penalty = read_value(dict, "wolf_crash_penalty", cfg.wolf_crash_penalty);
    cfg.sheep_crash_penalty = read_value(dict, "sheep_crash_penalty", cfg.sheep_crash_penalty);
    cfg.wolf_distance_coef = read_value(dict, "wolf_distance_coef", cfg.wolf_distance_coef);
    cfg.wolf_near_distance_coef = read_value(dict, "wolf_near_distance_coef", cfg.wolf_near_distance_coef);
    cfg.wolf_near_distance_range = read_value(dict, "wolf_near_distance_range", cfg.wolf_near_distance_range);
    cfg.wolf_near_distance_power = read_value(dict, "wolf_near_distance_power", cfg.wolf_near_distance_power);
    cfg.sheep_distance_coef = read_value(dict, "sheep_distance_coef", cfg.sheep_distance_coef);
    cfg.sheep_near_danger_coef = read_value(dict, "sheep_near_danger_coef", cfg.sheep_near_danger_coef);
    cfg.sheep_near_danger_range = read_value(dict, "sheep_near_danger_range", cfg.sheep_near_danger_range);
    cfg.sheep_near_danger_power = read_value(dict, "sheep_near_danger_power", cfg.sheep_near_danger_power);
    cfg.sheep_clearance_coef = read_value(dict, "sheep_clearance_coef", cfg.sheep_clearance_coef);
    cfg.wolf_wall_stick_penalty = read_value(dict, "wolf_wall_stick_penalty", cfg.wolf_wall_stick_penalty);
    cfg.sheep_wall_stick_penalty = read_value(dict, "sheep_wall_stick_penalty", cfg.sheep_wall_stick_penalty);
    cfg.wall_stick_penalty_range = read_value(dict, "wall_stick_penalty_range", cfg.wall_stick_penalty_range);
    cfg.wall_stick_penalty_power = read_value(dict, "wall_stick_penalty_power", cfg.wall_stick_penalty_power);

    if (cfg.wall_stick_penalty_range <= 0.0F) {
        throw py::value_error("RewardConfig wall_stick_penalty_range must be positive");
    }
    return cfg;
}

py::dict env_config_to_dict(const EnvConfig& cfg) {
    py::dict result;
    result["width"] = cfg.width;
    result["height"] = cfg.height;
    result["max_episode_steps"] = cfg.max_episode_steps;
    result["seed"] = cfg.seed;
    result["wolf_max_accel"] = cfg.wolf_max_accel;
    result["sheep_max_accel"] = cfg.sheep_max_accel;
    result["wolf_max_speed"] = cfg.wolf_max_speed;
    result["sheep_max_speed"] = cfg.sheep_max_speed;
    result["wolf_radius"] = cfg.wolf_radius;
    result["sheep_radius"] = cfg.sheep_radius;
    result["natural_speed_decay"] = cfg.natural_speed_decay;
    result["collision_bounce"] = cfg.collision_bounce;
    result["obstacle_count"] = cfg.obstacle_count;
    result["obstacle_radius_min"] = cfg.obstacle_radius_min;
    result["obstacle_radius_max"] = cfg.obstacle_radius_max;
    result["min_spawn_distance"] = cfg.min_spawn_distance;
    result["spawn_margin"] = cfg.spawn_margin;
    result["wolf_spawn"] = py::none();
    result["sheep_spawn"] = py::none();
    result["manual_obstacles"] = py::none();
    return result;
}

py::dict obs_config_to_dict(const ObsConfig& cfg) {
    py::dict result;
    result["ray_count"] = cfg.ray_count;
    result["fov_sector_count"] = cfg.fov_sector_count;
    result["fov_samples_per_sector"] = cfg.fov_samples_per_sector;
    result["sensor_range"] = cfg.sensor_range;
    result["near_range"] = cfg.near_range;
    result["reference_episode_steps"] = cfg.reference_episode_steps;
    result["global_max_agent_speed"] = cfg.global_max_agent_speed;
    result["global_max_relative_speed"] = cfg.global_max_relative_speed;
    result["token_feature_dim"] = cfg.token_feature_dim;
    result["token_count"] = cfg.token_count;
    return result;
}

py::dict reward_config_to_dict(const RewardConfig& cfg) {
    py::dict result;
    result["catch_reward"] = cfg.catch_reward;
    result["sheep_die_penalty"] = cfg.sheep_die_penalty;
    result["escape_reward"] = cfg.escape_reward;
    result["wolf_timeout_penalty"] = cfg.wolf_timeout_penalty;
    result["wolf_alive_penalty"] = cfg.wolf_alive_penalty;
    result["sheep_alive_reward"] = cfg.sheep_alive_reward;
    result["wolf_crash_penalty"] = cfg.wolf_crash_penalty;
    result["sheep_crash_penalty"] = cfg.sheep_crash_penalty;
    result["wolf_distance_coef"] = cfg.wolf_distance_coef;
    result["wolf_near_distance_coef"] = cfg.wolf_near_distance_coef;
    result["wolf_near_distance_range"] = cfg.wolf_near_distance_range;
    result["wolf_near_distance_power"] = cfg.wolf_near_distance_power;
    result["sheep_distance_coef"] = cfg.sheep_distance_coef;
    result["sheep_near_danger_coef"] = cfg.sheep_near_danger_coef;
    result["sheep_near_danger_range"] = cfg.sheep_near_danger_range;
    result["sheep_near_danger_power"] = cfg.sheep_near_danger_power;
    result["sheep_clearance_coef"] = cfg.sheep_clearance_coef;
    result["wolf_wall_stick_penalty"] = cfg.wolf_wall_stick_penalty;
    result["sheep_wall_stick_penalty"] = cfg.sheep_wall_stick_penalty;
    result["wall_stick_penalty_range"] = cfg.wall_stick_penalty_range;
    result["wall_stick_penalty_power"] = cfg.wall_stick_penalty_power;
    return result;
}

void step_one_env(
    int env_index,
    const float* action_ptr,
    EnvConfig& env_config,
    ObsConfig& obs_config,
    RewardConfig& reward_config,
    std::uint64_t seed,
    bool auto_reset,
    std::vector<std::uint64_t>& reset_counts,
    std::vector<std::int32_t>& step_counts,
    std::vector<std::uint8_t>& terminal_locked,
    std::vector<float>& running_wolf_returns,
    std::vector<float>& running_sheep_returns,
    std::vector<std::uint8_t>& running_wolf_crashed,
    std::vector<std::uint8_t>& running_sheep_crashed,
    std::vector<float>& running_wolf_crash_speed,
    std::vector<float>& running_sheep_crash_speed,
    std::vector<float>& wolf_last_accel_x,
    std::vector<float>& wolf_last_accel_y,
    std::vector<float>& sheep_last_accel_x,
    std::vector<float>& sheep_last_accel_y,
    std::vector<EntityState>& wolves,
    std::vector<EntityState>& sheep,
    std::vector<std::vector<ObstacleState>>& obstacles,
    std::vector<float>& obs,
    std::vector<float>& rewards,
    std::vector<std::uint8_t>& terminated,
    std::vector<std::uint8_t>& truncated,
    std::vector<std::int32_t>& result_code,
    std::vector<std::uint8_t>& caught,
    std::vector<std::uint8_t>& timeout,
    std::vector<std::uint8_t>& done,
    std::vector<std::int32_t>& stats_step_count,
    std::vector<float>& distance,
    std::vector<float>& wolf_wall_clearance,
    std::vector<float>& sheep_wall_clearance,
    std::vector<std::uint8_t>& wolf_crashed,
    std::vector<std::uint8_t>& sheep_crashed,
    std::vector<float>& wolf_crash_speed,
    std::vector<float>& sheep_crash_speed,
    std::vector<float>& episode_wolf_return,
    std::vector<float>& episode_sheep_return,
    std::vector<std::int32_t>& episode_length,
    std::vector<std::uint8_t>& episode_wolf_crashed,
    std::vector<std::uint8_t>& episode_sheep_crashed,
    std::vector<float>& episode_wolf_crash_speed,
    std::vector<float>& episode_sheep_crash_speed
) {
    EntityState& wolf = wolves[env_index];
    EntityState& sheep_entity = sheep[env_index];
    const float prev_wolf_x = wolf.pos_x;
    const float prev_wolf_y = wolf.pos_y;
    const float prev_sheep_x = sheep_entity.pos_x;
    const float prev_sheep_y = sheep_entity.pos_y;
    const float prev_distance = norm2(prev_sheep_x - prev_wolf_x, prev_sheep_y - prev_wolf_y);
    const float prev_sheep_clearance = min_clearance_norm(sheep_entity, env_config, obs_config, obstacles[env_index]);

    const float* env_actions = action_ptr + static_cast<std::size_t>(env_index) * kRoleCount * kActionDim;
    const auto wolf_accel = action_to_accel(env_actions, env_config.wolf_max_accel);
    const auto sheep_accel = action_to_accel(env_actions + kActionDim, env_config.sheep_max_accel);
    wolf_last_accel_x[env_index] = wolf_accel[0] / std::max(1e-6F, env_config.wolf_max_accel);
    wolf_last_accel_y[env_index] = wolf_accel[1] / std::max(1e-6F, env_config.wolf_max_accel);
    sheep_last_accel_x[env_index] = sheep_accel[0] / std::max(1e-6F, env_config.sheep_max_accel);
    sheep_last_accel_y[env_index] = sheep_accel[1] / std::max(1e-6F, env_config.sheep_max_accel);

    auto wolf_move = move_entity(wolf, wolf_accel[0], wolf_accel[1], env_config);
    auto sheep_move = move_entity(sheep_entity, sheep_accel[0], sheep_accel[1], env_config);
    bool wolf_crashed_now = wolf_move.first;
    bool sheep_crashed_now = sheep_move.first;
    float wolf_crash_speed_now = wolf_move.second;
    float sheep_crash_speed_now = sheep_move.second;

    step_counts[env_index] += 1;

    for (const ObstacleState& obstacle : obstacles[env_index]) {
        auto wolf_obstacle = resolve_circle_collision(wolf, obstacle, env_config);
        auto sheep_obstacle = resolve_circle_collision(sheep_entity, obstacle, env_config);
        wolf_crashed_now = wolf_obstacle.first || wolf_crashed_now;
        sheep_crashed_now = sheep_obstacle.first || sheep_crashed_now;
        wolf_crash_speed_now += wolf_obstacle.second;
        sheep_crash_speed_now += sheep_obstacle.second;
    }

    const bool is_caught = entities_collide(wolf, sheep_entity) ||
                           swept_entities_collide(prev_wolf_x, prev_wolf_y, wolf, prev_sheep_x, prev_sheep_y, sheep_entity);
    const bool is_timeout = step_counts[env_index] >= env_config.max_episode_steps;
    const bool is_done = is_caught || is_timeout;
    const float current_distance = norm2(sheep_entity.pos_x - wolf.pos_x, sheep_entity.pos_y - wolf.pos_y);
    const float next_sheep_clearance = min_clearance_norm(sheep_entity, env_config, obs_config, obstacles[env_index]);
    const float next_wolf_wall_clearance = wall_clearance(wolf, env_config);
    const float next_sheep_wall_clearance = wall_clearance(sheep_entity, env_config);
    const float diagonal = norm2(static_cast<float>(env_config.width), static_cast<float>(env_config.height));
    const std::array<float, 2> step_rewards = compute_rewards(
        prev_distance / diagonal,
        current_distance / diagonal,
        prev_distance,
        current_distance,
        env_config.wolf_radius + env_config.sheep_radius,
        prev_sheep_clearance,
        next_sheep_clearance,
        next_wolf_wall_clearance,
        next_sheep_wall_clearance,
        is_caught,
        is_timeout,
        wolf_crashed_now,
        sheep_crashed_now,
        wolf_crash_speed_now,
        sheep_crash_speed_now,
        reward_config
    );
    rewards[static_cast<std::size_t>(env_index) * kRoleCount] = step_rewards[0];
    rewards[static_cast<std::size_t>(env_index) * kRoleCount + 1] = step_rewards[1];
    running_wolf_returns[env_index] += step_rewards[0];
    running_sheep_returns[env_index] += step_rewards[1];

    if (wolf_crashed_now) {
        running_wolf_crashed[env_index] = 1;
    }
    if (sheep_crashed_now) {
        running_sheep_crashed[env_index] = 1;
    }
    running_wolf_crash_speed[env_index] += wolf_crash_speed_now;
    running_sheep_crash_speed[env_index] += sheep_crash_speed_now;

    terminated[env_index] = static_cast<std::uint8_t>(is_caught);
    timeout[env_index] = static_cast<std::uint8_t>(is_timeout);
    caught[env_index] = static_cast<std::uint8_t>(is_caught);
    truncated[env_index] = static_cast<std::uint8_t>(is_timeout);
    done[env_index] = static_cast<std::uint8_t>(is_done);
    stats_step_count[env_index] = step_counts[env_index];
    distance[env_index] = current_distance;
    wolf_wall_clearance[env_index] = next_wolf_wall_clearance;
    sheep_wall_clearance[env_index] = next_sheep_wall_clearance;
    wolf_crashed[env_index] = static_cast<std::uint8_t>(wolf_crashed_now);
    sheep_crashed[env_index] = static_cast<std::uint8_t>(sheep_crashed_now);
    wolf_crash_speed[env_index] = wolf_crash_speed_now;
    sheep_crash_speed[env_index] = sheep_crash_speed_now;

    if (is_caught) {
        result_code[env_index] = kResultCaught;
    } else if (is_timeout) {
        result_code[env_index] = kResultTimeout;
    } else if (wolf_crashed_now && sheep_crashed_now) {
        result_code[env_index] = kResultBothCrashed;
    } else if (wolf_crashed_now) {
        result_code[env_index] = kResultWolfCrashed;
    } else if (sheep_crashed_now) {
        result_code[env_index] = kResultSheepCrashed;
    } else {
        result_code[env_index] = kResultRunning;
    }

    if (is_done) {
        episode_wolf_return[env_index] = running_wolf_returns[env_index];
        episode_sheep_return[env_index] = running_sheep_returns[env_index];
        episode_length[env_index] = step_counts[env_index];
        episode_wolf_crashed[env_index] = running_wolf_crashed[env_index];
        episode_sheep_crashed[env_index] = running_sheep_crashed[env_index];
        episode_wolf_crash_speed[env_index] = running_wolf_crash_speed[env_index];
        episode_sheep_crash_speed[env_index] = running_sheep_crash_speed[env_index];

        if (auto_reset) {
            step_counts[env_index] = 0;
            terminal_locked[env_index] = 0;
            running_wolf_returns[env_index] = 0.0F;
            running_sheep_returns[env_index] = 0.0F;
            running_wolf_crashed[env_index] = 0;
            running_sheep_crashed[env_index] = 0;
            running_wolf_crash_speed[env_index] = 0.0F;
            running_sheep_crash_speed[env_index] = 0.0F;
            wolf_last_accel_x[env_index] = 0.0F;
            wolf_last_accel_y[env_index] = 0.0F;
            sheep_last_accel_x[env_index] = 0.0F;
            sheep_last_accel_y[env_index] = 0.0F;

            const std::uint64_t reset_count = reset_counts[env_index];
            std::mt19937_64 rng(episode_seed(seed, env_index, reset_count));
            const std::vector<ObstacleConfig> manual_obstacles = env_config.manual_obstacles.value_or(std::vector<ObstacleConfig>{});
            validate_manual_obstacles(manual_obstacles, env_config);

            auto sample_spawn = [&](float radius) -> PointConfig {
                return {
                    uniform_float(rng, env_config.spawn_margin, static_cast<float>(env_config.width) - env_config.spawn_margin),
                    uniform_float(rng, env_config.spawn_margin, static_cast<float>(env_config.height) - env_config.spawn_margin),
                };
            };

            PointConfig wolf_point;
            PointConfig sheep_point;
            bool found_spawn = false;
            for (int attempt = 0; attempt < 10000; ++attempt) {
                wolf_point = env_config.wolf_spawn.value_or(sample_spawn(env_config.wolf_radius));
                sheep_point = env_config.sheep_spawn.value_or(sample_spawn(env_config.sheep_radius));
                if (!point_clear_of_obstacles(wolf_point.x, wolf_point.y, env_config.wolf_radius, manual_obstacles)) {
                    continue;
                }
                if (!point_clear_of_obstacles(sheep_point.x, sheep_point.y, env_config.sheep_radius, manual_obstacles)) {
                    continue;
                }
                if (distance_to_point(wolf_point.x, wolf_point.y, sheep_point.x, sheep_point.y) >= env_config.min_spawn_distance) {
                    found_spawn = true;
                    break;
                }
            }
            if (!found_spawn) {
                throw std::runtime_error("Failed to sample non-overlapping wolf/sheep positions");
            }

            wolf.pos_x = wolf_point.x;
            wolf.pos_y = wolf_point.y;
            wolf.vel_x = 0.0F;
            wolf.vel_y = 0.0F;
            wolf.radius = env_config.wolf_radius;
            wolf.max_speed = env_config.wolf_max_speed;

            sheep_entity.pos_x = sheep_point.x;
            sheep_entity.pos_y = sheep_point.y;
            sheep_entity.vel_x = 0.0F;
            sheep_entity.vel_y = 0.0F;
            sheep_entity.radius = env_config.sheep_radius;
            sheep_entity.max_speed = env_config.sheep_max_speed;

            obstacles[env_index].clear();
            if (env_config.manual_obstacles.has_value()) {
                for (const ObstacleConfig& obstacle : manual_obstacles) {
                    obstacles[env_index].push_back({obstacle.x, obstacle.y, obstacle.radius});
                }
            } else {
                for (int obstacle_idx = 0; obstacle_idx < env_config.obstacle_count; ++obstacle_idx) {
                    for (int attempt = 0; attempt < 10000; ++attempt) {
                        const float radius = uniform_float(rng, env_config.obstacle_radius_min, env_config.obstacle_radius_max);
                        ObstacleState candidate{
                            uniform_float(rng, radius, static_cast<float>(env_config.width) - radius),
                            uniform_float(rng, radius, static_cast<float>(env_config.height) - radius),
                            radius,
                        };
                        if (distance_to_point(candidate.pos_x, candidate.pos_y, wolf.pos_x, wolf.pos_y) <= radius + wolf.radius + 20.0F) {
                            continue;
                        }
                        if (
                            distance_to_point(candidate.pos_x, candidate.pos_y, sheep_entity.pos_x, sheep_entity.pos_y) <=
                            radius + sheep_entity.radius + 20.0F
                        ) {
                            continue;
                        }
                        bool overlaps_other = false;
                        for (const ObstacleState& obstacle : obstacles[env_index]) {
                            if (
                                distance_to_point(candidate.pos_x, candidate.pos_y, obstacle.pos_x, obstacle.pos_y) <=
                                radius + obstacle.radius + 8.0F
                            ) {
                                overlaps_other = true;
                                break;
                            }
                        }
                        if (overlaps_other) {
                            continue;
                        }
                        obstacles[env_index].push_back(candidate);
                        break;
                    }
                }
            }
            reset_counts[env_index] = reset_count + 1ULL;
        } else {
            terminal_locked[env_index] = 1;
        }
    }

    const std::size_t env_offset = static_cast<std::size_t>(env_index) * kRoleCount *
                                   static_cast<std::size_t>(obs_config.token_count) *
                                   static_cast<std::size_t>(obs_config.token_feature_dim);
    const std::size_t role_stride = static_cast<std::size_t>(obs_config.token_count) *
                                    static_cast<std::size_t>(obs_config.token_feature_dim);
    build_observation_for_role(
        obs.data() + env_offset,
        wolf,
        sheep_entity,
        wolf_last_accel_x[env_index],
        wolf_last_accel_y[env_index],
        true,
        step_counts[env_index],
        env_config,
        obs_config,
        obstacles[env_index]
    );
    build_observation_for_role(
        obs.data() + env_offset + role_stride,
        sheep_entity,
        wolf,
        sheep_last_accel_x[env_index],
        sheep_last_accel_y[env_index],
        false,
        step_counts[env_index],
        env_config,
        obs_config,
        obstacles[env_index]
    );
}

}  // namespace

BatchedWolfSheepEnv::BatchedWolfSheepEnv(
    int num_envs,
    py::dict env_config,
    py::dict obs_config,
    py::dict reward_config,
    std::uint64_t seed,
    bool auto_reset,
    int thread_count
)
    : num_envs_(num_envs),
      env_config_(parse_env_config(env_config)),
      obs_config_(parse_obs_config(obs_config)),
      reward_config_(parse_reward_config(reward_config)),
      seed_(seed),
      auto_reset_(auto_reset),
      thread_count_(thread_count) {
    if (num_envs_ <= 0) {
        throw py::value_error("num_envs must be positive");
    }
    if (thread_count_ <= 0) {
        throw py::value_error("thread_count must be positive");
    }
    resize_buffers();
    clear_step_outputs();
}

py::array BatchedWolfSheepEnv::reset(std::optional<std::uint64_t> seed) {
    if (seed.has_value()) {
        seed_ = *seed;
        std::fill(reset_counts_.begin(), reset_counts_.end(), 0ULL);
    }
    for (int env_index = 0; env_index < num_envs_; ++env_index) {
        reset_env(env_index);
    }
    clear_step_outputs();
    for (int env_index = 0; env_index < num_envs_; ++env_index) {
        const std::size_t env_offset = static_cast<std::size_t>(env_index) * kRoleCount *
                                       static_cast<std::size_t>(obs_config_.token_count) *
                                       static_cast<std::size_t>(obs_config_.token_feature_dim);
        const std::size_t role_stride = static_cast<std::size_t>(obs_config_.token_count) *
                                        static_cast<std::size_t>(obs_config_.token_feature_dim);
        build_observation_for_role(
            obs_.data() + env_offset,
            wolves_[env_index],
            sheep_[env_index],
            wolf_last_accel_x_[env_index],
            wolf_last_accel_y_[env_index],
            true,
            step_counts_[env_index],
            env_config_,
            obs_config_,
            obstacles_[env_index]
        );
        build_observation_for_role(
            obs_.data() + env_offset + role_stride,
            sheep_[env_index],
            wolves_[env_index],
            sheep_last_accel_x_[env_index],
            sheep_last_accel_y_[env_index],
            false,
            step_counts_[env_index],
            env_config_,
            obs_config_,
            obstacles_[env_index]
        );
    }
    has_reset_ = true;
    return obs_array();
}

py::tuple BatchedWolfSheepEnv::step(py::array_t<float, py::array::c_style | py::array::forcecast> actions) {
    if (!has_reset_) {
        throw std::runtime_error("BatchedWolfSheepEnv.step() called before reset()");
    }
    const py::buffer_info info = actions.request();
    validate_action_shape(info);
    if (!auto_reset_ && std::any_of(terminal_locked_.begin(), terminal_locked_.end(), [](std::uint8_t value) {
            return value != 0;
        })) {
        throw std::runtime_error("step() called after a terminal transition with auto_reset=False; call reset() first");
    }

    {
        py::gil_scoped_release release;
        clear_step_outputs();
        std::fill(rewards_.begin(), rewards_.end(), 0.0F);
        const auto* action_ptr = static_cast<const float*>(info.ptr);

        const int worker_count = std::min(thread_count_, num_envs_);
        if (worker_count > 1) {
            std::vector<std::thread> workers;
            std::vector<std::exception_ptr> errors(static_cast<std::size_t>(worker_count));
            workers.reserve(static_cast<std::size_t>(worker_count));
            for (int worker_idx = 0; worker_idx < worker_count; ++worker_idx) {
                const int start = worker_idx * num_envs_ / worker_count;
                const int end = (worker_idx + 1) * num_envs_ / worker_count;
                workers.emplace_back([&, worker_idx, start, end]() {
                    try {
                        for (int env_index = start; env_index < end; ++env_index) {
                            step_one_env(
                                env_index,
                                action_ptr,
                                env_config_,
                                obs_config_,
                                reward_config_,
                                seed_,
                                auto_reset_,
                                reset_counts_,
                                step_counts_,
                                terminal_locked_,
                                running_wolf_returns_,
                                running_sheep_returns_,
                                running_wolf_crashed_,
                                running_sheep_crashed_,
                                running_wolf_crash_speed_,
                                running_sheep_crash_speed_,
                                wolf_last_accel_x_,
                                wolf_last_accel_y_,
                                sheep_last_accel_x_,
                                sheep_last_accel_y_,
                                wolves_,
                                sheep_,
                                obstacles_,
                                obs_,
                                rewards_,
                                terminated_,
                                truncated_,
                                result_code_,
                                caught_,
                                timeout_,
                                done_,
                                stats_step_count_,
                                distance_,
                                wolf_wall_clearance_,
                                sheep_wall_clearance_,
                                wolf_crashed_,
                                sheep_crashed_,
                                wolf_crash_speed_,
                                sheep_crash_speed_,
                                episode_wolf_return_,
                                episode_sheep_return_,
                                episode_length_,
                                episode_wolf_crashed_,
                                episode_sheep_crashed_,
                                episode_wolf_crash_speed_,
                                episode_sheep_crash_speed_
                            );
                        }
                    } catch (...) {
                        errors[static_cast<std::size_t>(worker_idx)] = std::current_exception();
                    }
                });
            }
            for (std::thread& worker : workers) {
                worker.join();
            }
            for (const std::exception_ptr& error : errors) {
                if (error) {
                    std::rethrow_exception(error);
                }
            }
        }

        if (worker_count <= 1) {
            for (int env_index = 0; env_index < num_envs_; ++env_index) {
            EntityState& wolf = wolves_[env_index];
            EntityState& sheep_entity = sheep_[env_index];
            const float prev_wolf_x = wolf.pos_x;
            const float prev_wolf_y = wolf.pos_y;
            const float prev_sheep_x = sheep_entity.pos_x;
            const float prev_sheep_y = sheep_entity.pos_y;
            const float prev_distance = norm2(prev_sheep_x - prev_wolf_x, prev_sheep_y - prev_wolf_y);
            const float prev_sheep_clearance = min_clearance_norm(
                sheep_entity,
                env_config_,
                obs_config_,
                obstacles_[env_index]
            );

            const float* env_actions = action_ptr + static_cast<std::size_t>(env_index) * kRoleCount * kActionDim;
            const auto wolf_accel = action_to_accel(env_actions, env_config_.wolf_max_accel);
            const auto sheep_accel = action_to_accel(env_actions + kActionDim, env_config_.sheep_max_accel);
            wolf_last_accel_x_[env_index] = wolf_accel[0] / std::max(1e-6F, env_config_.wolf_max_accel);
            wolf_last_accel_y_[env_index] = wolf_accel[1] / std::max(1e-6F, env_config_.wolf_max_accel);
            sheep_last_accel_x_[env_index] = sheep_accel[0] / std::max(1e-6F, env_config_.sheep_max_accel);
            sheep_last_accel_y_[env_index] = sheep_accel[1] / std::max(1e-6F, env_config_.sheep_max_accel);

            auto wolf_move = move_entity(wolf, wolf_accel[0], wolf_accel[1], env_config_);
            auto sheep_move = move_entity(sheep_entity, sheep_accel[0], sheep_accel[1], env_config_);
            bool wolf_crashed_now = wolf_move.first;
            bool sheep_crashed_now = sheep_move.first;
            float wolf_crash_speed_now = wolf_move.second;
            float sheep_crash_speed_now = sheep_move.second;

            step_counts_[env_index] += 1;

            for (const ObstacleState& obstacle : obstacles_[env_index]) {
                auto wolf_obstacle = resolve_circle_collision(wolf, obstacle, env_config_);
                auto sheep_obstacle = resolve_circle_collision(sheep_entity, obstacle, env_config_);
                wolf_crashed_now = wolf_obstacle.first || wolf_crashed_now;
                sheep_crashed_now = sheep_obstacle.first || sheep_crashed_now;
                wolf_crash_speed_now += wolf_obstacle.second;
                sheep_crash_speed_now += sheep_obstacle.second;
            }

            const bool is_caught = entities_collide(wolf, sheep_entity) ||
                                   swept_entities_collide(
                                       prev_wolf_x,
                                       prev_wolf_y,
                                       wolf,
                                       prev_sheep_x,
                                       prev_sheep_y,
                                       sheep_entity
                                   );

            const bool is_timeout = step_counts_[env_index] >= env_config_.max_episode_steps;
            const bool is_done = is_caught || is_timeout;
            const float current_distance = norm2(sheep_entity.pos_x - wolf.pos_x, sheep_entity.pos_y - wolf.pos_y);
            const float next_sheep_clearance = min_clearance_norm(
                sheep_entity,
                env_config_,
                obs_config_,
                obstacles_[env_index]
            );
            const float next_wolf_wall_clearance = wall_clearance(wolf, env_config_);
            const float next_sheep_wall_clearance = wall_clearance(sheep_entity, env_config_);
            const float diagonal = norm2(static_cast<float>(env_config_.width), static_cast<float>(env_config_.height));
            const std::array<float, 2> step_rewards = compute_rewards(
                prev_distance / diagonal,
                current_distance / diagonal,
                prev_distance,
                current_distance,
                env_config_.wolf_radius + env_config_.sheep_radius,
                prev_sheep_clearance,
                next_sheep_clearance,
                next_wolf_wall_clearance,
                next_sheep_wall_clearance,
                is_caught,
                is_timeout,
                wolf_crashed_now,
                sheep_crashed_now,
                wolf_crash_speed_now,
                sheep_crash_speed_now,
                reward_config_
            );
            rewards_[static_cast<std::size_t>(env_index) * kRoleCount] = step_rewards[0];
            rewards_[static_cast<std::size_t>(env_index) * kRoleCount + 1] = step_rewards[1];
            running_wolf_returns_[env_index] += step_rewards[0];
            running_sheep_returns_[env_index] += step_rewards[1];

            if (wolf_crashed_now) {
                running_wolf_crashed_[env_index] = 1;
            }
            if (sheep_crashed_now) {
                running_sheep_crashed_[env_index] = 1;
            }
            running_wolf_crash_speed_[env_index] += wolf_crash_speed_now;
            running_sheep_crash_speed_[env_index] += sheep_crash_speed_now;

            terminated_[env_index] = static_cast<std::uint8_t>(is_caught);
            timeout_[env_index] = static_cast<std::uint8_t>(is_timeout);
            caught_[env_index] = static_cast<std::uint8_t>(is_caught);
            truncated_[env_index] = static_cast<std::uint8_t>(is_timeout);
            done_[env_index] = static_cast<std::uint8_t>(is_done);
            stats_step_count_[env_index] = step_counts_[env_index];
            distance_[env_index] = current_distance;
            wolf_wall_clearance_[env_index] = next_wolf_wall_clearance;
            sheep_wall_clearance_[env_index] = next_sheep_wall_clearance;
            wolf_crashed_[env_index] = static_cast<std::uint8_t>(wolf_crashed_now);
            sheep_crashed_[env_index] = static_cast<std::uint8_t>(sheep_crashed_now);
            wolf_crash_speed_[env_index] = wolf_crash_speed_now;
            sheep_crash_speed_[env_index] = sheep_crash_speed_now;

            if (is_caught) {
                result_code_[env_index] = kResultCaught;
            } else if (is_timeout) {
                result_code_[env_index] = kResultTimeout;
            } else if (wolf_crashed_now && sheep_crashed_now) {
                result_code_[env_index] = kResultBothCrashed;
            } else if (wolf_crashed_now) {
                result_code_[env_index] = kResultWolfCrashed;
            } else if (sheep_crashed_now) {
                result_code_[env_index] = kResultSheepCrashed;
            } else {
                result_code_[env_index] = kResultRunning;
            }

            if (is_done) {
                episode_wolf_return_[env_index] = running_wolf_returns_[env_index];
                episode_sheep_return_[env_index] = running_sheep_returns_[env_index];
                episode_length_[env_index] = step_counts_[env_index];
                episode_wolf_crashed_[env_index] = running_wolf_crashed_[env_index];
                episode_sheep_crashed_[env_index] = running_sheep_crashed_[env_index];
                episode_wolf_crash_speed_[env_index] = running_wolf_crash_speed_[env_index];
                episode_sheep_crash_speed_[env_index] = running_sheep_crash_speed_[env_index];

                if (auto_reset_) {
                    reset_env(env_index);
                } else {
                    terminal_locked_[env_index] = 1;
                }
            }

            const std::size_t env_offset = static_cast<std::size_t>(env_index) * kRoleCount *
                                           static_cast<std::size_t>(obs_config_.token_count) *
                                           static_cast<std::size_t>(obs_config_.token_feature_dim);
            const std::size_t role_stride = static_cast<std::size_t>(obs_config_.token_count) *
                                            static_cast<std::size_t>(obs_config_.token_feature_dim);
            build_observation_for_role(
                obs_.data() + env_offset,
                wolves_[env_index],
                sheep_[env_index],
                wolf_last_accel_x_[env_index],
                wolf_last_accel_y_[env_index],
                true,
                step_counts_[env_index],
                env_config_,
                obs_config_,
                obstacles_[env_index]
            );
            build_observation_for_role(
                obs_.data() + env_offset + role_stride,
                sheep_[env_index],
                wolves_[env_index],
                sheep_last_accel_x_[env_index],
                sheep_last_accel_y_[env_index],
                false,
                step_counts_[env_index],
                env_config_,
                obs_config_,
                obstacles_[env_index]
            );
        }
        }
    }

    return py::make_tuple(obs_array(), rewards_array(), bool_array(terminated_), bool_array(truncated_), stats());
}

py::dict BatchedWolfSheepEnv::stats() {
    py::dict result;
    result["result_code"] = int_array(result_code_);
    result["caught"] = bool_array(caught_);
    result["timeout"] = bool_array(timeout_);
    result["done"] = bool_array(done_);
    result["step_count"] = int_array(stats_step_count_);
    result["distance"] = float_array(distance_);
    result["wolf_wall_clearance"] = float_array(wolf_wall_clearance_);
    result["sheep_wall_clearance"] = float_array(sheep_wall_clearance_);
    result["wolf_crashed"] = bool_array(wolf_crashed_);
    result["sheep_crashed"] = bool_array(sheep_crashed_);
    result["wolf_crash_speed"] = float_array(wolf_crash_speed_);
    result["sheep_crash_speed"] = float_array(sheep_crash_speed_);
    result["episode_wolf_return"] = float_array(episode_wolf_return_);
    result["episode_sheep_return"] = float_array(episode_sheep_return_);
    result["episode_length"] = int_array(episode_length_);
    result["episode_wolf_crashed"] = bool_array(episode_wolf_crashed_);
    result["episode_sheep_crashed"] = bool_array(episode_sheep_crashed_);
    result["episode_wolf_crash_speed"] = float_array(episode_wolf_crash_speed_);
    result["episode_sheep_crash_speed"] = float_array(episode_sheep_crash_speed_);
    return result;
}

py::dict BatchedWolfSheepEnv::render_state(int env_index) const {
    validate_env_index(env_index);
    const EntityState& wolf = wolves_[env_index];
    const EntityState& sheep_entity = sheep_[env_index];
    py::dict result;
    result["env_index"] = env_index;
    result["step_count"] = step_counts_[env_index];
    result["backend"] = "cpp";

    auto entity_dict = [](const EntityState& entity, const char* name) {
        py::dict item;
        item["pos"] = py::make_tuple(entity.pos_x, entity.pos_y);
        item["vel"] = py::make_tuple(entity.vel_x, entity.vel_y);
        item["radius"] = entity.radius;
        item["max_speed"] = entity.max_speed;
        item["name"] = name;
        return item;
    };

    result["wolf"] = entity_dict(wolf, "wolf");
    result["sheep"] = entity_dict(sheep_entity, "sheep");

    py::list obstacle_list;
    for (const ObstacleState& obstacle : obstacles_[env_index]) {
        py::dict item;
        item["pos"] = py::make_tuple(obstacle.pos_x, obstacle.pos_y);
        item["radius"] = obstacle.radius;
        obstacle_list.append(item);
    }
    result["obstacles"] = obstacle_list;

    auto rays_for_entity = [&](const EntityState& entity) {
        py::dict ray_info;
        py::list distances;
        py::list hit_types;
        const int ray_count = std::max(1, obs_config_.ray_count);
        const float sensor_range = std::max(1.0F, obs_config_.sensor_range);
        for (int idx = 0; idx < ray_count; ++idx) {
            const float angle = 2.0F * kPi * static_cast<float>(idx) / static_cast<float>(ray_count);
            const auto ray = cast_ray(
                entity.pos_x,
                entity.pos_y,
                std::cos(angle),
                std::sin(angle),
                env_config_,
                obstacles_[env_index],
                sensor_range
            );
            distances.append(ray.first);
            hit_types.append(ray.second);
        }
        ray_info["distances"] = distances;
        ray_info["hit_types"] = hit_types;
        return ray_info;
    };

    py::dict rays;
    rays["wolf"] = rays_for_entity(wolf);
    rays["sheep"] = rays_for_entity(sheep_entity);
    result["rays"] = rays;
    return result;
}

py::dict BatchedWolfSheepEnv::config() const {
    py::dict result;
    result["num_envs"] = num_envs_;
    result["seed"] = seed_;
    result["auto_reset"] = auto_reset_;
    result["thread_count"] = thread_count_;
    result["env_config"] = env_config_to_dict(env_config_);
    result["obs_config"] = obs_config_to_dict(obs_config_);
    result["reward_config"] = reward_config_to_dict(reward_config_);
    return result;
}

void BatchedWolfSheepEnv::set_state(int env_index, py::dict state) {
    validate_env_index(env_index);
    const auto wolf_pos = state_vector(state, "wolf_pos");
    const auto wolf_vel = state_vector(state, "wolf_vel");
    const auto sheep_pos = state_vector(state, "sheep_pos");
    const auto sheep_vel = state_vector(state, "sheep_vel");

    EntityState& wolf = wolves_[env_index];
    EntityState& sheep_entity = sheep_[env_index];
    wolf.pos_x = wolf_pos[0];
    wolf.pos_y = wolf_pos[1];
    wolf.vel_x = wolf_vel[0];
    wolf.vel_y = wolf_vel[1];
    wolf.radius = env_config_.wolf_radius;
    wolf.max_speed = env_config_.wolf_max_speed;

    sheep_entity.pos_x = sheep_pos[0];
    sheep_entity.pos_y = sheep_pos[1];
    sheep_entity.vel_x = sheep_vel[0];
    sheep_entity.vel_y = sheep_vel[1];
    sheep_entity.radius = env_config_.sheep_radius;
    sheep_entity.max_speed = env_config_.sheep_max_speed;

    py::str step_key("step_count");
    step_counts_[env_index] = state.contains(step_key) && !state[step_key].is_none() ? state[step_key].cast<int>() : 0;
    terminal_locked_[env_index] = 0;
    running_wolf_returns_[env_index] = 0.0F;
    running_sheep_returns_[env_index] = 0.0F;
    running_wolf_crashed_[env_index] = 0;
    running_sheep_crashed_[env_index] = 0;
    running_wolf_crash_speed_[env_index] = 0.0F;
    running_sheep_crash_speed_[env_index] = 0.0F;
    wolf_last_accel_x_[env_index] = 0.0F;
    wolf_last_accel_y_[env_index] = 0.0F;
    sheep_last_accel_x_[env_index] = 0.0F;
    sheep_last_accel_y_[env_index] = 0.0F;

    obstacles_[env_index].clear();
    py::str obstacles_key("obstacles");
    if (state.contains(obstacles_key) && !state[obstacles_key].is_none()) {
        py::sequence obstacle_seq = py::reinterpret_borrow<py::sequence>(state[obstacles_key]);
        obstacles_[env_index].reserve(static_cast<std::size_t>(py::len(obstacle_seq)));
        for (py::handle raw_obstacle : obstacle_seq) {
            py::dict obstacle = py::reinterpret_borrow<py::dict>(raw_obstacle);
            ObstacleState parsed;
            parsed.pos_x = obstacle[py::str("x")].cast<float>();
            parsed.pos_y = obstacle[py::str("y")].cast<float>();
            parsed.radius = obstacle[py::str("radius")].cast<float>();
            if (parsed.radius <= 0.0F) {
                throw py::value_error("obstacle radius must be positive");
            }
            obstacles_[env_index].push_back(parsed);
        }
    }
    has_reset_ = true;
}

py::dict BatchedWolfSheepEnv::get_state(int env_index) const {
    validate_env_index(env_index);
    const EntityState& wolf = wolves_[env_index];
    const EntityState& sheep_entity = sheep_[env_index];
    py::dict result;
    result["wolf_pos"] = py::make_tuple(wolf.pos_x, wolf.pos_y);
    result["wolf_vel"] = py::make_tuple(wolf.vel_x, wolf.vel_y);
    result["sheep_pos"] = py::make_tuple(sheep_entity.pos_x, sheep_entity.pos_y);
    result["sheep_vel"] = py::make_tuple(sheep_entity.vel_x, sheep_entity.vel_y);
    result["step_count"] = step_counts_[env_index];

    py::list obstacle_list;
    for (const ObstacleState& obstacle : obstacles_[env_index]) {
        py::dict item;
        item["x"] = obstacle.pos_x;
        item["y"] = obstacle.pos_y;
        item["radius"] = obstacle.radius;
        obstacle_list.append(item);
    }
    result["obstacles"] = obstacle_list;
    return result;
}

py::array BatchedWolfSheepEnv::obs_array() {
    py::object owner = py::cast(this);
    const auto token_count = static_cast<py::ssize_t>(obs_config_.token_count);
    const auto feature_dim = static_cast<py::ssize_t>(obs_config_.token_feature_dim);
    return py::array_t<float>(
        {static_cast<py::ssize_t>(num_envs_), static_cast<py::ssize_t>(kRoleCount), token_count, feature_dim},
        {
            static_cast<py::ssize_t>(kRoleCount * obs_config_.token_count * obs_config_.token_feature_dim * sizeof(float)),
            static_cast<py::ssize_t>(obs_config_.token_count * obs_config_.token_feature_dim * sizeof(float)),
            static_cast<py::ssize_t>(obs_config_.token_feature_dim * sizeof(float)),
            static_cast<py::ssize_t>(sizeof(float)),
        },
        obs_.data(),
        owner
    );
}

py::array BatchedWolfSheepEnv::rewards_array() {
    py::object owner = py::cast(this);
    return py::array_t<float>(
        {static_cast<py::ssize_t>(num_envs_), static_cast<py::ssize_t>(kRoleCount)},
        {static_cast<py::ssize_t>(kRoleCount * sizeof(float)), static_cast<py::ssize_t>(sizeof(float))},
        rewards_.data(),
        owner
    );
}

py::array BatchedWolfSheepEnv::bool_array(std::vector<std::uint8_t>& buffer) {
    static_assert(sizeof(bool) == 1, "NumPy bool views require one-byte bool storage");
    py::object owner = py::cast(this);
    return py::array(
        py::dtype::of<bool>(),
        {static_cast<py::ssize_t>(num_envs_)},
        {static_cast<py::ssize_t>(sizeof(bool))},
        buffer.data(),
        owner
    );
}

py::array BatchedWolfSheepEnv::int_array(std::vector<std::int32_t>& buffer) {
    py::object owner = py::cast(this);
    return py::array_t<std::int32_t>(
        {static_cast<py::ssize_t>(num_envs_)},
        {static_cast<py::ssize_t>(sizeof(std::int32_t))},
        buffer.data(),
        owner
    );
}

py::array BatchedWolfSheepEnv::float_array(std::vector<float>& buffer) {
    py::object owner = py::cast(this);
    return py::array_t<float>(
        {static_cast<py::ssize_t>(num_envs_)},
        {static_cast<py::ssize_t>(sizeof(float))},
        buffer.data(),
        owner
    );
}

void BatchedWolfSheepEnv::clear_step_outputs() {
    std::fill(rewards_.begin(), rewards_.end(), 0.0F);
    std::fill(terminated_.begin(), terminated_.end(), 0);
    std::fill(truncated_.begin(), truncated_.end(), 0);
    std::fill(result_code_.begin(), result_code_.end(), kResultRunning);
    std::fill(caught_.begin(), caught_.end(), 0);
    std::fill(timeout_.begin(), timeout_.end(), 0);
    std::fill(done_.begin(), done_.end(), 0);
    std::fill(stats_step_count_.begin(), stats_step_count_.end(), 0);
    std::fill(distance_.begin(), distance_.end(), 0.0F);
    std::fill(wolf_wall_clearance_.begin(), wolf_wall_clearance_.end(), 0.0F);
    std::fill(sheep_wall_clearance_.begin(), sheep_wall_clearance_.end(), 0.0F);
    std::fill(wolf_crashed_.begin(), wolf_crashed_.end(), 0);
    std::fill(sheep_crashed_.begin(), sheep_crashed_.end(), 0);
    std::fill(wolf_crash_speed_.begin(), wolf_crash_speed_.end(), 0.0F);
    std::fill(sheep_crash_speed_.begin(), sheep_crash_speed_.end(), 0.0F);
    std::fill(episode_wolf_return_.begin(), episode_wolf_return_.end(), 0.0F);
    std::fill(episode_sheep_return_.begin(), episode_sheep_return_.end(), 0.0F);
    std::fill(episode_length_.begin(), episode_length_.end(), 0);
    std::fill(episode_wolf_crashed_.begin(), episode_wolf_crashed_.end(), 0);
    std::fill(episode_sheep_crashed_.begin(), episode_sheep_crashed_.end(), 0);
    std::fill(episode_wolf_crash_speed_.begin(), episode_wolf_crash_speed_.end(), 0.0F);
    std::fill(episode_sheep_crash_speed_.begin(), episode_sheep_crash_speed_.end(), 0.0F);
}

void BatchedWolfSheepEnv::reset_env(int env_index) {
    step_counts_[env_index] = 0;
    terminal_locked_[env_index] = 0;
    running_wolf_returns_[env_index] = 0.0F;
    running_sheep_returns_[env_index] = 0.0F;
    running_wolf_crashed_[env_index] = 0;
    running_sheep_crashed_[env_index] = 0;
    running_wolf_crash_speed_[env_index] = 0.0F;
    running_sheep_crash_speed_[env_index] = 0.0F;
    wolf_last_accel_x_[env_index] = 0.0F;
    wolf_last_accel_y_[env_index] = 0.0F;
    sheep_last_accel_x_[env_index] = 0.0F;
    sheep_last_accel_y_[env_index] = 0.0F;

    const std::uint64_t reset_count = reset_counts_[env_index];
    std::mt19937_64 rng(episode_seed(seed_, env_index, reset_count));
    std::vector<ObstacleConfig> manual_obstacles = env_config_.manual_obstacles.value_or(std::vector<ObstacleConfig>{});
    validate_manual_obstacles(manual_obstacles, env_config_);

    auto sample_spawn = [&](float radius) -> PointConfig {
        return {
            uniform_float(rng, env_config_.spawn_margin, static_cast<float>(env_config_.width) - env_config_.spawn_margin),
            uniform_float(rng, env_config_.spawn_margin, static_cast<float>(env_config_.height) - env_config_.spawn_margin),
        };
    };

    PointConfig wolf_point;
    PointConfig sheep_point;
    if (env_config_.wolf_spawn.has_value()) {
        validate_manual_point(*env_config_.wolf_spawn, "wolf_spawn", env_config_.wolf_radius, env_config_);
    }
    if (env_config_.sheep_spawn.has_value()) {
        validate_manual_point(*env_config_.sheep_spawn, "sheep_spawn", env_config_.sheep_radius, env_config_);
    }
    if (
        env_config_.wolf_spawn.has_value() &&
        !point_clear_of_obstacles(env_config_.wolf_spawn->x, env_config_.wolf_spawn->y, env_config_.wolf_radius, manual_obstacles)
    ) {
        throw py::value_error("wolf_spawn overlaps a manual obstacle");
    }
    if (
        env_config_.sheep_spawn.has_value() &&
        !point_clear_of_obstacles(env_config_.sheep_spawn->x, env_config_.sheep_spawn->y, env_config_.sheep_radius, manual_obstacles)
    ) {
        throw py::value_error("sheep_spawn overlaps a manual obstacle");
    }

    bool found_spawn = false;
    for (int attempt = 0; attempt < 10000; ++attempt) {
        wolf_point = env_config_.wolf_spawn.value_or(sample_spawn(env_config_.wolf_radius));
        sheep_point = env_config_.sheep_spawn.value_or(sample_spawn(env_config_.sheep_radius));
        if (!point_clear_of_obstacles(wolf_point.x, wolf_point.y, env_config_.wolf_radius, manual_obstacles)) {
            continue;
        }
        if (!point_clear_of_obstacles(sheep_point.x, sheep_point.y, env_config_.sheep_radius, manual_obstacles)) {
            continue;
        }
        if (distance_to_point(wolf_point.x, wolf_point.y, sheep_point.x, sheep_point.y) >= env_config_.min_spawn_distance) {
            found_spawn = true;
            break;
        }
    }
    if (!found_spawn) {
        throw std::runtime_error("Failed to sample non-overlapping wolf/sheep positions");
    }
    if (
        env_config_.wolf_spawn.has_value() && env_config_.sheep_spawn.has_value() &&
        distance_to_point(wolf_point.x, wolf_point.y, sheep_point.x, sheep_point.y) <=
            env_config_.wolf_radius + env_config_.sheep_radius
    ) {
        throw py::value_error("wolf_spawn and sheep_spawn overlap");
    }

    EntityState& wolf = wolves_[env_index];
    wolf.pos_x = wolf_point.x;
    wolf.pos_y = wolf_point.y;
    wolf.vel_x = 0.0F;
    wolf.vel_y = 0.0F;
    wolf.radius = env_config_.wolf_radius;
    wolf.max_speed = env_config_.wolf_max_speed;

    EntityState& sheep_entity = sheep_[env_index];
    sheep_entity.pos_x = sheep_point.x;
    sheep_entity.pos_y = sheep_point.y;
    sheep_entity.vel_x = 0.0F;
    sheep_entity.vel_y = 0.0F;
    sheep_entity.radius = env_config_.sheep_radius;
    sheep_entity.max_speed = env_config_.sheep_max_speed;

    obstacles_[env_index].clear();
    if (env_config_.manual_obstacles.has_value()) {
        for (const ObstacleConfig& obstacle : manual_obstacles) {
            if (distance_to_point(obstacle.x, obstacle.y, wolf.pos_x, wolf.pos_y) <= obstacle.radius + wolf.radius) {
                throw py::value_error("manual obstacle overlaps wolf_spawn");
            }
            if (distance_to_point(obstacle.x, obstacle.y, sheep_entity.pos_x, sheep_entity.pos_y) <= obstacle.radius + sheep_entity.radius) {
                throw py::value_error("manual obstacle overlaps sheep_spawn");
            }
            obstacles_[env_index].push_back({obstacle.x, obstacle.y, obstacle.radius});
        }
        reset_counts_[env_index] = reset_count + 1ULL;
        return;
    }

    for (int obstacle_idx = 0; obstacle_idx < env_config_.obstacle_count; ++obstacle_idx) {
        for (int attempt = 0; attempt < 10000; ++attempt) {
            const float radius = uniform_float(rng, env_config_.obstacle_radius_min, env_config_.obstacle_radius_max);
            ObstacleState candidate{
                uniform_float(rng, radius, static_cast<float>(env_config_.width) - radius),
                uniform_float(rng, radius, static_cast<float>(env_config_.height) - radius),
                radius,
            };
            if (distance_to_point(candidate.pos_x, candidate.pos_y, wolf.pos_x, wolf.pos_y) <= radius + wolf.radius + 20.0F) {
                continue;
            }
            if (distance_to_point(candidate.pos_x, candidate.pos_y, sheep_entity.pos_x, sheep_entity.pos_y) <= radius + sheep_entity.radius + 20.0F) {
                continue;
            }
            bool overlaps_other = false;
            for (const ObstacleState& obstacle : obstacles_[env_index]) {
                if (distance_to_point(candidate.pos_x, candidate.pos_y, obstacle.pos_x, obstacle.pos_y) <= radius + obstacle.radius + 8.0F) {
                    overlaps_other = true;
                    break;
                }
            }
            if (overlaps_other) {
                continue;
            }
            obstacles_[env_index].push_back(candidate);
            break;
        }
    }
    reset_counts_[env_index] = reset_count + 1ULL;
}

void BatchedWolfSheepEnv::resize_buffers() {
    const auto n = static_cast<std::size_t>(num_envs_);
    const auto obs_size = n * kRoleCount * static_cast<std::size_t>(obs_config_.token_count) *
                          static_cast<std::size_t>(obs_config_.token_feature_dim);
    step_counts_.assign(n, 0);
    terminal_locked_.assign(n, 0);
    running_wolf_returns_.assign(n, 0.0F);
    running_sheep_returns_.assign(n, 0.0F);
    running_wolf_crashed_.assign(n, 0);
    running_sheep_crashed_.assign(n, 0);
    running_wolf_crash_speed_.assign(n, 0.0F);
    running_sheep_crash_speed_.assign(n, 0.0F);
    wolf_last_accel_x_.assign(n, 0.0F);
    wolf_last_accel_y_.assign(n, 0.0F);
    sheep_last_accel_x_.assign(n, 0.0F);
    sheep_last_accel_y_.assign(n, 0.0F);
    reset_counts_.assign(n, 0ULL);
    wolves_.assign(n, EntityState{});
    sheep_.assign(n, EntityState{});
    obstacles_.assign(n, std::vector<ObstacleState>{});

    obs_.assign(obs_size, 0.0F);
    rewards_.assign(n * kRoleCount, 0.0F);
    terminated_.assign(n, 0);
    truncated_.assign(n, 0);

    result_code_.assign(n, 0);
    caught_.assign(n, 0);
    timeout_.assign(n, 0);
    done_.assign(n, 0);
    stats_step_count_.assign(n, 0);
    distance_.assign(n, 0.0F);
    wolf_wall_clearance_.assign(n, 0.0F);
    sheep_wall_clearance_.assign(n, 0.0F);
    wolf_crashed_.assign(n, 0);
    sheep_crashed_.assign(n, 0);
    wolf_crash_speed_.assign(n, 0.0F);
    sheep_crash_speed_.assign(n, 0.0F);
    episode_wolf_return_.assign(n, 0.0F);
    episode_sheep_return_.assign(n, 0.0F);
    episode_length_.assign(n, 0);
    episode_wolf_crashed_.assign(n, 0);
    episode_sheep_crashed_.assign(n, 0);
    episode_wolf_crash_speed_.assign(n, 0.0F);
    episode_sheep_crash_speed_.assign(n, 0.0F);
}

void BatchedWolfSheepEnv::validate_action_shape(const py::buffer_info& info) const {
    if (info.ndim != 3) {
        throw py::value_error("actions must have shape [num_envs, 2, 2]");
    }
    if (info.shape[0] != num_envs_ || info.shape[1] != kRoleCount || info.shape[2] != kActionDim) {
        throw py::value_error("actions must have shape [num_envs, 2, 2]");
    }
}

void BatchedWolfSheepEnv::validate_env_index(int env_index) const {
    if (env_index < 0 || env_index >= num_envs_) {
        throw py::value_error("env_index out of range");
    }
}

}  // namespace wvs_core
