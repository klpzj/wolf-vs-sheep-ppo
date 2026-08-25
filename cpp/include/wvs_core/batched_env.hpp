#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "wvs_core/config.hpp"

namespace wvs_core {

struct EntityState {
    float pos_x = 0.0F;
    float pos_y = 0.0F;
    float vel_x = 0.0F;
    float vel_y = 0.0F;
    float radius = 1.0F;
    float max_speed = 0.0F;
};

struct ObstacleState {
    float pos_x = 0.0F;
    float pos_y = 0.0F;
    float radius = 1.0F;
};

class BatchedWolfSheepEnv {
public:
    BatchedWolfSheepEnv(
        int num_envs,
        pybind11::dict env_config,
        pybind11::dict obs_config,
        pybind11::dict reward_config,
        std::uint64_t seed,
        bool auto_reset,
        int thread_count
    );

    pybind11::array reset(std::optional<std::uint64_t> seed = std::nullopt);
    pybind11::tuple step(pybind11::array_t<float, pybind11::array::c_style | pybind11::array::forcecast> actions);
    pybind11::dict stats();
    pybind11::dict render_state(int env_index) const;
    pybind11::dict config() const;
    void set_state(int env_index, pybind11::dict state);
    pybind11::dict get_state(int env_index) const;

private:
    pybind11::array obs_array();
    pybind11::array rewards_array();
    pybind11::array bool_array(std::vector<std::uint8_t>& buffer);
    pybind11::array int_array(std::vector<std::int32_t>& buffer);
    pybind11::array float_array(std::vector<float>& buffer);

    void clear_step_outputs();
    void reset_env(int env_index);
    void resize_buffers();
    void validate_action_shape(const pybind11::buffer_info& info) const;
    void validate_env_index(int env_index) const;

    int num_envs_;
    EnvConfig env_config_;
    ObsConfig obs_config_;
    RewardConfig reward_config_;
    std::uint64_t seed_;
    std::vector<std::uint64_t> reset_counts_;
    bool auto_reset_;
    int thread_count_;
    bool has_reset_ = false;

    std::vector<std::int32_t> step_counts_;
    std::vector<std::uint8_t> terminal_locked_;
    std::vector<float> running_wolf_returns_;
    std::vector<float> running_sheep_returns_;
    std::vector<std::uint8_t> running_wolf_crashed_;
    std::vector<std::uint8_t> running_sheep_crashed_;
    std::vector<float> running_wolf_crash_speed_;
    std::vector<float> running_sheep_crash_speed_;
    std::vector<float> wolf_last_accel_x_;
    std::vector<float> wolf_last_accel_y_;
    std::vector<float> sheep_last_accel_x_;
    std::vector<float> sheep_last_accel_y_;

    std::vector<EntityState> wolves_;
    std::vector<EntityState> sheep_;
    std::vector<std::vector<ObstacleState>> obstacles_;

    std::vector<float> obs_;
    std::vector<float> rewards_;
    std::vector<std::uint8_t> terminated_;
    std::vector<std::uint8_t> truncated_;

    std::vector<std::int32_t> result_code_;
    std::vector<std::uint8_t> caught_;
    std::vector<std::uint8_t> timeout_;
    std::vector<std::uint8_t> done_;
    std::vector<std::int32_t> stats_step_count_;
    std::vector<float> distance_;
    std::vector<float> wolf_wall_clearance_;
    std::vector<float> sheep_wall_clearance_;
    std::vector<std::uint8_t> wolf_crashed_;
    std::vector<std::uint8_t> sheep_crashed_;
    std::vector<float> wolf_crash_speed_;
    std::vector<float> sheep_crash_speed_;
    std::vector<float> episode_wolf_return_;
    std::vector<float> episode_sheep_return_;
    std::vector<std::int32_t> episode_length_;
    std::vector<std::uint8_t> episode_wolf_crashed_;
    std::vector<std::uint8_t> episode_sheep_crashed_;
    std::vector<float> episode_wolf_crash_speed_;
    std::vector<float> episode_sheep_crash_speed_;
};

}  // namespace wvs_core
