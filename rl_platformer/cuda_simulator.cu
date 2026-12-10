#include <cuda_runtime.h>

#include "cuda_world.h"

using namespace platformer;

namespace {

constexpr int Threads = 32;

__device__ World initial_world(const MapConfig& config, const double* starts, uint32_t* random_state,
                               int start_count, int index) {
    if (start_count == 0) {
        return reset_world(config);
    }
    uint32_t bits = random_state[index];
    bits ^= bits << 13;
    bits ^= bits >> 17;
    bits ^= bits << 5;
    random_state[index] = bits;
    return load_world(starts + (bits % start_count) * WorldSize, config);
}

__global__ void reset_kernel(const MapConfig* config, double* worlds, float* observations, float* states,
                             const double* starts, uint32_t* random_state, int start_count, int batch) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch) {
        return;
    }
    const World world = initial_world(*config, starts, random_state, start_count, index);
    const int riders = world_riders(world, *config);
    store_world(worlds + index * WorldSize, world);
    encode_observations(observations + index * Agents * observation_size(*config), world, *config, riders);
    encode_state(states + index * state_size(*config), world, *config, riders);
}

__global__ void step_kernel(const MapConfig* config, double* worlds, const int64_t* actions, float* observations,
                            float* states, float* next_states, float* rewards, bool* terminated, bool* truncated,
                            int32_t* episodes, const double* starts, uint32_t* random_state, int start_count,
                            int batch, bool auto_reset) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch) {
        return;
    }
    double* row = worlds + index * WorldSize;
    World world = load_world(row, *config);
    const int previously_collected = world.collected_coins;
    const double previous_progress = world.camera_progress;
    const double previous_lift_rise = world.max_lift_rise;
    const double previous_approach = world.d1_approach_progress;
    const bool previously_landed = world.d2_landed;
    const bool previously_dismounted = world.team_dismounted;
    const bool ended_before = world.completed || world.failed || world.ticks >= config->max_steps || world.error;
    if (!ended_before) {
        world_step(world, *config, actions + index * Agents);
    }
    const bool terminal = world.completed || world.failed;
    const bool timeout = world.ticks >= config->max_steps && !terminal;
    const int riders = world_riders(world, *config);
    if (!ended_before) {
        world.team_boarded |= population(riders) == Agents;
    }
    const int new_coins = world.collected_coins & ~previously_collected;
    const double progress_reward = config->camera_reward * (world.camera_progress - previous_progress);
    const double lift_reward = config->lift_reward_per_pixel * (world.max_lift_rise - previous_lift_rise);
    const double failure_penalty = config->d1_failure_penalty * int(world.failed);
    const double landing_bonus = config->d2_landing_bonus * int(world.d2_landed && !previously_landed);
    const double dismount_bonus = config->lift_dismount_bonus * int(world.team_dismounted && !previously_dismounted);
    const double approach_reward = config->d1_approach_reward_per_pixel * (world.d1_approach_progress - previous_approach);
    const double team_reward =
        int(world.completed) + progress_reward + lift_reward + landing_bonus + dismount_bonus
        + approach_reward - failure_penalty;
    if (config->personal_coins) {
        for (int player = 0; player < Agents; ++player) {
            const int touches = population(agent_coin_mask(new_coins, *config, player), MaxCoins);
            rewards[index * Agents + player] = ended_before ? 0.0f : float(team_reward + config->coin_reward * touches);
        }
    } else {
        rewards[index] = ended_before ? 0.0f : float(team_reward + config->coin_reward * population(new_coins, MaxCoins));
    }
    terminated[index] = terminal;
    truncated[index] = timeout;
    int32_t* episode = episodes + index * EpisodeSize;
    episode[0] = 0;
    if ((terminal || timeout) && !ended_before) {
        encode_episode(episode, world, *config, timeout);
    }
    const int state_width = state_size(*config);
    encode_state(next_states + index * state_width, world, *config, riders);

    int current_riders = riders;
    if ((terminal || timeout) && auto_reset && !world.error) {
        world = initial_world(*config, starts, random_state, start_count, index);
        current_riders = world_riders(world, *config);
    }
    store_world(row, world);
    encode_observations(observations + index * Agents * observation_size(*config), world, *config, current_riders);
    encode_state(states + index * state_width, world, *config, current_riders);
}

__global__ void gae_kernel(const float* rewards, const float* values, const float* next_values,
                           const bool* terminated, const bool* truncated, float* advantages, float* returns,
                           int ticks, int batch, float gamma, float lambda) {
    const int world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= batch) {
        return;
    }
    float carry = 0.0f;
    for (int t = ticks - 1; t >= 0; --t) {
        const int index = t * batch + world;
        const float continuation = terminated[index] ? 0.0f : gamma * next_values[index];
        const float trace = terminated[index] || truncated[index] ? 0.0f : gamma * lambda * carry;
        carry = (rewards[index] + continuation - values[index]) + trace;
        advantages[index] = carry;
        returns[index] = carry + values[index];
    }
}

}  // namespace

extern "C" size_t platformer_config_size() { return sizeof(MapConfig); }

extern "C" int platformer_reset(const MapConfig* config, double* worlds, float* observations, float* states,
                                const double* starts, uint32_t* random_state, int start_count, int batch,
                                cudaStream_t stream) {
    reset_kernel<<<(batch + Threads - 1) / Threads, Threads, 0, stream>>>(config, worlds, observations, states,
        starts, random_state, start_count, batch);
    return cudaGetLastError();
}

extern "C" int platformer_step(const MapConfig* config, double* worlds, const int64_t* actions, float* observations,
                               float* states, float* next_states, float* rewards, bool* terminated, bool* truncated,
                               int32_t* episodes, const double* starts, uint32_t* random_state, int start_count,
                               int batch, int auto_reset, cudaStream_t stream) {
    step_kernel<<<(batch + Threads - 1) / Threads, Threads, 0, stream>>>(config, worlds, actions, observations, states,
        next_states, rewards, terminated, truncated, episodes, starts, random_state, start_count, batch,
        auto_reset != 0);
    return cudaGetLastError();
}

extern "C" int platformer_gae(const float* rewards, const float* values, const float* next_values,
                              const bool* terminated, const bool* truncated, float* advantages, float* returns,
                              int ticks, int batch, float gamma, float lambda, cudaStream_t stream) {
    gae_kernel<<<(batch + Threads - 1) / Threads, Threads, 0, stream>>>(rewards, values, next_values,
        terminated, truncated, advantages, returns, ticks, batch, gamma, lambda);
    return cudaGetLastError();
}
