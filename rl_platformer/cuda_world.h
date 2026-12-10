#pragma once

#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define WORLD_FN __device__ inline
#else
#define WORLD_FN inline
#endif

namespace platformer {

#ifndef PLATFORMER_AGENTS
#define PLATFORMER_AGENTS 4
#endif
constexpr int Agents = PLATFORMER_AGENTS;
constexpr int MaxAgents = 4;
constexpr int MaxSolids = 20;
constexpr int MaxBodies = Agents + MaxSolids;
constexpr int MaxContacts = Agents * MaxSolids + Agents * (Agents - 1) / 2;
constexpr int MaxCoins = 3;
constexpr int WorldSize = 21 + 6 * Agents;
constexpr int ObservationSize = 20 + 7 * (Agents - 1);
constexpr int StateSize = 4 + 6 * Agents;
constexpr int EpisodeSize = 20;
constexpr int CameraObservationExtra = 16;
constexpr int CameraStateExtra = 3;
constexpr double ContactEpsilon = 1e-8;

WORLD_FN double minimum(double a, double b) { return b < a ? b : a; }
WORLD_FN double maximum(double a, double b) { return b > a ? b : a; }

struct Box {
    double x, y, width, height;

    WORLD_FN double right() const { return x + width; }
    WORLD_FN double bottom() const { return y + height; }
    WORLD_FN double overlap_x(const Box& other) const {
        return minimum(right(), other.right()) - maximum(x, other.x);
    }
    WORLD_FN double overlap_y(const Box& other) const {
        return minimum(bottom(), other.bottom()) - maximum(y, other.y);
    }
    WORLD_FN bool overlaps(const Box& other) const {
        return overlap_x(other) > ContactEpsilon && overlap_y(other) > ContactEpsilon;
    }
};

struct MapConfig {
    Box solids[MaxSolids];
    Box d1, d2, bridge_switch, exit_zone, curb, approach;
    Box coins[MaxCoins];
    double spawn_x[MaxAgents], spawn_y[MaxAgents], respawn_x[MaxAgents];
    double map_width, floor_y, room_height, ceiling_bottom, laser_y, fall_y;
    double width, height, dt, move_speed, jump_speed, gravity, max_fall_speed;
    double lift_speed, lift_start, lift_top, coin_reward, camera_width, camera_reward;
    double camera_team_margin, camera_progress_before_lift, lift_reward_per_pixel, d1_failure_penalty;
    double d2_landing_bonus, lift_dismount_bonus, d1_approach_distance, d1_approach_reward_per_pixel;
    int solid_count, lift_index, max_steps, coin_count, include_supports, personal_coins, include_laser;
};

struct Agent {
    Box box;
    double vx, vy;
    int support;
    bool grounded;
};

struct World {
    Agent agents[Agents];
    double lift_y, camera_left, camera_progress, max_lift_rise, d1_approach_progress;
    int loaded, ticks, best_d1, respawns, collected_coins, max_d2_tower_layers;
    bool bridge, lift_reached, failed, completed, d2_landed, error;
    bool team_boarded, team_dismounted, team_at_d2, tower_before_respawn;
};

struct TeamHorizontalBounds {
    double rear, front;
};

WORLD_FN TeamHorizontalBounds team_horizontal_bounds(const World& world) {
    TeamHorizontalBounds bounds{world.agents[0].box.x, world.agents[0].box.right()};
    for (int index = 1; index < Agents; ++index) {
        const Box& box = world.agents[index].box;
        bounds.rear = minimum(bounds.rear, box.x);
        bounds.front = maximum(bounds.front, box.right());
    }
    return bounds;
}

WORLD_FN Box camera_view(const World& world, const MapConfig& config) {
    if (config.camera_width == 0) {
        return {};
    }
    double bottom = world.agents[0].box.bottom();
    for (int index = 1; index < Agents; ++index) {
        bottom = maximum(bottom, world.agents[index].box.bottom());
    }
    return {world.camera_left, maximum(0.0, bottom - config.room_height), config.camera_width, config.room_height};
}

WORLD_FN int observation_size(const MapConfig& config) {
    return ObservationSize + config.coin_count + (config.camera_width > 0 ? CameraObservationExtra + config.coin_count : 0)
        + (config.include_supports ? Agents : 0) + (config.personal_coins ? Agents * config.coin_count : 0)
        + (config.include_laser ? 2 : 0);
}

WORLD_FN int state_size(const MapConfig& config) {
    return StateSize + config.coin_count + (config.camera_width > 0 ? CameraStateExtra + config.coin_count : 0)
        + (config.personal_coins ? Agents * config.coin_count : 0);
}

WORLD_FN void sort_indices(int* order, const double* positions, int count, bool descending) {
    for (int i = 0; i < count; ++i) {
        int position = i;
        while (position > 0) {
            const double previous = positions[order[position - 1]];
            if (descending ? previous >= positions[i] : previous <= positions[i]) {
                break;
            }
            order[position] = order[position - 1];
            --position;
        }
        order[position] = i;
    }
}

WORLD_FN int terrain_for(const MapConfig& config, const World& world, Box* solids) {
    for (int i = 0; i < config.solid_count; ++i) {
        solids[i] = config.solids[i];
    }
    solids[config.lift_index].y = world.lift_y;
    int count = config.solid_count;
    if (world.bridge) {
        solids[count++] = config.d2;
    }
    return count;
}

WORLD_FN void update_supports(World& world, const Box* solids, int solid_count) {
    double heights[Agents];
    int order[Agents];
    for (int i = 0; i < Agents; ++i) {
        heights[i] = world.agents[i].box.y;
        world.agents[i].grounded = false;
        world.agents[i].support = -1;
    }
    sort_indices(order, heights, Agents, true);
    world.loaded = 0;
    for (int position = 0; position < Agents; ++position) {
        const int index = order[position];
        Agent& agent = world.agents[index];
        const Box box = agent.box;
        bool on_terrain = false;
        if (fabs(agent.vy) <= ContactEpsilon) {
            for (int i = 0; i < solid_count; ++i) {
                const Box& solid = solids[i];
                if (fabs(box.bottom() - solid.y) <= ContactEpsilon && box.overlap_x(solid) > ContactEpsilon) {
                    on_terrain = true;
                    break;
                }
            }
        }
        agent.grounded = on_terrain;
        double best_overlap = 0.0;
        for (int other = 0; other < Agents; ++other) {
            if (other == index) {
                continue;
            }
            const Agent& support = world.agents[other];
            const double overlap = box.overlap_x(support.box);
            if (fabs(box.bottom() - support.box.y) > ContactEpsilon || overlap <= ContactEpsilon ||
                fabs(agent.vy - support.vy) > ContactEpsilon) {
                continue;
            }
            world.loaded |= 1 << other;
            agent.grounded |= support.grounded;
            if (!on_terrain && (agent.support < 0 || overlap > best_overlap ||
                (overlap == best_overlap && support.box.x < world.agents[agent.support].box.x))) {
                best_overlap = overlap;
                agent.support = other;
            }
        }
    }
}

WORLD_FN bool can_jump(const World& world, int index, const Box* solids, int solid_count) {
    const Agent& agent = world.agents[index];
    if (!agent.grounded || (world.loaded & (1 << index))) {
        return false;
    }
    for (int i = 0; i < solid_count; ++i) {
        if (fabs(agent.box.y - solids[i].bottom()) <= ContactEpsilon &&
            agent.box.overlap_x(solids[i]) > ContactEpsilon) {
            return false;
        }
    }
    return true;
}

struct Contact {
    double gap;
    uint8_t first, second;
};

WORLD_FN const Box& body_box(const World& world, const Box* solids, int index) {
    return index < Agents ? world.agents[index].box : solids[index - Agents];
}

WORLD_FN double moving_value(const double* values, int index) {
    return index < Agents ? values[index] : 0.0;
}

// Mirror PhysicsWorld's ordered sweep. Static terrain has zero rate and displacement.
WORLD_FN void sweep(World& world, const Box* solids, int solid_count, double* rates,
                    const int* carriers = nullptr, const int* stacks = nullptr) {
    bool moving = false;
    for (int i = 0; i < Agents; ++i) {
        moving |= rates[i] != 0.0;
    }
    if (!moving) {
        return;
    }
    const bool vertical = carriers == nullptr;
    const int count = Agents + solid_count;
    double starts[MaxBodies], ends[MaxBodies];
    int order[MaxBodies];
    for (int i = 0; i < count; ++i) {
        const Box& box = body_box(world, solids, i);
        starts[i] = vertical ? box.y : box.x;
        ends[i] = vertical ? box.bottom() : box.right();
    }
    sort_indices(order, starts, count, false);

    Contact contacts[MaxContacts];
    int contact_count = 0;
    for (int a = 0; a < count; ++a) {
        const int first = order[a];
        for (int b = a + 1; b < count; ++b) {
            const int second = order[b];
            if (moving_value(rates, first) == 0.0 && moving_value(rates, second) == 0.0) {
                continue;
            }
            const Box& left = body_box(world, solids, first);
            const Box& right = body_box(world, solids, second);
            const double overlap = vertical ? left.overlap_x(right) : left.overlap_y(right);
            if (overlap > ContactEpsilon) {
                contacts[contact_count++] = {starts[second] - ends[first], uint8_t(first), uint8_t(second)};
            }
        }
    }

    double traveled[Agents] = {};
    double remaining = 1.0;
    while (true) {
        double advance = remaining;
        uint8_t hits[MaxContacts];
        int hit_count = 0;
        for (int i = 0; i < contact_count; ++i) {
            const Contact contact = contacts[i];
            const double closing = moving_value(rates, contact.first) - moving_value(rates, contact.second);
            if (closing <= 0.0) {
                continue;
            }
            const double gap = contact.gap + moving_value(traveled, contact.second) - moving_value(traveled, contact.first);
            if (gap > closing * advance + ContactEpsilon) {
                continue;
            }
            const double when = gap <= ContactEpsilon ? 0.0 : minimum(remaining, gap / closing);
            if (when < advance) {
                advance = when;
                hit_count = 0;
            }
            if (when == advance) {
                hits[hit_count++] = uint8_t(i);
            }
        }
        for (int i = 0; i < Agents; ++i) {
            traveled[i] += rates[i] * advance;
        }
        if (!hit_count) {
            break;
        }
        remaining -= advance;
        double constrained[Agents];
        for (int i = 0; i < Agents; ++i) {
            constrained[i] = rates[i];
        }
        for (int i = 0; i < hit_count; ++i) {
            const Contact contact = contacts[hits[i]];
            for (int side = 0; side < 2; ++side) {
                const int mover = side == 0 ? contact.first : contact.second;
                const int obstacle = side == 0 ? contact.second : contact.first;
                const int direction = side == 0 ? 1 : -1;
                if (mover >= Agents || rates[mover] * direction <= 0.0) {
                    continue;
                }
                if (vertical) {
                    const double limit = maximum(0.0, moving_value(rates, obstacle) * direction);
                    constrained[mover] = direction * minimum(constrained[mover] * direction, limit);
                } else {
                    const int carrier = carriers[mover];
                    const bool stops_locally = obstacle >= Agents || carriers[obstacle] == carrier;
                    const int stopped = stacks[stops_locally ? mover : carrier];
                    for (int member = 0; member < Agents; ++member) {
                        if (stopped & (1 << member)) {
                            constrained[member] = 0.0;
                        }
                    }
                }
            }
        }
        for (int i = 0; i < Agents; ++i) {
            rates[i] = constrained[i];
        }
    }
    for (int i = 0; i < Agents; ++i) {
        if (vertical) {
            world.agents[i].box.y += traveled[i];
        } else {
            world.agents[i].box.x += traveled[i];
        }
    }
}

WORLD_FN void move_stacks(World& world, const Box* solids, int solid_count, int* parents, const double* moves) {
    bool moving = false;
    double heights[Agents];
    int order[Agents];
    for (int i = 0; i < Agents; ++i) {
        moving |= moves[i] != 0.0;
        heights[i] = world.agents[i].box.y;
    }
    if (!moving) {
        return;
    }
    sort_indices(order, heights, Agents, false);
    int levels[Agents] = {};
    int max_level = 0;
    for (int i = Agents - 1; i >= 0; --i) {
        const int index = order[i];
        const int parent = parents[index];
        if (parent >= 0) {
            levels[index] = levels[parent] + 1;
            if (levels[index] > max_level) {
                max_level = levels[index];
            }
        }
    }
    for (int level = 0; level <= max_level; ++level) {
        int movers = 0;
        int stacks[Agents], carriers[Agents];
        double rates[Agents] = {};
        for (int i = 0; i < Agents; ++i) {
            if (levels[i] == level && moves[i] != 0.0) {
                movers |= 1 << i;
            }
            stacks[i] = 1 << i;
            carriers[i] = i;
        }
        if (!movers) {
            continue;
        }
        for (int i = 0; i < Agents; ++i) {
            const int index = order[i];
            const int parent = parents[index];
            if (parent >= 0) {
                if (world.agents[index].box.overlap_x(world.agents[parent].box) > ContactEpsilon) {
                    stacks[parent] |= stacks[index];
                } else {
                    parents[index] = -1;
                }
            }
        }
        for (int mover = 0; mover < Agents; ++mover) {
            if (movers & (1 << mover)) {
                for (int member = 0; member < Agents; ++member) {
                    if (stacks[mover] & (1 << member)) {
                        carriers[member] = mover;
                        rates[member] = moves[mover];
                    }
                }
            }
        }
        sweep(world, solids, solid_count, rates, carriers, stacks);
    }
}

WORLD_FN void physics_step(World& world, const MapConfig& config, Box* solids, int count, const int64_t* actions) {
    double moves[Agents], old_x[Agents], vertical[Agents];
    int parents[Agents];
    for (int i = 0; i < Agents; ++i) {
        const Agent& agent = world.agents[i];
        const int64_t action = actions[i];
        const bool jumping = action >= 3 && can_jump(world, i, solids, count);
        const int direction = action == 1 || action == 4 ? -1 : action == 2 || action == 5 ? 1 : 0;
        parents[i] = jumping ? -1 : agent.support;
        old_x[i] = agent.box.x;
        moves[i] = direction * config.move_speed * config.dt;
        vertical[i] = minimum(config.max_fall_speed,
            (jumping ? -config.jump_speed : agent.vy) + config.gravity * config.dt) * config.dt;
    }
    int horizontal_count = count;
    if (config.camera_width > 0) {
        const TeamHorizontalBounds team = team_horizontal_bounds(world);
        const double playable_width = minimum(config.camera_width, config.camera_width - config.camera_team_margin +
            config.width);
        const double centered_left = (team.rear + team.front - playable_width) / 2;
        const double playable_left = maximum(world.camera_left,
            minimum(centered_left, world.camera_left + config.camera_width - playable_width));
        const double left = minimum(playable_left, team.rear);
        const double right = maximum(playable_left + playable_width, team.front);
        solids[horizontal_count++] = {left - 1, 0, 1, config.d1.bottom()};
        solids[horizontal_count++] = {right, 0, 1, config.d1.bottom()};
    }
    move_stacks(world, solids, horizontal_count, parents, moves);
    sweep(world, solids, count, vertical);
    for (int i = 0; i < Agents; ++i) {
        Agent& agent = world.agents[i];
        agent.vx = (agent.box.x - old_x[i]) / config.dt;
        agent.vy = vertical[i] / config.dt;
    }
    update_supports(world, solids, count);
}

WORLD_FN int population(int mask, int width = Agents) {
    int count = 0;
    for (int i = 0; i < width; ++i) {
        count += (mask >> i) & 1;
    }
    return count;
}

WORLD_FN int lift_riders(const World& world, const Box& lift) {
    double heights[Agents];
    int order[Agents];
    for (int i = 0; i < Agents; ++i) {
        heights[i] = world.agents[i].box.y;
    }
    sort_indices(order, heights, Agents, true);
    int riders = 0;
    for (int position = 0; position < Agents; ++position) {
        const int i = order[position];
        const Agent& agent = world.agents[i];
        const bool on_lift = agent.grounded && fabs(agent.box.bottom() - lift.y) <= ContactEpsilon &&
            agent.box.overlap_x(lift) > ContactEpsilon;
        if (on_lift || (agent.support >= 0 && (riders & (1 << agent.support)))) {
            riders |= 1 << i;
        }
    }
    return riders;
}

WORLD_FN void update_lift(World& world, const MapConfig& config, Box* solids, int count) {
    Box& lift = solids[config.lift_index];
    const int riders = lift_riders(world, lift);
    const double target = population(riders) == Agents ? config.lift_top : config.lift_start;
    const double remaining = target - lift.y;
    if (fabs(remaining) <= ContactEpsilon) {
        return;
    }
    const bool upward = remaining < 0.0;
    double distance = minimum(config.lift_speed * config.dt, fabs(remaining));
    for (int mover = 0; mover <= Agents; ++mover) {
        if (mover < Agents && (!upward || !(riders & (1 << mover)))) {
            continue;
        }
        const Box& box = mover == Agents ? lift : world.agents[mover].box;
        for (int index = 0; index < count + Agents; ++index) {
            if (index == config.lift_index + Agents || (index < Agents && (riders & (1 << index)))) {
                continue;
            }
            const Box& obstacle = body_box(world, solids, index);
            const double gap = upward ? box.y - obstacle.bottom() : obstacle.y - box.bottom();
            if (gap >= -ContactEpsilon && box.overlap_x(obstacle) > ContactEpsilon) {
                distance = minimum(distance, maximum(0.0, gap));
            }
        }
    }
    if (distance == 0.0) {
        return;
    }
    lift.y += upward ? -distance : distance;
    world.lift_y = lift.y;
    if (upward) {
        for (int i = 0; i < Agents; ++i) {
            if (riders & (1 << i)) {
                world.agents[i].box.y -= distance;
            }
        }
    } else {
        double rates[Agents];
        for (int i = 0; i < Agents; ++i) {
            rates[i] = (riders & (1 << i)) ? distance : 0.0;
        }
        sweep(world, solids, count, rates);
    }
    update_supports(world, solids, count);
}

WORLD_FN void spatial_order(const World& world, int* order, int mask = (1 << Agents) - 1) {
    int count = 0;
    for (int i = 0; i < Agents; ++i) {
        if (!(mask & (1 << i))) {
            continue;
        }
        const Box& box = world.agents[i].box;
        int position = count++;
        while (position > 0) {
            const Box& previous = world.agents[order[position - 1]].box;
            if (previous.x < box.x || (previous.x == box.x && previous.y <= box.y)) {
                break;
            }
            order[position] = order[position - 1];
            --position;
        }
        order[position] = i;
    }
}

WORLD_FN bool respawn(World& world, const MapConfig& config, const Box* solids, int solid_count, int indices) {
    int order[Agents];
    spatial_order(world, order, indices);
    const double start_y = maximum(config.ceiling_bottom, config.floor_y - Agents * config.height - 16);
    const double max_y = config.floor_y - config.height;
    const int offsets[] = {0, -1, -2, -3, -4, -5, -6, 1, 2, 3, 4, 5, 6};
    for (int column = 0; column < population(indices); ++column) {
        bool found = false;
        for (int row : offsets) {
            const double y = start_y + row * (config.height + 4);
            if (y < config.ceiling_bottom || y > max_y) {
                continue;
            }
            const Box candidate = {config.respawn_x[column], y, config.width, config.height};
            bool occupied = false;
            for (int i = 0; i < Agents + solid_count; ++i) {
                if (i < Agents && (indices & (1 << i))) {
                    continue;
                }
                occupied |= candidate.overlaps(body_box(world, solids, i));
            }
            if (!occupied) {
                world.agents[order[column]] = {candidate, 0.0, 0.0, -1, false};
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

WORLD_FN int exit_count(const World& world, const MapConfig& config) {
    int count = 0;
    for (const Agent& agent : world.agents) {
        count += agent.grounded && fabs(agent.box.bottom() - config.exit_zone.bottom()) <= ContactEpsilon &&
            agent.box.x >= config.exit_zone.x - ContactEpsilon &&
            agent.box.right() <= config.exit_zone.right() + ContactEpsilon;
    }
    return count;
}

WORLD_FN void record_d2_progress(World& world, const MapConfig& config) {
    const int previous_tower = world.max_d2_tower_layers;
    for (const Agent& agent : world.agents) {
        if (!agent.grounded) {
            continue;
        }
        world.d2_landed |= fabs(agent.box.bottom() - config.floor_y) <= ContactEpsilon &&
            agent.box.right() > config.d2.right() + ContactEpsilon;
        if (world.bridge || world.max_d2_tower_layers == Agents) {
            continue;
        }
        const Agent* base = &agent;
        int layers = 1;
        while (base->support >= 0) {
            base = &world.agents[base->support];
            ++layers;
        }
        if (layers > world.max_d2_tower_layers &&
            fabs(base->box.bottom() - config.floor_y) <= ContactEpsilon &&
            base->box.overlap_x(config.approach) > ContactEpsilon) {
            world.max_d2_tower_layers = layers;
        }
    }
    world.tower_before_respawn |= Agents > 1 && previous_tower < Agents && world.max_d2_tower_layers == Agents
        && world.respawns == 0;
}

WORLD_FN void record_team_progress(World& world, const MapConfig& config) {
    if (!world.team_dismounted) {
        const double landing_x = config.solids[config.lift_index].right();
        bool dismounted = true;
        for (const Agent& agent : world.agents) {
            dismounted &= agent.grounded && agent.box.x >= landing_x - ContactEpsilon &&
                (agent.box.bottom() < config.floor_y - ContactEpsilon || agent.box.x >= config.approach.x);
        }
        world.team_dismounted = dismounted;
    }
    if (!world.d2_landed && !world.team_at_d2) {
        bool together = true;
        for (const Agent& agent : world.agents) {
            together &= agent.grounded && agent.box.x >= config.approach.x && agent.box.x < config.d2.right();
        }
        world.team_at_d2 = together;
    }
}

WORLD_FN void world_step(World& world, const MapConfig& config, const int64_t* actions) {
    for (int i = 0; i < Agents; ++i) {
        if (actions[i] < 0 || actions[i] >= 6) {
            world.error = true;
            return;
        }
    }
    Box solids[MaxSolids];
    int count = terrain_for(config, world, solids);
    physics_step(world, config, solids, count, actions);
    ++world.ticks;

    bool filling = false;
    for (const Agent& agent : world.agents) {
        if (agent.box.bottom() >= config.laser_y - ContactEpsilon && agent.box.overlap_x(config.d1) > ContactEpsilon) {
            world.failed = true;
        }
        if (!world.bridge && agent.grounded && fabs(agent.box.bottom() - config.floor_y) <= ContactEpsilon &&
            agent.box.overlap_x(config.bridge_switch) > ContactEpsilon) {
            filling = true;
        }
    }
    if (!world.failed) {
        int indices = 0;
        for (int i = 0; i < Agents; ++i) {
            const Box& box = world.agents[i].box;
            if ((box.y >= config.fall_y && box.overlap_x(config.d2) > ContactEpsilon) ||
                (filling && box.overlaps(config.d2))) {
                indices |= 1 << i;
            }
        }
        if (indices || filling) {
            if (!respawn(world, config, solids, count, indices)) {
                world.error = true;
                return;
            }
            world.respawns += population(indices);
            if (filling) {
                solids[count++] = config.d2;
                world.bridge = true;
            }
            update_supports(world, solids, count);
        }
        update_lift(world, config, solids, count);
        world.lift_reached |= world.lift_y <= config.lift_top + ContactEpsilon;
        if (world.lift_reached) {
            world.max_lift_rise = config.lift_start - config.lift_top;
            record_d2_progress(world, config);
            record_team_progress(world, config);
        } else {
            world.max_lift_rise = maximum(world.max_lift_rise, config.lift_start - world.lift_y);
        }
        if (config.camera_width > 0) {
            const TeamHorizontalBounds team = team_horizontal_bounds(world);
            const double target = (team.rear + team.front - config.camera_width) / 2;
            world.camera_left = maximum(world.camera_left, minimum(target, config.map_width - config.camera_width));
            double progress = world.camera_left;
            if (!world.lift_reached) {
                progress = minimum(progress, config.camera_progress_before_lift);
            }
            world.camera_progress = maximum(world.camera_progress, progress);
        }
        for (int index = 0; index < config.coin_count; ++index) {
            for (int player = 0; player < Agents; ++player) {
                const int bit = 1 << (index + (config.personal_coins ? player * config.coin_count : 0));
                if (!(world.collected_coins & bit) && world.agents[player].box.overlaps(config.coins[index])) {
                    world.collected_coins |= bit;
                }
                if (!config.personal_coins && (world.collected_coins & bit)) {
                    break;
                }
            }
        }
        world.completed = exit_count(world, config) == Agents;
    }

    if (config.d1_approach_distance > 0) {
        const double progress = world.agents[0].box.x - config.spawn_x[0];
        world.d1_approach_progress = maximum(world.d1_approach_progress, minimum(config.d1_approach_distance, progress));
    }
    int across = 0;
    for (const Agent& agent : world.agents) {
        across += agent.box.x >= config.d1.right();
    }
    if (across > world.best_d1) {
        world.best_d1 = across;
    }
}

WORLD_FN World reset_world(const MapConfig& config) {
    World world{};
    world.lift_y = config.lift_start;
    for (int i = 0; i < Agents; ++i) {
        world.agents[i] = {{config.spawn_x[i], config.spawn_y[i], config.width, config.height}, 0.0, 0.0, -1, true};
    }
    return world;
}

// Pack each map into a tensor row for replay and inspection from Python.
enum WorldField {
    Loaded = Agents * 6, LiftY, Bridge, Ticks, BestD1, LiftReached, Respawns, Failed, Completed, CollectedCoins,
    CameraProgress, MaxLiftRise, MaxD2TowerLayers, D2Landed, CameraLeft,
    TeamBoarded, TeamDismounted, TeamAtD2, TowerBeforeRespawn, D1ApproachProgress, Error,
};
static_assert(Error == WorldSize - 1, "The simulator checks the error flag at the end of each row");

WORLD_FN World load_world(const double* row, const MapConfig& config) {
    World world{};
    for (int i = 0; i < Agents; ++i) {
        const double* agent = row + i * 6;
        world.agents[i] = {{agent[0], agent[1], config.width, config.height},
                           agent[2], agent[3], int(agent[5]), bool(agent[4])};
    }
    world.loaded = int(row[Loaded]);
    world.lift_y = row[LiftY];
    world.bridge = bool(row[Bridge]);
    world.ticks = int(row[Ticks]);
    world.best_d1 = int(row[BestD1]);
    world.lift_reached = bool(row[LiftReached]);
    world.respawns = int(row[Respawns]);
    world.failed = bool(row[Failed]);
    world.completed = bool(row[Completed]);
    world.collected_coins = int(row[CollectedCoins]);
    world.camera_progress = row[CameraProgress];
    world.max_lift_rise = row[MaxLiftRise];
    world.max_d2_tower_layers = int(row[MaxD2TowerLayers]);
    world.d2_landed = bool(row[D2Landed]);
    world.camera_left = row[CameraLeft];
    world.team_boarded = bool(row[TeamBoarded]);
    world.team_dismounted = bool(row[TeamDismounted]);
    world.team_at_d2 = bool(row[TeamAtD2]);
    world.tower_before_respawn = bool(row[TowerBeforeRespawn]);
    world.d1_approach_progress = row[D1ApproachProgress];
    world.error = bool(row[Error]);
    return world;
}

WORLD_FN void store_world(double* row, const World& world) {
    for (const Agent& agent : world.agents) {
        *row++ = agent.box.x;
        *row++ = agent.box.y;
        *row++ = agent.vx;
        *row++ = agent.vy;
        *row++ = agent.grounded;
        *row++ = agent.support;
    }
    *row++ = world.loaded;
    *row++ = world.lift_y;
    *row++ = world.bridge;
    *row++ = world.ticks;
    *row++ = world.best_d1;
    *row++ = world.lift_reached;
    *row++ = world.respawns;
    *row++ = world.failed;
    *row++ = world.completed;
    *row++ = world.collected_coins;
    *row++ = world.camera_progress;
    *row++ = world.max_lift_rise;
    *row++ = world.max_d2_tower_layers;
    *row++ = world.d2_landed;
    *row++ = world.camera_left;
    *row++ = world.team_boarded;
    *row++ = world.team_dismounted;
    *row++ = world.team_at_d2;
    *row++ = world.tower_before_respawn;
    *row++ = world.d1_approach_progress;
    *row = world.error;
}

WORLD_FN bool visible(const Box& view, double x, double y) {
    return view.width == 0 || (view.x <= x && x < view.right() && view.y <= y && y < view.bottom());
}

WORLD_FN int visible_coins(const Box& view, const MapConfig& config) {
    int mask = 0;
    for (int index = 0; index < config.coin_count; ++index) {
        if (view.width == 0 || config.coins[index].overlaps(view)) {
            mask |= 1 << index;
        }
    }
    return mask;
}

WORLD_FN float* encode_coin_flags(float* output, int mask, int coin_count) {
    for (int index = 0; index < coin_count; ++index) {
        *output++ = bool(mask & (1 << index));
    }
    return output;
}

WORLD_FN int agent_coin_mask(int collected, const MapConfig& config, int player) {
    return (collected >> (player * config.coin_count)) & ((1 << config.coin_count) - 1);
}

WORLD_FN int team_collected_coins(const World& world, const MapConfig& config) {
    int collected = world.collected_coins;
    if (config.personal_coins) {
        for (int player = 0; player < Agents; ++player) {
            collected &= agent_coin_mask(world.collected_coins, config, player);
        }
    }
    return collected;
}

WORLD_FN void encode_state(float* output, const World& world, const MapConfig& config, int riders) {
    const Box view = camera_view(world, config);
    const bool camera = view.width > 0;
    const double x_scale = camera ? view.width : config.map_width;
    const double y_scale = camera ? view.height : config.floor_y;
    Box lift = config.solids[config.lift_index];
    lift.y = world.lift_y;
    const bool lift_visible = !camera || lift.overlaps(view);
    const bool bridge_visible = !camera || config.d2.overlaps(view) || config.bridge_switch.overlaps(view);
    const bool exit_visible = !camera || config.exit_zone.overlaps(view);
    const int coins = visible_coins(view, config);
    for (const Agent& agent : world.agents) {
        *output++ = float((agent.box.x - view.x) / x_scale);
        *output++ = float((agent.box.bottom() - view.y) / y_scale);
        *output++ = float(agent.vx / config.move_speed);
        *output++ = float(agent.vy / config.max_fall_speed);
        *output++ = agent.grounded;
        *output++ = float(double(agent.support + 1) / Agents);
    }
    *output++ = lift_visible ? float((world.lift_y - view.y) / y_scale) : 0.0f;
    *output++ = lift_visible ? float(double(population(riders)) / Agents) : 0.0f;
    *output++ = bridge_visible && world.bridge;
    *output++ = exit_visible ? float(double(exit_count(world, config)) / Agents) : 0.0f;
    output = encode_coin_flags(output, coins & ~team_collected_coins(world, config), config.coin_count);
    if (camera) {
        *output++ = lift_visible;
        *output++ = bridge_visible;
        *output++ = exit_visible;
        output = encode_coin_flags(output, coins, config.coin_count);
    }
    if (config.personal_coins) {
        for (int player = 0; player < Agents; ++player) {
            output = encode_coin_flags(output, coins & agent_coin_mask(world.collected_coins, config, player),
                                       config.coin_count);
        }
    }
}

WORLD_FN void encode_observations(float* output, const World& world, const MapConfig& config, int riders) {
    int order[Agents];
    spatial_order(world, order);
    const Box view = camera_view(world, config);
    const bool camera = view.width > 0;
    const double y_scale = camera ? view.height : config.floor_y;
    const double ground_bottom = camera ? view.bottom() : config.room_height;
    Box lift = config.solids[config.lift_index];
    lift.y = world.lift_y;
    const bool lift_visible = !camera || lift.overlaps(view);
    const bool lift_top_visible = lift_visible && visible(view, lift.x + lift.width / 2, config.lift_top);
    const bool bridge_visible = !camera || config.d2.overlaps(view) || config.bridge_switch.overlaps(view);
    const int coins = visible_coins(view, config);
    const double landmarks[] = {config.d1.x, config.d1.right(), config.d2.x, config.d2.right(), lift.x, lift.right(),
        config.bridge_switch.x, config.exit_zone.x, config.curb.x, config.curb.right()};
    const double landmark_y[] = {config.floor_y, config.floor_y, config.floor_y, config.floor_y, lift.y, lift.y,
        config.bridge_switch.y, config.exit_zone.y, config.curb.width > 0 ? config.curb.y : -1,
        config.curb.width > 0 ? config.curb.y : -1};
    const bool laser_visible = !camera ||
        (view.y <= config.laser_y && config.laser_y < view.bottom() && config.d1.overlap_x(view) > 0);
    const int landmark_count = camera ? 10 : 8;
    bool landmark_visible[10];
    for (int index = 0; index < landmark_count; ++index) {
        landmark_visible[index] = visible(view, landmarks[index], landmark_y[index]);
    }
    for (int index = 0; index < Agents; ++index) {
        const Agent& agent = world.agents[index];
        const double x = agent.box.x + agent.box.width / 2;
        const double foot = agent.box.bottom();
        *output++ = float((foot - view.y) / y_scale);
        *output++ = float(agent.vx / config.move_speed);
        *output++ = float(agent.vy / config.max_fall_speed);
        *output++ = agent.grounded;
        *output++ = bool(riders & (1 << index));
        int token_order[Agents] = {index};
        int next_slot = 1;
        for (int other_index : order) {
            if (other_index == index) {
                continue;
            }
            token_order[next_slot++] = other_index;
            const Agent& other = world.agents[other_index];
            *output++ = float((other.box.x - agent.box.x) / 256);
            *output++ = float((other.box.y - agent.box.y) / 128);
            *output++ = float(other.vx / config.move_speed);
            *output++ = float(other.vy / config.max_fall_speed);
            *output++ = other.grounded;
            *output++ = agent.support == other_index;
            *output++ = other.support == index;
        }
        for (int offset = -1; offset <= 1; ++offset) {
            const double probe = x + offset * config.width;
            if (camera && (probe < view.x || probe >= view.right())) {
                *output++ = 0.0f;
                continue;
            }
            double ground = ground_bottom;
            for (int i = 0; i < config.solid_count; ++i) {
                const Box& solid = config.solids[i];
                if (i != config.lift_index && solid.y >= config.lift_top && solid.x <= probe && probe < solid.right() &&
                    visible(view, probe, solid.y)) {
                    ground = minimum(ground, solid.y);
                }
            }
            if (world.bridge && config.d2.x <= probe && probe < config.d2.right() && visible(view, probe, config.d2.y)) {
                ground = minimum(ground, config.d2.y);
            }
            *output++ = float((ground - foot) / 128);
        }
        for (int i = 0; i < landmark_count; ++i) {
            *output++ = landmark_visible[i] ? float((landmarks[i] - x) / 256) : 0.0f;
        }
        *output++ = lift_visible ? float((world.lift_y - foot) / 128) : 0.0f;
        *output++ = lift_top_visible ? float((config.lift_top - foot) / 128) : 0.0f;
        *output++ = lift_visible ? float(double(population(riders)) / Agents) : 0.0f;
        *output++ = bridge_visible && world.bridge;
        output = encode_coin_flags(output, coins & ~team_collected_coins(world, config), config.coin_count);
        if (camera) {
            *output++ = float((x - view.x) / view.width);
            *output++ = float((view.right() - x) / view.width);
            for (int i = 0; i < landmark_count; ++i) {
                *output++ = landmark_visible[i];
            }
            *output++ = lift_visible;
            *output++ = bridge_visible;
            output = encode_coin_flags(output, coins, config.coin_count);
        }
        if (config.personal_coins) {
            for (int player : token_order) {
                output = encode_coin_flags(output, coins & agent_coin_mask(world.collected_coins, config, player),
                                           config.coin_count);
            }
        }
        if (config.include_supports) {
            int slot_by_agent[Agents];
            for (int slot = 0; slot < Agents; ++slot) {
                slot_by_agent[token_order[slot]] = slot;
            }
            for (int player : token_order) {
                const int support = world.agents[player].support;
                *output++ = support < 0 ? -1 : slot_by_agent[support];
            }
        }
        if (config.include_laser) {
            *output++ = laser_visible;
            *output++ = laser_visible ? float((config.laser_y - foot) / 128) : 0.0f;
        }
    }
}

WORLD_FN int world_riders(const World& world, const MapConfig& config) {
    Box lift = config.solids[config.lift_index];
    lift.y = world.lift_y;
    return lift_riders(world, lift);
}

WORLD_FN void encode_episode(int32_t* output, const World& world, const MapConfig& config, bool timeout) {
    output[0] = world.ticks;
    output[1] = world.completed;
    output[2] = world.failed;
    output[3] = world.best_d1;
    output[4] = world.lift_reached;
    output[5] = world.bridge;
    output[6] = exit_count(world, config);
    output[7] = world.respawns;
    output[8] = timeout;
    output[9] = population(world.collected_coins, config.personal_coins ? Agents * config.coin_count : MaxCoins);
    output[10] = int32_t(world.camera_progress);
    output[11] = int32_t(world.max_lift_rise);
    output[12] = world.max_d2_tower_layers;
    output[13] = world.d2_landed;
    output[14] = world.team_boarded;
    output[15] = world.team_dismounted;
    output[16] = world.team_at_d2;
    output[17] = world.tower_before_respawn;
    output[18] = config.d1_approach_distance > 0 &&
        world.d1_approach_progress >= config.d1_approach_distance - ContactEpsilon;
    output[19] = int32_t(world.d1_approach_progress);
}

}  // namespace platformer
