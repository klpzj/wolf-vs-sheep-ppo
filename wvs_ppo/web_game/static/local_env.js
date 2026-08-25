(() => {
  const ACTION_DIM = 2;
  const ROLES = ["wolf", "sheep"];
  const MODE_LABELS = {
    "ai-vs-ai": "AI vs AI",
    "human-wolf": "Human Wolf vs AI Sheep",
    "human-sheep": "AI Wolf vs Human Sheep",
    "human-vs-human": "Human vs Human",
  };

  const DEFAULT_ENV_CONFIG = {
    width: 100,
    height: 100,
    max_episode_steps: 500,
    seed: 42,
    wolf_max_accel: 0.6,
    sheep_max_accel: 0.7,
    wolf_max_speed: 10.0,
    sheep_max_speed: 8.03,
    wolf_radius: 5.0,
    sheep_radius: 3.0,
    natural_speed_decay: 0.1,
    collision_bounce: 0.0,
    obstacle_count: 0,
    obstacle_radius_min: 10.0,
    obstacle_radius_max: 20.0,
    min_spawn_distance: 50.0,
    spawn_margin: 20.0,
    wolf_spawn: null,
    sheep_spawn: null,
    manual_obstacles: null,
  };

  const DEFAULT_OBS_CONFIG = {
    ray_count: 16,
    fov_sector_count: 16,
    fov_samples_per_sector: 5,
    sensor_range: 180.0,
    near_range: 80.0,
    reference_episode_steps: 500.0,
    global_max_agent_speed: 10.0,
    global_max_relative_speed: 20.0,
    token_feature_dim: 8,
    token_count: 35,
  };

  const DEFAULT_REWARD_CONFIG = {
    catch_reward: 60.0,
    sheep_die_penalty: -60.0,
    escape_reward: 25.0,
    wolf_timeout_penalty: -8.0,
    wolf_alive_penalty: -0.005,
    sheep_alive_reward: 0.02,
    wolf_crash_penalty: 0.0,
    sheep_crash_penalty: -6.0,
    wolf_distance_coef: 16.0,
    wolf_near_distance_coef: 8.0,
    wolf_near_distance_range: 60.0,
    wolf_near_distance_power: 2.0,
    sheep_distance_coef: 6.0,
    sheep_near_danger_coef: 8.0,
    sheep_near_danger_range: 60.0,
    sheep_near_danger_power: 2.0,
    sheep_clearance_coef: 2.0,
    wolf_wall_stick_penalty: -0.005,
    sheep_wall_stick_penalty: -0.02,
    wall_stick_penalty_range: 12.0,
    wall_stick_penalty_power: 2.0,
  };

  class Rng {
    constructor(seed) {
      this.state = Number.isFinite(Number(seed)) ? Number(seed) >>> 0 : 42;
    }

    next() {
      this.state = (this.state + 0x6d2b79f5) >>> 0;
      let t = this.state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }

    uniform(low, high) {
      return Number(low) + this.next() * (Number(high) - Number(low));
    }
  }

  class Entity {
    constructor(x, y, radius, maxSpeed, name) {
      this.pos = [Number(x), Number(y)];
      this.vel = [0, 0];
      this.radius = Number(radius);
      this.max_speed = Number(maxSpeed);
      this.name = String(name || "entity");
    }

    copy() {
      return {
        pos: [this.pos[0], this.pos[1]],
        vel: [this.vel[0], this.vel[1]],
        radius: this.radius,
        max_speed: this.max_speed,
        name: this.name,
      };
    }
  }

  class LocalWolfSheepEnv {
    constructor(config) {
      this.configure(config || {});
    }

    configure(config) {
      this.config = normalizeConfig(config || {});
      this.envConfig = this.config.env_config;
      this.obsConfig = this.config.obs_config;
      this.rewardConfig = this.config.reward_config;
      this.rng = new Rng(this.config.seed);
      this.wolf = null;
      this.sheep = null;
      this.obstacles = [];
      this.lastAccels = {
        wolf: [0, 0],
        sheep: [0, 0],
      };
      this.lastActions = {
        wolf: [0, 0],
        sheep: [0, 0],
      };
      this.totalWolf = 0;
      this.totalSheep = 0;
      this.episode = 1;
      this.paused = false;
      this.started = true;
      this.doneCooldown = 0;
      this.lastResult = "ready";
      this.lastInfo = { step_count: 0, distance: 0 };
      this.trails = { wolf: [], sheep: [] };
      this.error = null;
      this.resetEpisode("ready", false);
    }

    publicConfig() {
      return clonePlain(this.config);
    }

    effectiveSources() {
      let wolf = this.config.wolf_source;
      let sheep = this.config.sheep_source;
      if (this.config.mode === "human-wolf" || this.config.mode === "human-vs-human") wolf = "human";
      if (this.config.mode === "human-sheep" || this.config.mode === "human-vs-human") sheep = "human";
      return { wolf, sheep };
    }

    isHumanRole(role) {
      return this.effectiveSources()[role] === "human";
    }

    command(name, value = null) {
      if (name === "pause") {
        this.paused = !this.paused;
      } else if (name === "reset") {
        this.episode += 1;
        this.resetEpisode("manual reset", true);
        this.paused = false;
      } else if (name === "set_fps" && value !== null) {
        this.config.fps = clampInt(value, 5, 240);
      } else if (name === "toggle_rays") {
        this.config.show_rays = !this.config.show_rays;
      } else if (name === "toggle_trails") {
        this.config.show_trails = !this.config.show_trails;
        if (!this.config.show_trails) this.trails = { wolf: [], sheep: [] };
      }
    }

    resetEpisode(result = "reset", keepEpisode = true) {
      const [wolfPos, sheepPos] = this.sampleAgentPositions();
      this.wolf = new Entity(
        wolfPos[0],
        wolfPos[1],
        this.envConfig.wolf_radius,
        this.envConfig.wolf_max_speed,
        "wolf"
      );
      this.sheep = new Entity(
        sheepPos[0],
        sheepPos[1],
        this.envConfig.sheep_radius,
        this.envConfig.sheep_max_speed,
        "sheep"
      );
      const manualObstacles = this.manualObstacles();
      this.obstacles = manualObstacles || this.sampleObstacles();
      this.lastAccels = { wolf: [0, 0], sheep: [0, 0] };
      this.lastActions = { wolf: [0, 0], sheep: [0, 0] };
      this.totalWolf = 0;
      this.totalSheep = 0;
      this.stepCount = 0;
      this.doneCooldown = 0;
      this.lastResult = result;
      this.lastInfo = { step_count: 0, distance: this.distance() };
      this.trails = { wolf: [], sheep: [] };
      if (!keepEpisode) this.episode = 1;
    }

    advance(actions) {
      if (!this.started || this.paused || !this.wolf || !this.sheep) return;
      if (this.doneCooldown > 0) {
        this.doneCooldown -= 1;
        if (this.doneCooldown <= 0) {
          this.episode += 1;
          this.resetEpisode("ready", true);
        }
        return;
      }

      const wolfAction = actionVec(actions?.wolf);
      const sheepAction = actionVec(actions?.sheep);
      this.lastActions = { wolf: wolfAction, sheep: sheepAction };

      const prevDistance = this.distance();
      const prevSheepClearance = this.minClearanceNorm("sheep");
      const events = this.stepWorld({ wolf: wolfAction, sheep: sheepAction });
      const nextDistance = this.distance();
      const nextSheepClearance = this.minClearanceNorm("sheep");
      const nextWolfWallClearance = this.wallClearance("wolf");
      const nextSheepWallClearance = this.wallClearance("sheep");
      const timeout = this.stepCount >= Number(this.envConfig.max_episode_steps);
      const caught = Boolean(events.caught);
      const done = caught || timeout;

      let result = "running";
      if (caught) result = "caught";
      else if (timeout) result = "timeout";
      else if (events.wolf_crashed && events.sheep_crashed) result = "both_crashed";
      else if (events.wolf_crashed) result = "wolf_crashed";
      else if (events.sheep_crashed) result = "sheep_crashed";

      const rewards = computeRewards(
        {
          prev_norm_dist: prevDistance / this.diagonal(),
          next_norm_dist: nextDistance / this.diagonal(),
          prev_dist: prevDistance,
          next_dist: nextDistance,
          catch_radius: Number(this.envConfig.wolf_radius) + Number(this.envConfig.sheep_radius),
          prev_sheep_clearance: prevSheepClearance,
          next_sheep_clearance: nextSheepClearance,
          next_wolf_wall_clearance: nextWolfWallClearance,
          next_sheep_wall_clearance: nextSheepWallClearance,
          wolf_crashed: events.wolf_crashed,
          sheep_crashed: events.sheep_crashed,
          wolf_crash_speed: events.wolf_crash_speed,
          sheep_crash_speed: events.sheep_crash_speed,
          caught,
          timeout,
        },
        this.rewardConfig
      );

      this.totalWolf += rewards.wolf;
      this.totalSheep += rewards.sheep;
      this.lastInfo = {
        result,
        caught,
        timeout,
        wolf_crashed: Boolean(events.wolf_crashed),
        sheep_crashed: Boolean(events.sheep_crashed),
        wolf_crash_speed: Number(events.wolf_crash_speed || 0),
        sheep_crash_speed: Number(events.sheep_crash_speed || 0),
        step_count: this.stepCount,
        distance: nextDistance,
        wolf_wall_clearance: nextWolfWallClearance,
        sheep_wall_clearance: nextSheepWallClearance,
      };

      if (done) {
        this.lastResult = result;
        this.doneCooldown = Math.max(0, Math.trunc(Number(this.config.reset_delay_frames || 0)));
        if (this.doneCooldown === 0) {
          this.episode += 1;
          this.resetEpisode("ready", true);
        }
      }
    }

    stepWorld(actions) {
      const prevWolfPos = [...this.wolf.pos];
      const prevSheepPos = [...this.sheep.pos];
      const wolfAccel = actionToAccel(actions.wolf, this.envConfig.wolf_max_accel);
      const sheepAccel = actionToAccel(actions.sheep, this.envConfig.sheep_max_accel);
      this.lastAccels.wolf = [
        wolfAccel[0] / Math.max(1e-6, Number(this.envConfig.wolf_max_accel)),
        wolfAccel[1] / Math.max(1e-6, Number(this.envConfig.wolf_max_accel)),
      ];
      this.lastAccels.sheep = [
        sheepAccel[0] / Math.max(1e-6, Number(this.envConfig.sheep_max_accel)),
        sheepAccel[1] / Math.max(1e-6, Number(this.envConfig.sheep_max_accel)),
      ];

      const wolfMove = moveEntity(this.wolf, wolfAccel, this.envConfig);
      const sheepMove = moveEntity(this.sheep, sheepAccel, this.envConfig);
      let wolfCrashed = wolfMove.crashed;
      let sheepCrashed = sheepMove.crashed;
      let wolfCrashSpeed = wolfMove.crashSpeed;
      let sheepCrashSpeed = sheepMove.crashSpeed;
      this.stepCount += 1;

      for (const obstacle of this.obstacles) {
        const wolfObstacle = resolveCircleCollision(this.wolf, obstacle, this.envConfig);
        const sheepObstacle = resolveCircleCollision(this.sheep, obstacle, this.envConfig);
        wolfCrashed = wolfObstacle.crashed || wolfCrashed;
        sheepCrashed = sheepObstacle.crashed || sheepCrashed;
        wolfCrashSpeed += wolfObstacle.crashSpeed;
        sheepCrashSpeed += sheepObstacle.crashSpeed;
      }

      const caught =
        entitiesCollide(this.wolf, this.sheep) ||
        sweptEntitiesCollide(
          prevWolfPos,
          this.wolf.pos,
          this.wolf.radius,
          prevSheepPos,
          this.sheep.pos,
          this.sheep.radius
        );

      return {
        wolf_crashed: wolfCrashed,
        sheep_crashed: sheepCrashed,
        wolf_crash_speed: wolfCrashSpeed,
        sheep_crash_speed: sheepCrashSpeed,
        caught,
      };
    }

    buildObservation(role) {
      const self = role === "wolf" ? this.wolf : this.sheep;
      const opponent = role === "wolf" ? this.sheep : this.wolf;
      const obsCfg = this.obsConfig;
      const envCfg = this.envConfig;
      const featureDim = 8;
      const tokens = new Float32Array(Number(obsCfg.token_count) * featureDim);
      const catchRadius = Number(envCfg.wolf_radius) + Number(envCfg.sheep_radius);
      const agentSpeedNorm = Number(obsCfg.global_max_agent_speed);
      const relativeSpeedNorm = Number(obsCfg.global_max_relative_speed);
      const nearRange = Number(obsCfg.near_range);
      const sensorRange = Number(obsCfg.sensor_range);
      const roleSign = role === "wolf" ? 1.0 : -1.0;
      const lastAccel = this.lastAccels[role] || [0, 0];
      const selfSpeed = norm2(self.vel[0], self.vel[1]);

      writeToken(tokens, 0, [
        0,
        clipUnit(safeNorm(self.vel[0], agentSpeedNorm)),
        clipUnit(safeNorm(self.vel[1], agentSpeedNorm)),
        clipUnit(safeNorm(selfSpeed, agentSpeedNorm)),
        clipUnit(safeNorm(self.radius, catchRadius)),
        clipUnit(lastAccel[0]),
        clipUnit(lastAccel[1]),
        roleSign,
      ]);

      const relX = opponent.pos[0] - self.pos[0];
      const relY = opponent.pos[1] - self.pos[1];
      const relVelX = opponent.vel[0] - self.vel[0];
      const relVelY = opponent.vel[1] - self.vel[1];
      const dist = norm2(relX, relY);
      const dirX = dist > 1e-8 ? relX / dist : 0;
      const dirY = dist > 1e-8 ? relY / dist : 0;
      const catchGap = Math.max(0, dist - catchRadius);
      const closingSpeed = -dot2(relVelX, relVelY, dirX, dirY);

      writeToken(tokens, 1, [
        1,
        clipUnit(safeNorm(relX, nearRange)),
        clipUnit(safeNorm(relY, nearRange)),
        clamp(safeNorm(dist, nearRange), 0, 1),
        clamp(safeNorm(catchGap, nearRange), 0, 1),
        clipUnit(safeNorm(relVelX, relativeSpeedNorm)),
        clipUnit(safeNorm(relVelY, relativeSpeedNorm)),
        clipUnit(safeNorm(closingSpeed, relativeSpeedNorm)),
      ]);

      const elapsed = Number(this.stepCount || 0);
      const limit = Number(envCfg.max_episode_steps);
      const referenceSteps = Number(obsCfg.reference_episode_steps);
      const remaining = Math.max(0, limit - elapsed);
      writeToken(tokens, 2, [
        2,
        clamp(safeNorm(elapsed, referenceSteps), 0, 2),
        clamp(safeNorm(remaining, referenceSteps), 0, 2),
        clamp(safeNorm(limit, referenceSteps), 0, 2),
        clamp(safeNorm(elapsed, limit), 0, 1),
        clamp(safeNorm(remaining, limit), 0, 1),
        0,
        0,
      ]);

      let tokenIndex = 3;
      const rayCount = Math.max(1, Math.trunc(Number(obsCfg.ray_count)));
      for (let idx = 0; idx < rayCount; idx += 1) {
        const angle = (2.0 * Math.PI * idx) / rayCount;
        const ray = this.castRay(self.pos, [Math.cos(angle), Math.sin(angle)], sensorRange);
        const distanceNorm = clamp(safeNorm(ray.distance, sensorRange), 0, 1);
        const hitBoundary = ray.hitType === 1 ? 1.0 : 0.0;
        const hitObstacle = ray.hitType === 2 ? 1.0 : 0.0;
        writeToken(tokens, tokenIndex++, [
          3,
          Math.cos(angle),
          Math.sin(angle),
          distanceNorm,
          Math.max(hitBoundary, hitObstacle),
          hitBoundary,
          hitObstacle,
          0,
        ]);
      }

      const fov = this.fovOccupancy(self.pos, obsCfg);
      for (let idx = 0; idx < fov.length; idx += 1) {
        const angle = (2.0 * Math.PI * idx) / Math.max(1, Number(obsCfg.fov_sector_count));
        writeToken(tokens, tokenIndex++, [
          4,
          Math.cos(angle),
          Math.sin(angle),
          fov[idx].nearest,
          fov[idx].occupancy,
          fov[idx].boundary,
          fov[idx].obstacle,
          0,
        ]);
      }
      return tokens;
    }

    setState(state) {
      this.wolf = new Entity(
        Number(state.wolf_pos?.[0] ?? this.wolf?.pos?.[0] ?? 0),
        Number(state.wolf_pos?.[1] ?? this.wolf?.pos?.[1] ?? 0),
        this.envConfig.wolf_radius,
        this.envConfig.wolf_max_speed,
        "wolf"
      );
      this.wolf.vel = [Number(state.wolf_vel?.[0] ?? 0), Number(state.wolf_vel?.[1] ?? 0)];
      this.sheep = new Entity(
        Number(state.sheep_pos?.[0] ?? this.sheep?.pos?.[0] ?? 0),
        Number(state.sheep_pos?.[1] ?? this.sheep?.pos?.[1] ?? 0),
        this.envConfig.sheep_radius,
        this.envConfig.sheep_max_speed,
        "sheep"
      );
      this.sheep.vel = [Number(state.sheep_vel?.[0] ?? 0), Number(state.sheep_vel?.[1] ?? 0)];
      this.stepCount = Math.trunc(Number(state.step_count ?? 0));
      this.obstacles = (state.obstacles || []).map(
        (obstacle, idx) =>
          new Entity(
            Number(obstacle.x ?? obstacle.pos?.[0] ?? 0),
            Number(obstacle.y ?? obstacle.pos?.[1] ?? 0),
            Number(obstacle.radius ?? obstacle.r ?? 1),
            0,
            `obstacle_${idx}`
          )
      );
      this.lastAccels = { wolf: [0, 0], sheep: [0, 0] };
      this.lastActions = { wolf: [0, 0], sheep: [0, 0] };
      this.lastInfo = { step_count: this.stepCount, distance: this.distance() };
      this.trails = { wolf: [], sheep: [] };
    }

    getState() {
      return {
        wolf_pos: [this.wolf.pos[0], this.wolf.pos[1]],
        wolf_vel: [this.wolf.vel[0], this.wolf.vel[1]],
        sheep_pos: [this.sheep.pos[0], this.sheep.pos[1]],
        sheep_vel: [this.sheep.vel[0], this.sheep.vel[1]],
        step_count: this.stepCount,
        obstacles: this.obstacles.map((obstacle) => ({
          x: obstacle.pos[0],
          y: obstacle.pos[1],
          radius: obstacle.radius,
        })),
      };
    }

    snapshot(externalError = null) {
      const render = this.renderState();
      this.recordTrails(render);
      const sources = this.effectiveSources();
      const error = externalError || this.error;
      return {
        type: "state",
        time: Date.now() / 1000,
        render,
        stats: {
          mode: this.config.mode,
          mode_label: MODE_LABELS[this.config.mode] || this.config.mode,
          episode: this.episode,
          status: this.status(error),
          step: this.lastInfo.step_count || 0,
          fps: Math.trunc(Number(this.config.fps || 60)),
          wolf_return: this.totalWolf,
          sheep_return: this.totalSheep,
          distance: this.lastInfo.distance || 0,
          last_result: this.lastResult,
          wolf_actor: actorLabel(sources.wolf === "human", this.config.wolf_checkpoint, sources.wolf),
          sheep_actor: actorLabel(sources.sheep === "human", this.config.sheep_checkpoint, sources.sheep),
          wolf_action: formatAction(this.lastActions.wolf),
          sheep_action: formatAction(this.lastActions.sheep),
          backend: "web-local",
          show_rays: this.config.show_rays,
          show_trails: this.config.show_trails,
        },
        config: this.publicConfig(),
        trails: this.config.show_trails ? this.trails : { wolf: [], sheep: [] },
        error,
      };
    }

    status(error) {
      if (error) return "error";
      if (this.paused) return "paused";
      if (this.doneCooldown > 0) {
        const seconds = Math.ceil(this.doneCooldown / Math.max(1, Math.trunc(Number(this.config.fps || 60))));
        return `${this.lastResult}; next episode in ${seconds}s`;
      }
      return this.started ? "running" : "ready";
    }

    renderState() {
      return {
        width: Math.trunc(Number(this.envConfig.width)),
        height: Math.trunc(Number(this.envConfig.height)),
        step_count: Math.trunc(Number(this.stepCount || 0)),
        backend: "web-local",
        wolf: this.wolf.copy(),
        sheep: this.sheep.copy(),
        obstacles: this.obstacles.map((obstacle) => ({
          pos: [obstacle.pos[0], obstacle.pos[1]],
          radius: obstacle.radius,
        })),
        rays: {
          wolf: this.raysFor(this.wolf.pos),
          sheep: this.raysFor(this.sheep.pos),
        },
      };
    }

    raysFor(pos) {
      const rayCount = Math.max(1, Math.trunc(Number(this.obsConfig.ray_count)));
      const sensorRange = Math.max(1.0, Number(this.obsConfig.sensor_range));
      const distances = [];
      const hitTypes = [];
      for (let idx = 0; idx < rayCount; idx += 1) {
        const angle = (2.0 * Math.PI * idx) / rayCount;
        const ray = this.castRay(pos, [Math.cos(angle), Math.sin(angle)], sensorRange);
        distances.push(ray.distance);
        hitTypes.push(ray.hitType);
      }
      return { distances, hit_types: hitTypes };
    }

    recordTrails(render) {
      if (!this.config.show_trails) return;
      const maxLen = Math.max(2, Math.trunc(Number(this.config.trail_length || 44)));
      for (const role of ROLES) {
        const entity = render[role];
        if (!entity || !entity.pos) continue;
        const item = [Number(entity.pos[0]), Number(entity.pos[1])];
        const trail = this.trails[role];
        const last = trail[trail.length - 1];
        if (!last || norm2(last[0] - item[0], last[1] - item[1]) >= 0.75) {
          trail.push(item);
        }
        if (trail.length > maxLen) trail.splice(0, trail.length - maxLen);
      }
    }

    distance() {
      return norm2(this.sheep.pos[0] - this.wolf.pos[0], this.sheep.pos[1] - this.wolf.pos[1]);
    }

    diagonal() {
      return norm2(Number(this.envConfig.width), Number(this.envConfig.height));
    }

    wallClearance(role) {
      const entity = role === "wolf" ? this.wolf : this.sheep;
      const x = entity.pos[0];
      const y = entity.pos[1];
      const radius = entity.radius;
      const clearance = Math.min(
        x - radius,
        Number(this.envConfig.width) - radius - x,
        y - radius,
        Number(this.envConfig.height) - radius - y
      );
      return Math.max(0, clearance);
    }

    minClearanceNorm(role) {
      const entity = role === "wolf" ? this.wolf : this.sheep;
      const sensorRange = Math.max(1.0, Number(this.obsConfig.sensor_range));
      const rayCount = Math.max(1, Math.trunc(Number(this.obsConfig.ray_count)));
      let minDistance = sensorRange;
      for (let idx = 0; idx < rayCount; idx += 1) {
        const angle = (2.0 * Math.PI * idx) / rayCount;
        const ray = this.castRay(entity.pos, [Math.cos(angle), Math.sin(angle)], sensorRange);
        minDistance = Math.min(minDistance, ray.distance);
      }
      return minDistance / sensorRange;
    }

    castRay(position, direction, maxDistance = null) {
      let minDist = Number(maxDistance ?? Math.max(Number(this.envConfig.width), Number(this.envConfig.height)));
      let hitType = 0;
      const posX = Number(position[0]);
      const posY = Number(position[1]);
      const dirX = Number(direction[0]);
      const dirY = Number(direction[1]);

      for (const obstacle of this.obstacles) {
        if (norm2(posX - obstacle.pos[0], posY - obstacle.pos[1]) <= obstacle.radius) {
          return { distance: 0, hitType: 2 };
        }
      }

      if (dirX < -1e-6) {
        const d = -posX / dirX;
        if (d < minDist) {
          minDist = d;
          hitType = 1;
        }
      } else if (dirX > 1e-6) {
        const d = (Number(this.envConfig.width) - posX) / dirX;
        if (d < minDist) {
          minDist = d;
          hitType = 1;
        }
      }

      if (dirY < -1e-6) {
        const d = -posY / dirY;
        if (d < minDist) {
          minDist = d;
          hitType = 1;
        }
      } else if (dirY > 1e-6) {
        const d = (Number(this.envConfig.height) - posY) / dirY;
        if (d < minDist) {
          minDist = d;
          hitType = 1;
        }
      }

      for (const obstacle of this.obstacles) {
        const offsetX = obstacle.pos[0] - posX;
        const offsetY = obstacle.pos[1] - posY;
        const tCa = dot2(offsetX, offsetY, dirX, dirY);
        if (tCa < 0) continue;
        const d2 = dot2(offsetX, offsetY, offsetX, offsetY) - tCa * tCa;
        const radiusSq = obstacle.radius * obstacle.radius;
        if (d2 > radiusSq) continue;
        const thc = Math.sqrt(Math.max(0, radiusSq - d2));
        const t0 = tCa - thc;
        if (0 < t0 && t0 < minDist) {
          minDist = t0;
          hitType = 2;
        }
      }

      return { distance: minDist, hitType };
    }

    fovOccupancy(position, obsCfg) {
      const sectors = Math.max(1, Math.trunc(Number(obsCfg.fov_sector_count)));
      const samples = Math.max(1, Math.trunc(Number(obsCfg.fov_samples_per_sector)));
      const sensorRange = Math.max(1e-6, Number(obsCfg.sensor_range));
      const sectorWidth = (2.0 * Math.PI) / sectors;
      const results = [];
      for (let sectorIdx = 0; sectorIdx < sectors; sectorIdx += 1) {
        const center = (2.0 * Math.PI * sectorIdx) / sectors;
        let nearest = sensorRange;
        let hitAnyCount = 0;
        let boundaryCount = 0;
        let obstacleCount = 0;
        for (let sampleIdx = 0; sampleIdx < samples; sampleIdx += 1) {
          const alpha = samples === 1 ? -0.5 : -0.5 + sampleIdx / (samples - 1);
          const angle = center + alpha * sectorWidth;
          const ray = this.castRay(position, [Math.cos(angle), Math.sin(angle)], sensorRange);
          nearest = Math.min(nearest, ray.distance);
          if (ray.hitType !== 0) hitAnyCount += 1;
          if (ray.hitType === 1) boundaryCount += 1;
          if (ray.hitType === 2) obstacleCount += 1;
        }
        results.push({
          nearest: clamp(nearest / sensorRange, 0, 1),
          occupancy: hitAnyCount / samples,
          boundary: boundaryCount / samples,
          obstacle: obstacleCount / samples,
        });
      }
      return results;
    }

    sampleAgentPositions() {
      const manualWolf = this.manualAgentPosition(this.envConfig.wolf_spawn, "wolf_spawn", this.envConfig.wolf_radius);
      const manualSheep = this.manualAgentPosition(this.envConfig.sheep_spawn, "sheep_spawn", this.envConfig.sheep_radius);
      const manualObstacles = this.manualObstacleSpecs();
      if (manualWolf && !this.positionClearOfObstacles(manualWolf, this.envConfig.wolf_radius, manualObstacles)) {
        throw new Error("wolf_spawn overlaps a manual obstacle");
      }
      if (manualSheep && !this.positionClearOfObstacles(manualSheep, this.envConfig.sheep_radius, manualObstacles)) {
        throw new Error("sheep_spawn overlaps a manual obstacle");
      }
      if (manualWolf && manualSheep) {
        const minDistance = Number(this.envConfig.wolf_radius) + Number(this.envConfig.sheep_radius);
        if (norm2(manualWolf[0] - manualSheep[0], manualWolf[1] - manualSheep[1]) <= minDistance) {
          throw new Error("wolf_spawn and sheep_spawn overlap");
        }
        return [manualWolf, manualSheep];
      }

      const margin = Number(this.envConfig.spawn_margin);
      for (let attempt = 0; attempt < 10000; attempt += 1) {
        const wolf = manualWolf ? [...manualWolf] : this.randomSpawn(margin);
        const sheep = manualSheep ? [...manualSheep] : this.randomSpawn(margin);
        if (!this.positionClearOfObstacles(wolf, this.envConfig.wolf_radius, manualObstacles)) continue;
        if (!this.positionClearOfObstacles(sheep, this.envConfig.sheep_radius, manualObstacles)) continue;
        if (norm2(wolf[0] - sheep[0], wolf[1] - sheep[1]) >= Number(this.envConfig.min_spawn_distance)) {
          return [wolf, sheep];
        }
      }
      throw new Error("Failed to sample non-overlapping wolf/sheep positions");
    }

    randomSpawn(margin) {
      return [
        this.rng.uniform(margin, Number(this.envConfig.width) - margin),
        this.rng.uniform(margin, Number(this.envConfig.height) - margin),
      ];
    }

    manualAgentPosition(value, label, radius) {
      if (value === null || value === undefined || value === "") return null;
      const point = pointToXY(value, label);
      const r = Number(radius);
      if (
        point[0] < r ||
        point[0] > Number(this.envConfig.width) - r ||
        point[1] < r ||
        point[1] > Number(this.envConfig.height) - r
      ) {
        throw new Error(`${label} must be inside the arena with room for its radius`);
      }
      return point;
    }

    manualObstacleSpecs() {
      const raw = this.envConfig.manual_obstacles;
      if (!Array.isArray(raw)) return [];
      const specs = [];
      raw.forEach((item, idx) => {
        const obstacle = obstacleToDict(item, `manual_obstacles[${idx}]`);
        const radius = Number(obstacle.radius);
        if (radius <= 0) throw new Error(`manual_obstacles[${idx}] radius must be > 0`);
        const pos = [Number(obstacle.x), Number(obstacle.y)];
        if (
          pos[0] < radius ||
          pos[0] > Number(this.envConfig.width) - radius ||
          pos[1] < radius ||
          pos[1] > Number(this.envConfig.height) - radius
        ) {
          throw new Error(`manual_obstacles[${idx}] must be inside the arena`);
        }
        if (specs.some((other) => norm2(pos[0] - other.pos[0], pos[1] - other.pos[1]) <= radius + other.radius)) {
          throw new Error(`manual_obstacles[${idx}] overlaps another manual obstacle`);
        }
        specs.push({ pos, radius });
      });
      return specs;
    }

    positionClearOfObstacles(position, radius, obstacles) {
      return obstacles.every((obstacle) => norm2(position[0] - obstacle.pos[0], position[1] - obstacle.pos[1]) > Number(radius) + obstacle.radius);
    }

    manualObstacles() {
      if (!Array.isArray(this.envConfig.manual_obstacles)) return null;
      return this.manualObstacleSpecs().map((spec, idx) => {
        if (norm2(spec.pos[0] - this.wolf.pos[0], spec.pos[1] - this.wolf.pos[1]) <= spec.radius + this.wolf.radius) {
          throw new Error(`manual_obstacles[${idx}] overlaps wolf_spawn`);
        }
        if (norm2(spec.pos[0] - this.sheep.pos[0], spec.pos[1] - this.sheep.pos[1]) <= spec.radius + this.sheep.radius) {
          throw new Error(`manual_obstacles[${idx}] overlaps sheep_spawn`);
        }
        return new Entity(spec.pos[0], spec.pos[1], spec.radius, 0, `obstacle_${idx}`);
      });
    }

    sampleObstacles() {
      const obstacles = [];
      for (let idx = 0; idx < Math.trunc(Number(this.envConfig.obstacle_count)); idx += 1) {
        for (let attempt = 0; attempt < 10000; attempt += 1) {
          const radius = this.rng.uniform(Number(this.envConfig.obstacle_radius_min), Number(this.envConfig.obstacle_radius_max));
          const pos = [
            this.rng.uniform(radius, Number(this.envConfig.width) - radius),
            this.rng.uniform(radius, Number(this.envConfig.height) - radius),
          ];
          if (norm2(pos[0] - this.wolf.pos[0], pos[1] - this.wolf.pos[1]) <= radius + this.wolf.radius + 20.0) continue;
          if (norm2(pos[0] - this.sheep.pos[0], pos[1] - this.sheep.pos[1]) <= radius + this.sheep.radius + 20.0) continue;
          if (obstacles.some((obs) => norm2(pos[0] - obs.pos[0], pos[1] - obs.pos[1]) <= radius + obs.radius + 8.0)) continue;
          obstacles.push(new Entity(pos[0], pos[1], radius, 0, `obstacle_${idx}`));
          break;
        }
      }
      return obstacles;
    }
  }

  function normalizeConfig(config) {
    const envConfig = { ...DEFAULT_ENV_CONFIG, ...(config.env_config || {}) };
    const obsConfig = { ...DEFAULT_OBS_CONFIG, ...(config.obs_config || {}) };
    obsConfig.ray_count = Math.max(1, Math.trunc(Number(obsConfig.ray_count)));
    obsConfig.fov_sector_count = Math.max(1, Math.trunc(Number(obsConfig.fov_sector_count)));
    obsConfig.fov_samples_per_sector = Math.max(1, Math.trunc(Number(obsConfig.fov_samples_per_sector)));
    obsConfig.token_feature_dim = 8;
    obsConfig.token_count = 3 + obsConfig.ray_count + obsConfig.fov_sector_count;
    const rewardConfig = { ...DEFAULT_REWARD_CONFIG, ...(config.reward_config || {}) };
    return {
      mode: config.mode || "human-wolf",
      wolf_source: config.wolf_source || "checkpoint",
      sheep_source: config.sheep_source || "checkpoint",
      wolf_checkpoint: config.wolf_checkpoint || "",
      sheep_checkpoint: config.sheep_checkpoint || "",
      backend: config.backend || "python",
      native_env_threads: Math.max(1, Math.trunc(Number(config.native_env_threads || 1))),
      device: config.device || "auto",
      fps: clampInt(config.fps ?? 60, 5, 240),
      reset_delay_frames: Math.max(0, Math.trunc(Number(config.reset_delay_frames ?? 45))),
      show_rays: Boolean(config.show_rays),
      show_trails: Boolean(config.show_trails),
      trail_length: Math.max(2, Math.trunc(Number(config.trail_length ?? 44))),
      seed: Math.trunc(Number(config.seed ?? envConfig.seed ?? 42)),
      map_json: config.map_json || "",
      env_config: coerceNumericObject(envConfig),
      obs_config: coerceNumericObject(obsConfig),
      reward_config: coerceNumericObject(rewardConfig),
    };
  }

  function coerceNumericObject(obj) {
    const result = {};
    for (const [key, value] of Object.entries(obj)) {
      if (value === null || value === undefined || Array.isArray(value) || typeof value === "object") {
        result[key] = clonePlain(value);
      } else if (typeof value === "boolean") {
        result[key] = value;
      } else if (value === "") {
        result[key] = value;
      } else {
        const num = Number(value);
        result[key] = Number.isFinite(num) ? num : value;
      }
    }
    return result;
  }

  function actionVec(value) {
    const source = Array.isArray(value) || value instanceof Float32Array ? value : [];
    let x = Number(source[0] ?? 0);
    let y = Number(source[1] ?? 0);
    x = Number.isFinite(x) ? x : x > 0 ? 1 : -1;
    y = Number.isFinite(y) ? y : y > 0 ? 1 : -1;
    const norm = norm2(x, y);
    if (norm > 1.0 && norm > 1e-8) {
      x /= norm;
      y /= norm;
    }
    return [x, y].slice(0, ACTION_DIM);
  }

  function actionToAccel(action, maxAccel) {
    const vec = actionVec(action);
    return [vec[0] * Number(maxAccel), vec[1] * Number(maxAccel)];
  }

  function moveEntity(entity, accel, cfg) {
    entity.vel[0] *= 1.0 - Number(cfg.natural_speed_decay);
    entity.vel[1] *= 1.0 - Number(cfg.natural_speed_decay);
    entity.vel[0] += Number(accel[0]);
    entity.vel[1] += Number(accel[1]);

    const speed = norm2(entity.vel[0], entity.vel[1]);
    if (speed > entity.max_speed && speed > 1e-8) {
      entity.vel[0] = (entity.vel[0] / speed) * entity.max_speed;
      entity.vel[1] = (entity.vel[1] / speed) * entity.max_speed;
    }

    entity.pos[0] += entity.vel[0];
    entity.pos[1] += entity.vel[1];

    const minX = entity.radius;
    const maxX = Number(cfg.width) - entity.radius;
    const minY = entity.radius;
    const maxY = Number(cfg.height) - entity.radius;

    const bounce = collisionBounce(cfg);
    const xReflection = reflectAxisPosition(entity.pos[0], entity.vel[0], minX, maxX, bounce);
    const yReflection = reflectAxisPosition(entity.pos[1], entity.vel[1], minY, maxY, bounce);
    entity.pos[0] = xReflection.pos;
    entity.vel[0] = xReflection.vel;
    entity.pos[1] = yReflection.pos;
    entity.vel[1] = yReflection.vel;
    const hitBoundary = xReflection.hit || yReflection.hit;
    const boundaryRadialSpeedSq = xReflection.crashSpeedSq + yReflection.crashSpeedSq;

    return { crashed: hitBoundary, crashSpeed: Math.sqrt(boundaryRadialSpeedSq) };
  }

  function collisionBounce(cfg) {
    return clamp(Number(cfg.collision_bounce || 0), 0, 1);
  }

  function reflectAxisPosition(pos, vel, low, high, bounce) {
    if (low >= high) return { pos: low, vel: 0, hit: pos <= low || pos >= high, crashSpeedSq: Math.abs(vel) };
    if (bounce <= 1e-8) {
      if (pos <= low) return { pos: low, vel: vel < 0 ? 0 : vel, hit: true, crashSpeedSq: vel < 0 ? vel * vel : 0 };
      if (pos >= high) return { pos: high, vel: vel > 0 ? 0 : vel, hit: true, crashSpeedSq: vel > 0 ? vel * vel : 0 };
      return { pos, vel, hit: false, crashSpeedSq: 0 };
    }

    let reflectedPos = Number(pos);
    let reflectedVel = Number(vel);
    let hit = false;
    let crashSpeedSq = 0;
    for (let idx = 0; idx < 8; idx += 1) {
      if (reflectedPos < low) {
        hit = true;
        if (reflectedVel < 0) {
          crashSpeedSq += reflectedVel * reflectedVel;
          reflectedVel = -reflectedVel * bounce;
        }
        reflectedPos = low + (low - reflectedPos);
      } else if (reflectedPos > high) {
        hit = true;
        if (reflectedVel > 0) {
          crashSpeedSq += reflectedVel * reflectedVel;
          reflectedVel = -reflectedVel * bounce;
        }
        reflectedPos = high - (reflectedPos - high);
      } else {
        break;
      }
    }

    if (reflectedPos < low || reflectedPos > high) {
      const span = high - low;
      const period = 2 * span;
      let offset = (reflectedPos - low) % period;
      if (offset < 0) offset += period;
      reflectedPos = low + (offset <= span ? offset : period - offset);
      reflectedVel = clamp(reflectedVel, -Math.abs(vel), Math.abs(vel));
    }

    if (reflectedPos <= low) {
      reflectedPos = low;
      if (reflectedVel < 0) {
        crashSpeedSq += reflectedVel * reflectedVel;
        reflectedVel = -reflectedVel * bounce;
      }
      hit = true;
    } else if (reflectedPos >= high) {
      reflectedPos = high;
      if (reflectedVel > 0) {
        crashSpeedSq += reflectedVel * reflectedVel;
        reflectedVel = -reflectedVel * bounce;
      }
      hit = true;
    }

    return { pos: reflectedPos, vel: reflectedVel, hit, crashSpeedSq };
  }

  function entitiesCollide(a, b) {
    return norm2(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]) <= a.radius + b.radius;
  }

  function sweptEntitiesCollide(aStart, aEnd, aRadius, bStart, bEnd, bRadius) {
    const relStartX = bStart[0] - aStart[0];
    const relStartY = bStart[1] - aStart[1];
    const relEndX = bEnd[0] - aEnd[0];
    const relEndY = bEnd[1] - aEnd[1];
    const relDeltaX = relEndX - relStartX;
    const relDeltaY = relEndY - relStartY;
    const radiusSum = Number(aRadius) + Number(bRadius);
    const deltaNormSq = dot2(relDeltaX, relDeltaY, relDeltaX, relDeltaY);
    let minDist = 0;
    if (deltaNormSq <= 1e-8) {
      minDist = norm2(relStartX, relStartY);
    } else {
      const t = clamp(-dot2(relStartX, relStartY, relDeltaX, relDeltaY) / deltaNormSq, 0, 1);
      minDist = norm2(relStartX + t * relDeltaX, relStartY + t * relDeltaY);
    }
    return minDist <= radiusSum;
  }

  function resolveCircleCollision(entity, obstacle, cfg) {
    let diffX = entity.pos[0] - obstacle.pos[0];
    let diffY = entity.pos[1] - obstacle.pos[1];
    let dist = norm2(diffX, diffY);
    const minDist = entity.radius + obstacle.radius;
    if (dist >= minDist) return { crashed: false, crashSpeed: 0 };
    if (dist < 1e-8) {
      diffX = 1.0;
      diffY = 0.0;
      dist = 1.0;
    }
    const normalX = diffX / dist;
    const normalY = diffY / dist;
    const velocityTowardsObstacle = dot2(entity.vel[0], entity.vel[1], normalX, normalY);
    const radialSpeed = Math.max(0.0, -velocityTowardsObstacle);
    entity.pos[0] += normalX * (minDist - dist);
    entity.pos[1] += normalY * (minDist - dist);
    if (velocityTowardsObstacle < 0.0) {
      const impulse = (1.0 + collisionBounce(cfg)) * velocityTowardsObstacle;
      entity.vel[0] -= impulse * normalX;
      entity.vel[1] -= impulse * normalY;
    }
    return { crashed: true, crashSpeed: radialSpeed };
  }

  function computeRewards(events, cfg) {
    const prevDist = Number(events.prev_norm_dist);
    const nextDist = Number(events.next_norm_dist);
    const prevRawDist = Number(events.prev_dist ?? prevDist);
    const nextRawDist = Number(events.next_dist ?? nextDist);
    const catchRadius = Number(events.catch_radius ?? 0);
    const prevClearance = Number(events.prev_sheep_clearance ?? 0);
    const nextClearance = Number(events.next_sheep_clearance ?? 0);
    const nextWolfWallClearance = Number(events.next_wolf_wall_clearance ?? Infinity);
    const nextSheepWallClearance = Number(events.next_sheep_wall_clearance ?? Infinity);
    const caught = Boolean(events.caught);
    const timeout = Boolean(events.timeout);
    const wolfCrashed = Boolean(events.wolf_crashed);
    const sheepCrashed = Boolean(events.sheep_crashed);
    const wolfCrashSpeed = Number(events.wolf_crash_speed ?? (wolfCrashed ? 1 : 0));
    const sheepCrashSpeed = Number(events.sheep_crash_speed ?? (sheepCrashed ? 1 : 0));

    let wolfReward = Number(cfg.wolf_alive_penalty);
    let sheepReward = Number(cfg.sheep_alive_reward);
    wolfReward += Number(cfg.wolf_distance_coef) * (prevDist - nextDist);
    if (catchRadius > 0.0) {
      const prevNear = nearCatchPotential(prevRawDist, catchRadius, Number(cfg.wolf_near_distance_range), Number(cfg.wolf_near_distance_power));
      const nextNear = nearCatchPotential(nextRawDist, catchRadius, Number(cfg.wolf_near_distance_range), Number(cfg.wolf_near_distance_power));
      wolfReward += Number(cfg.wolf_near_distance_coef) * (nextNear - prevNear);
    }
    sheepReward += Number(cfg.sheep_distance_coef) * (nextDist - prevDist);
    if (catchRadius > 0.0) {
      const prevDanger = nearCatchPotential(prevRawDist, catchRadius, Number(cfg.sheep_near_danger_range), Number(cfg.sheep_near_danger_power));
      const nextDanger = nearCatchPotential(nextRawDist, catchRadius, Number(cfg.sheep_near_danger_range), Number(cfg.sheep_near_danger_power));
      sheepReward += Number(cfg.sheep_near_danger_coef) * (prevDanger - nextDanger);
    }
    sheepReward += Number(cfg.sheep_clearance_coef) * (nextClearance - prevClearance);
    wolfReward +=
      Number(cfg.wolf_wall_stick_penalty) *
      wallStickPotential(nextWolfWallClearance, Number(cfg.wall_stick_penalty_range), Number(cfg.wall_stick_penalty_power));
    sheepReward +=
      Number(cfg.sheep_wall_stick_penalty) *
      wallStickPotential(nextSheepWallClearance, Number(cfg.wall_stick_penalty_range), Number(cfg.wall_stick_penalty_power));
    if (wolfCrashed) wolfReward += Number(cfg.wolf_crash_penalty) * Math.max(0.0, wolfCrashSpeed);
    if (sheepCrashed) sheepReward += Number(cfg.sheep_crash_penalty) * Math.max(0.0, sheepCrashSpeed);
    if (caught) {
      wolfReward += Number(cfg.catch_reward);
      sheepReward += Number(cfg.sheep_die_penalty);
    } else if (timeout) {
      wolfReward += Number(cfg.wolf_timeout_penalty);
      sheepReward += Number(cfg.escape_reward);
    }
    return { wolf: wolfReward, sheep: sheepReward };
  }

  function nearCatchPotential(distance, catchRadius, nearRange, power) {
    if (nearRange <= 1e-8) return 0.0;
    const gap = Math.max(0.0, Number(distance) - Number(catchRadius));
    const closeness = clamp(1.0 - gap / Number(nearRange), 0.0, 1.0);
    return Math.pow(closeness, Math.max(1.0, Number(power)));
  }

  function wallStickPotential(clearance, penaltyRange, power) {
    if (penaltyRange <= 1e-8) return 0.0;
    const closeness = clamp(1.0 - Number(clearance) / Number(penaltyRange), 0.0, 1.0);
    return Math.pow(closeness, Math.max(1.0, Number(power)));
  }

  function writeToken(out, tokenIndex, values) {
    const offset = tokenIndex * 8;
    for (let idx = 0; idx < 8; idx += 1) out[offset + idx] = Number(values[idx] ?? 0);
  }

  function pointToXY(value, label) {
    if (Array.isArray(value)) {
      if (value.length < 2) throw new Error(`${label} must contain at least two values`);
      return [Number(value[0]), Number(value[1])];
    }
    if (typeof value === "object" && value !== null) {
      if (!("x" in value) || !("y" in value)) throw new Error(`${label} must include x and y`);
      return [Number(value.x), Number(value.y)];
    }
    throw new Error(`${label} must be a point`);
  }

  function obstacleToDict(value, label) {
    if (Array.isArray(value)) {
      if (value.length < 3) throw new Error(`${label} must contain x, y, radius`);
      return { x: Number(value[0]), y: Number(value[1]), radius: Number(value[2]) };
    }
    if (typeof value === "object" && value !== null) {
      const radius = value.radius ?? value.r;
      if (!("x" in value) || !("y" in value) || radius === undefined) throw new Error(`${label} must include x, y, radius`);
      return { x: Number(value.x), y: Number(value.y), radius: Number(radius) };
    }
    throw new Error(`${label} must be an obstacle`);
  }

  function actorLabel(isPlayer, checkpointPath, source) {
    if (isPlayer) return "human";
    if (source === "rule") return "rule";
    if (source === "random") return "random";
    if (checkpointPath) return `AI: ${String(checkpointPath).split(/[\\/]/).pop()}`;
    return "random AI";
  }

  function formatAction(action) {
    const vec = actionVec(action);
    return `[${vec[0].toFixed(2)}, ${vec[1].toFixed(2)}]`;
  }

  function clonePlain(value) {
    if (value === null || value === undefined) return value;
    return JSON.parse(JSON.stringify(value));
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, Number(value)));
  }

  function clampInt(value, low, high) {
    return Math.max(low, Math.min(high, Math.trunc(Number(value))));
  }

  function clipUnit(value) {
    return clamp(value, -1.0, 1.0);
  }

  function safeNorm(value, scale) {
    return Number(value) / Math.max(1e-6, Number(scale));
  }

  function norm2(x, y) {
    return Math.hypot(Number(x), Number(y));
  }

  function dot2(ax, ay, bx, by) {
    return Number(ax) * Number(bx) + Number(ay) * Number(by);
  }

  window.WvsLocalEnv = LocalWolfSheepEnv;
})();
