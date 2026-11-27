"""Independent, naturally initialized right-hand bottle task family."""


def register_envs():
    import gymnasium as gym
    for suffix, cfg in (("PickCarry", "RightBottlePickCarryEnvCfg"),
                        ("Pick", "RightBottlePickEnvCfg")):
        task = f"Saferobot-RightBottle-{suffix}-v0"
        if task not in gym.registry:
            gym.register(task, entry_point="single_bottle.env_cfg:SingleBottleRLEnv",
                         disable_env_checker=True, kwargs={
                "env_cfg_entry_point": f"single_bottle.env_cfg:{cfg}",
                "play_env_cfg_entry_point": f"single_bottle.env_cfg:{cfg}",
                "rsl_rl_cfg_entry_point": "single_bottle.env_cfg:RightBottlePPORunnerCfg"})
    task = "Saferobot-RightBottle-PickLoadedWalk-v0"
    if task not in gym.registry:
        gym.register(task, entry_point="single_bottle.loaded_walk_env_cfg:RightBottleLoadedWalkRLEnv",
                     disable_env_checker=True, kwargs={
            "env_cfg_entry_point": "single_bottle.loaded_walk_env_cfg:RightBottlePickLoadedWalkEnvCfg",
            "play_env_cfg_entry_point": "single_bottle.loaded_walk_env_cfg:RightBottlePickLoadedWalkEnvCfg",
            "rsl_rl_cfg_entry_point": "single_bottle.loaded_walk_env_cfg:RightBottleLoadedWalkPPORunnerCfg"})

