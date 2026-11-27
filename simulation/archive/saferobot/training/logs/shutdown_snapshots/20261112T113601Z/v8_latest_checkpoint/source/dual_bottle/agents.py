"""PPO config for the staged free-base dual-bottle baseline."""
from isaaclab.utils import configclass
from agile.rl_env.rsl_rl import RslRlOnPolicyRunnerCfg,RslRlPpoActorCriticCfg,RslRlPpoAlgorithmCfg


@configclass
class DualBottlePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env=32
    max_iterations=3000
    save_interval=100
    experiment_name='saferobot_dual_bottle_lift'
    empirical_normalization=True
    policy=RslRlPpoActorCriticCfg(init_noise_std=.5,actor_hidden_dims=[256,256,128],
        critic_hidden_dims=[256,256,128],activation='elu')
    algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,
        clip_param=.2,entropy_coef=.005,num_learning_epochs=5,num_mini_batches=4,
        learning_rate=3e-4,schedule='adaptive',gamma=.99,lam=.95,desired_kl=.01,max_grad_norm=1.)
