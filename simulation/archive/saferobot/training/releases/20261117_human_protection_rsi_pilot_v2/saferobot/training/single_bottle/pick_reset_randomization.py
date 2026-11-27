"""Reset-template randomization for natural Pick151/8; no physics setters.

Each clone owns an explicit Park--Miller integer RNG stream, initialized by
SHA256(seed, env_id). This state continues future reset draws, not a saved
rollout's physical trajectory. The original reset event remains the writer.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import math
import torch

STATE_SCHEMA = "right_pick_reset_randomization_v1"
ALGORITHM = "park_miller_48271_mod2147483647_sha256_env_seed_v1"
MODULUS = 2147483647
OFFSET_ORDER = ("robot_dx_m","robot_dy_m","robot_dyaw_rad","right_bottle_dx_m","right_bottle_dy_m")


@dataclass(frozen=True)
class PickResetConfig:
    seed: int = 0
    robot_xy_m: float = .01
    robot_yaw_deg: float = 1.
    right_bottle_xy_m: float = .005

    @classmethod
    def from_env(cls, cfg):
        return cls(**{name:getattr(cfg,"right_pick_reset_randomization_"+name,field.default)
                      for name,field in cls.__dataclass_fields__.items()})

    def validate(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Pick reset seed must be an explicit nonnegative int64")
        for value, bound in ((self.robot_xy_m,.01),(self.robot_yaw_deg,1.),(self.right_bottle_xy_m,.005)):
            if type(value) not in (int,float) or not math.isfinite(value) or not 0. <= value <= bound:
                raise ValueError("Pick reset bounds exceed the declared .01m/1deg/.005m distribution")


def tensor_hash(*tensors):
    digest=hashlib.sha256()
    for tensor in tensors:
        value=tensor.detach().cpu().contiguous()
        digest.update(str((str(value.dtype),tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class PickResetRandomization:
    def __init__(self, env):
        cfg=env.cfg
        if (not getattr(cfg,"right_pick_only",False) or cfg.right_policy_observation_dim!=151
                or cfg.right_policy_action_dim!=8 or getattr(cfg,"loaded_walk_conditional_reset",False)):
            raise ValueError("Initial randomization is restricted to natural Pick151/8")
        self.env,self.config,self.n=env,PickResetConfig.from_env(cfg),env.num_envs
        self.config.validate()
        self.robot,self.bottle=env.scene["robot"],env.scene["bottle_right"]
        self.nominal_robot=self.robot.data.default_root_state.detach().clone()
        self.nominal_bottle=self.bottle.data.default_root_state.detach().clone()
        for value in (self.nominal_robot,self.nominal_bottle):
            if value.shape!=(self.n,13) or not torch.isfinite(value).all():
                raise ValueError("Nominal reset root states must be finite [num_envs,13]")
        self.nominal_hash=tensor_hash(self.nominal_robot,self.nominal_bottle)
        self.rng=torch.tensor([int.from_bytes(hashlib.sha256(f"{self.config.seed}/{i}".encode()).digest()[:8],"little")%(MODULUS-1)+1
                               for i in range(self.n)],dtype=torch.int64)
        self.reset_counts=torch.zeros(self.n,dtype=torch.int64)
        self.last_offsets=torch.zeros(self.n,5,dtype=torch.float64)
        self.last_actual_robot=torch.zeros_like(self.nominal_robot)
        self.last_actual_bottle=torch.zeros_like(self.nominal_bottle)
        self.in_reset=False

    @contextmanager
    def templates(self, env_ids):
        if self.in_reset:raise RuntimeError("Pick reset template context is not reentrant")
        ids=torch.arange(self.n) if env_ids is None else torch.as_tensor(env_ids).detach().cpu()
        if ids.dtype not in (torch.int32,torch.int64):raise ValueError("Pick reset IDs must be integer indices")
        ids=ids.to(torch.int64)
        if ids.ndim!=1 or (ids<0).any() or (ids>=self.n).any() or ids.unique().numel()!=ids.numel():
            raise ValueError("Pick reset IDs must be unique valid clone indices")
        device_ids=ids.to(self.nominal_robot.device)
        defaults=(self.robot.data.default_root_state,self.bottle.data.default_root_state)
        saved=[value[device_ids].clone() for value in defaults]
        old_rng,old_count,old_offsets=self.rng[ids].clone(),self.reset_counts[ids].clone(),self.last_offsets[ids].clone()
        if (old_count==torch.iinfo(torch.int64).max).any():raise ValueError("Pick reset counter cannot overflow")
        state=old_rng.clone();draws=[]
        for _ in range(5):
            state=(state*48271)%MODULUS
            draws.append((state.to(torch.float64)-1.)/(MODULUS-1)*2.-1.)
        offsets=torch.stack(draws,-1)*torch.tensor((self.config.robot_xy_m,self.config.robot_xy_m,
            math.radians(self.config.robot_yaw_deg),self.config.right_bottle_xy_m,self.config.right_bottle_xy_m),dtype=torch.float64)
        robot=self.nominal_robot[device_ids].clone();bottle=self.nominal_bottle[device_ids].clone()
        delta=offsets.to(device=robot.device,dtype=robot.dtype)
        robot[:,:2]+=delta[:,:2];bottle[:,:2]+=delta[:,3:5]
        c,s=torch.cos(delta[:,2]/2),torch.sin(delta[:,2]/2);w,x,y,z=robot[:,3:7].clone().unbind(-1)
        robot[:,3:7]=torch.stack((c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w),-1)
        self.in_reset=True
        try:
            defaults[0][device_ids]=robot;defaults[1][device_ids]=bottle
            self.rng[ids]=state;self.reset_counts[ids]+=1;self.last_offsets[ids]=offsets
            yield
            self.last_actual_robot[device_ids]=self.robot.data.root_state_w[device_ids].detach()
            self.last_actual_bottle[device_ids]=self.bottle.data.root_state_w[device_ids].detach()
        except BaseException:
            self.rng[ids]=old_rng;self.reset_counts[ids]=old_count;self.last_offsets[ids]=old_offsets
            raise
        finally:
            defaults[0][device_ids]=saved[0];defaults[1][device_ids]=saved[1]
            self.in_reset=False

    def state_dict(self):
        if self.in_reset:raise RuntimeError("Cannot save a half-applied Pick reset")
        return {"schema":STATE_SCHEMA,"algorithm":ALGORITHM,"offset_order":OFFSET_ORDER,"num_envs":self.n,"config":asdict(self.config),
            "nominal_sha256":self.nominal_hash,"rng_state":self.rng.clone(),"reset_counts":self.reset_counts.clone(),
            "last_offsets":self.last_offsets.clone(),"last_actual_robot":self.last_actual_robot.detach().cpu().clone(),
            "last_actual_bottle":self.last_actual_bottle.detach().cpu().clone()}

    def load_state_dict(self, state):
        if self.in_reset:raise RuntimeError("Cannot restore during Pick reset")
        expected=self.state_dict()
        if not isinstance(state,dict) or set(state)!=set(expected):raise ValueError("Pick reset checkpoint schema mismatch")
        if type(state['num_envs']) is not int:raise ValueError("Pick reset environment count must be an integer")
        if not isinstance(state['config'],dict):raise ValueError("Pick reset configuration must be a mapping")
        PickResetConfig(**state['config']).validate()
        for key in ("schema","algorithm","offset_order","num_envs","config","nominal_sha256"):
            if state[key]!=expected[key]:raise ValueError(f"Pick reset checkpoint {key} mismatch")
        validated={}
        for key in ("rng_state","reset_counts","last_offsets","last_actual_robot","last_actual_bottle"):
            value=state[key]
            if not isinstance(value,torch.Tensor) or value.shape!=expected[key].shape or value.dtype!=expected[key].dtype:
                raise ValueError(f"Pick reset checkpoint {key} tensor mismatch")
            value=value.detach().cpu().clone()
            if not torch.isfinite(value).all():raise ValueError(f"Pick reset checkpoint {key} is nonfinite")
            validated[key]=value
        if (((validated['rng_state']<=0)|(validated['rng_state']>=MODULUS)).any()
                or ((validated['reset_counts']<0)|(validated['reset_counts']==torch.iinfo(torch.int64).max)).any()):
            raise ValueError("Pick reset RNG/count state is invalid")
        limits=validated['last_offsets'].new_tensor((self.config.robot_xy_m,self.config.robot_xy_m,
            math.radians(self.config.robot_yaw_deg),self.config.right_bottle_xy_m,self.config.right_bottle_xy_m))
        if (validated['last_offsets'].abs()>limits+1e-12).any():raise ValueError("Saved Pick reset offsets exceed distribution")
        self.rng.copy_(validated['rng_state']);self.reset_counts.copy_(validated['reset_counts']);self.last_offsets.copy_(validated['last_offsets'])
        self.last_actual_robot.copy_(validated['last_actual_robot']);self.last_actual_bottle.copy_(validated['last_actual_bottle'])
        return self.summary()

    def summary(self):
        return {"schema":STATE_SCHEMA,"algorithm":ALGORITHM,"offset_order":OFFSET_ORDER,"num_envs":self.n,"config":asdict(self.config),
            "nominal_sha256":self.nominal_hash,"rng_sha256":tensor_hash(self.rng),
            "reset_counts_sha256":tensor_hash(self.reset_counts),"reset_count_min":int(self.reset_counts.min()),
            "reset_count_max":int(self.reset_counts.max()),"scope":"Future per-env reset draws only; no restored physical rollout trajectory"}


def get_randomizer(env):
    if not getattr(env.cfg,"right_pick_reset_randomization_enabled",False):return None
    if not hasattr(env,"_pick_reset_randomization"):
        env._pick_reset_randomization=PickResetRandomization(env)
    return env._pick_reset_randomization


def prepare_training_reset_state(env, checkpoint=None):
    """Called after constructor, before RSL wrapper's first real reset."""
    randomizer=get_randomizer(env)
    if randomizer is None:return {"enabled":False}
    if randomizer.reset_counts.any():raise RuntimeError("Pick randomization sampled during construction before restore")
    if checkpoint is None:return {"restored":False,"reason":"Explicit fresh or actor-only initialization",**randomizer.summary()}
    loaded=torch.load(checkpoint,map_location="cpu",weights_only=False)
    infos=loaded.get("infos");del loaded
    if not isinstance(infos,dict) or STATE_SCHEMA not in infos:
        raise ValueError("Strict Pick reset resume requires saved per-env RNG/count state")
    result=randomizer.load_state_dict(infos[STATE_SCHEMA])
    return {"restored":True,"before_first_wrapper_reset":True,**result}


def install_checkpoint_save(runner, env):
    original_save=runner.save
    def save_with_reset_state(path, infos=None):
        if infos is not None and not isinstance(infos,dict):raise ValueError("Checkpoint infos must be a mapping or None")
        merged=dict(infos or {});merged[STATE_SCHEMA]=env.get_pick_reset_randomization_state()
        return original_save(path,infos=merged)
    runner.save=save_with_reset_state
