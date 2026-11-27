import unittest
from types import SimpleNamespace

import torch
from safety_recovery.adaptive_support import measured_support,update_support_history
from safety_recovery.controller_configuration import (
    validate_controller_configuration, restore_controller_configuration,
    serialize_controller_configuration)
from safety_recovery.support_recovery_feedback import SupportRecoveryFeedback


class AdaptiveSupportTests(unittest.TestCase):
    def test_calm_single_foot_dropout_debounce_and_real_danger(self):
        def run(forces, *, adaptive=True, ticks=1, speed=0.):
            h=SupportRecoveryFeedback(1,enabled=True,smooth_release=True,adaptive_release=adaptive)
            h.stage[:]=2
            x=dict(dt=.02,foot_force_N=torch.tensor([forces]),hand_force_N=torch.zeros(1,2),
                palm_z_m=torch.ones(1,2),torso_up=torch.ones(1),
                base_speed_m_s=torch.full((1,),speed),angular_speed_rad_s=torch.zeros(1),
                floor_command_norm_m_s=torch.zeros(1),table_top_m=.8,
                failure=torch.zeros(1,dtype=torch.bool),table_bimanual_seen=torch.ones(1,dtype=torch.bool))
            for _ in range(ticks):h.update(**x)
            return h,x
        h,x=run([158.,5.8]);self.assertEqual(h.stage.item(),2)
        x['foot_force_N'][:]=180.;h.update(**x)
        self.assertEqual(h.stage.item(),2);self.assertEqual(h.foot_unstable_s.item(),0.)
        h,_=run([158.,5.8],ticks=3);self.assertEqual(h.stage.item(),0)
        for f,v in [([0.,0.],0.),([50.,0.],0.),([158.,5.8],.19)]:
            h,_=run(f,speed=v);self.assertEqual(h.stage.item(),0)
        h,_=run([158.,5.8],adaptive=False);self.assertEqual(h.stage.item(),0)
        h,_=run([158.,5.8]);h.reset(torch.tensor([0]));self.assertEqual(h.foot_unstable_s.item(),0.)

    def test_unloaded_unused_hand_may_clear_outside(self):
        h=SupportRecoveryFeedback(1,enabled=True,smooth_release=True)
        x=dict(dt=.02,foot_force_N=torch.full((1,2),80.),
               hand_force_N=torch.tensor([[0.,20.]]),palm_z_m=torch.tensor([[.85,.80]]),
               torso_up=torch.ones(1),base_speed_m_s=torch.zeros(1),
               angular_speed_rad_s=torch.zeros(1),floor_command_norm_m_s=torch.zeros(1),
               table_top_m=.8,failure=torch.zeros(1,dtype=torch.bool),
               table_bimanual_seen=torch.ones(1,dtype=torch.bool),
               adaptive_clearance=torch.tensor([[True,False]]))
        for _ in range(16):h.update(**x)
        self.assertEqual(h.stage.item(),1)
        for _ in range(20):h.update(**x)
        self.assertEqual(h.stage.item(),1) # Loaded hand cannot skip unloading.
        x['hand_force_N'].zero_();x['adaptive_clearance'][:]=True
        for _ in range(8):h.update(**x)
        self.assertEqual(h.stage.item(),2)
        self.assertFalse(h.bimanual_seen.item())

    def test_real_load_and_default_legacy(self):
        f = torch.tensor([[0.,0.],[0.,13.],[13.,0.],[13.,13.],[12.,12.]])
        self.assertEqual(measured_support(f).tolist(),[False,False,False,True,False])
        self.assertEqual(measured_support(f,adaptive=True).tolist(),[False,True,True,True,False])

    def test_duration_not_shortened(self):
        t=torch.zeros(1)
        for _ in range(5): t += .02
        self.assertFalse(bool(t >= .12-1e-6))
        t += .02
        self.assertTrue(bool(t >= .12-1e-6))

    def test_same_hand_and_subset_duration(self):
        t=torch.zeros(2,2);seen=torch.zeros(2,2,dtype=torch.bool)
        for i in range(6):
            f=torch.tensor([[13.,0.] if i%2 else [0.,13.],[0.,13.]])
            result=update_support_history(f,t,seen,.02)
        self.assertEqual(result.tolist(),[False,True])
        self.assertEqual(seen.tolist(),[[False,False],[False,True]])
        update_support_history(torch.zeros(2,2),t,seen,.02)
        self.assertTrue(bool(seen[1,1]));self.assertEqual(t.sum(),0.)

    def test_explicit_configuration_roundtrip(self):
        legacy=dict(physics_substeps=8,position_first_support=True,
                    support_body_target_x=1.5,chair_max_joint_velocity=100.,
                    physics_dt_s=.0025,decimation=8,recovery_feedback=True,
                    recovery_time_limit_s=20.,bounded_arm_reference=True,
                    smooth_support_release=True)
        cfg=SimpleNamespace(sim=SimpleNamespace())
        restore_controller_configuration(cfg,{'controller_configuration':legacy})
        self.assertFalse(cfg.adaptive_support_recovery)
        self.assertEqual(serialize_controller_configuration(cfg),legacy)
        new=dict(legacy,adaptive_support_recovery=True)
        restore_controller_configuration(cfg,{'controller_configuration':new})
        self.assertEqual(serialize_controller_configuration(cfg),new)
        with self.assertRaises(ValueError):
            validate_controller_configuration(dict(new,smooth_support_release=False))


if __name__=='__main__':unittest.main()
