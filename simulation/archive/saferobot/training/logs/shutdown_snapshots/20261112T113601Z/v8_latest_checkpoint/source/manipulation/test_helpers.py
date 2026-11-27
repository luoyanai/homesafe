"""CPU checks for reward predicates and frame-invariant observations."""
import unittest
import torch

from .joint_mapping import ALL_43,control_partition
from .observations import relative_bottle_features,quat_apply_wxyz
from .rewards import assigned_bottle_grasp_flags,dual_place_success,table_support_flags
from .feedback import ApproachBottleTracker,CartesianPI,JointServoIntegral
from .grasp_frames import normalize_grasp_offsets,seed_grasp_offsets
from .validate_seed import assess_rollout,stage0_success_condition


class ManipulationHelpersTest(unittest.TestCase):
    def test_runtime_stage0_predicate_requires_true_dual_unsupported_lift(self):
        import numpy as np
        baseline=np.array([.8854,.8854])
        pose=np.array([[.46,.16,.9954,1.,0,0,0],[.46,-.16,.9954,1.,0,0,0]])
        record={'bottle_pose_w':pose,'grasp_flags':np.array([True,True]),'table_support':np.array([False,False])}
        self.assertTrue(stage0_success_condition(record,baseline))
        record['table_support'][0]=True
        self.assertFalse(stage0_success_condition(record,baseline))
        record['table_support'][0]=False
        record['grasp_flags'][1]=False
        self.assertFalse(stage0_success_condition(record,baseline))
        record['grasp_flags'][1]=True
        record['bottle_pose_w'][1,2]-=.02
        self.assertFalse(stage0_success_condition(record,baseline))

    def test_joint_servo_integral_compensates_mixed_direction_static_load(self):
        import numpy as np
        names=[f'arm_{index}' for index in range(14)]
        controller=JointServoIntegral(names,np.full(14,-2.),np.full(14,2.))
        nominal=np.linspace(-.5,.5,14)
        droop=np.linspace(-.075,.075,14)
        actual=nominal-droop
        for _ in range(160):
            command=controller.update(nominal,actual,.1,applied_torque=100*droop,effort_limits=np.full(14,25.))
            actual+=.6*(command-droop-actual)
        self.assertLess(abs(actual-nominal).max(),1.e-5)
        self.assertLess(abs(controller.bias-droop).max(),1.e-5)
        self.assertLessEqual(abs(controller.bias).max(),.15)

    def test_joint_servo_integral_respects_hard_limits_and_effort_anti_windup(self):
        import numpy as np
        controller=JointServoIntegral(['test'],[-1.],[1.])
        for _ in range(100):command=controller.update([.99],[.5],.1)
        self.assertLessEqual(command[0],1.)
        self.assertAlmostEqual(controller.bias[0],.01)
        controller=JointServoIntegral(['test'],[-1.],[1.])
        controller.update([.5],[0.],.1,applied_torque=[25.],effort_limits=[25.])
        self.assertEqual(controller.bias[0],0.)
        self.assertTrue(controller.torque_blocked[0])
        controller.update([0.],[.5],.1,applied_torque=[25.],effort_limits=[25.])
        self.assertLess(controller.bias[0],0.)
        self.assertFalse(controller.torque_blocked[0])

    def test_grasp_frame_calibration_is_explicit_and_default_is_not_mutated(self):
        original=normalize_grasp_offsets()
        calibrated={'grasp_offsets_palm_m':{'left':[.1113,-.0693,-.002],'right':[.1113,.0693,-.002]}}
        self.assertEqual(seed_grasp_offsets(calibrated)['left'],[.1113,-.0693,-.002])
        original['left'][0]=0.
        self.assertEqual(seed_grasp_offsets({})['left'],[.125,-.04,0.])
        with self.assertRaises(ValueError):normalize_grasp_offsets({'left':[0,0,0]})

    def test_bottle_tracker_is_rate_limited_and_does_not_chase_dropped_bottles(self):
        import numpy as np
        anchor=np.array([[.46,.16,.8844],[.46,-.16,.8844]])
        tracker=ApproachBottleTracker(anchor)
        measured=anchor+np.array([[.03,0,0],[0,-.02,0]])
        tracked=tracker.update(measured,np.zeros((2,3)),[1.,1.],[False,False],[True,True],.1)
        self.assertLessEqual(np.linalg.norm(tracked-anchor,axis=-1).max(),.001501)
        before=tracked.copy();fallen=anchor.copy();fallen[:,2]-=.3
        tracker.update(fallen,np.zeros((2,3)),[1.,1.],[True,True],[False,False],1.)
        self.assertTrue(np.allclose(tracker.centers,before))

    def test_stage0_terminal_hold_and_contact_classification(self):
        import numpy as np
        initial=np.array([[.46,.16,.8844],[.46,-.16,.8844]])
        root=np.zeros(13);root[2]=.73;root[3]=1.
        records=[]
        for phase in ['pregrasp','approach','close']+['lift']*10:
            elevated=phase=='lift'
            pose=np.concatenate([initial+([0,0,.12] if elevated else [0,0,0]),np.tile([1.,0,0,0],(2,1))],axis=-1)
            records.append(dict(phase=phase,holding=True,bottle_pose_w=pose,grasp_flags=np.array([elevated,elevated]),
                table_support=np.array([not elevated,not elevated]),bottle_lin_vel_w=np.zeros((2,3)),
                bottle_ang_vel_w=np.zeros((2,3)),root_state_w=root.copy(),base_tilt_deg=0.,
                robot_table_forces_w=np.array([[0,0,100.],[0,0,100.],[0,0,0.]]),action=np.zeros((1,35))))
        completed=['pregrasp','approach','close','lift']
        body_names=['left_hand_palm_link','left_ankle_roll_link','left_wrist_roll_link']
        assess=lambda:assess_rollout(records,initial,.1,completed,body_names,'lift')
        self.assertTrue(assess()['demonstration_eligible'])
        records[-1]['grasp_flags'][0]=False
        self.assertFalse(assess()['demonstration_eligible'])
        records[-1]['grasp_flags'][0]=True
        records[-1]['robot_table_forces_w'][2,2]=41.
        self.assertFalse(assess()['demonstration_eligible'])

    def test_cartesian_feedback_compensates_constant_motor_droop(self):
        import numpy as np
        feedback=CartesianPI()
        goal=np.zeros((2,3))
        droop=np.array([[0.,0.,.05],[0.,0.,.045]])
        actual=goal-droop
        for _ in range(120):
            command=feedback.update(goal,actual,.1)
            actual=command-droop
        self.assertLess(np.linalg.norm(actual-goal,axis=-1).max(),1.e-4)
        self.assertLessEqual(np.linalg.norm(feedback.integral,axis=-1).max(),.06)

    def test_cartesian_feedback_bounds_and_unreachable_anti_windup(self):
        import numpy as np
        feedback=CartesianPI()
        goal=np.ones((2,3))*10
        before=feedback.integral.copy()
        command=feedback.update(goal,np.zeros((2,3)),1.)
        self.assertLessEqual(np.linalg.norm(command-goal,axis=-1).max(),.080001)
        feedback.reject_unreachable([False,True])
        self.assertTrue(np.allclose(feedback.integral[0],before[0]))
        self.assertGreater(np.linalg.norm(feedback.integral[1]),0.)

    def test_named_partition_and_missing_joint(self):
        groups=control_partition(list(reversed(ALL_43)))
        self.assertEqual(len(groups['lower_indices']),12)
        self.assertEqual(len(groups['upper_indices']),31)
        self.assertFalse(set(groups['lower_indices']) & set(groups['upper_indices']))
        with self.assertRaises(ValueError):
            control_partition(list(ALL_43[:-1]))

    def test_opposing_contact_required(self):
        forces=torch.zeros(1,2,3,3)
        forces[...,1:,0]=1
        self.assertFalse(assigned_bottle_grasp_flags(forces).any())
        forces[...,0,0]=1
        self.assertTrue(assigned_bottle_grasp_flags(forces).all())

    def test_placement_requires_both_supported_released_and_stationary(self):
        p=torch.tensor([[[.4,.2,.8844],[.4,-.2,.8844]]])
        q=torch.tensor([[[1.,0,0,0],[1.,0,0,0]]])
        zero=torch.zeros_like(p);free=torch.zeros(1,2,dtype=torch.bool)
        supported=torch.ones(1,2,dtype=torch.bool)
        success=lambda pos=p,vel=zero,grip=free,support=supported: dual_place_success(pos,q,vel,zero,p,grip,support)
        self.assertTrue(success().all())
        unsupported=supported.clone();unsupported[0,0]=False
        self.assertFalse(success(support=unsupported).any())
        held=free.clone();held[0,1]=True
        self.assertFalse(success(grip=held).any())
        moving=zero.clone();moving[0,1,0]=.10
        self.assertFalse(success(vel=moving).any())
        misplaced=p.clone();misplaced[0,1,0]+=.15
        self.assertFalse(success(pos=misplaced).any())
        forces=zero.clone();forces[...,0]=5
        self.assertFalse(table_support_flags(forces).any())
        forces[...,2]=4.4
        self.assertTrue(table_support_flags(forces).all())

    def test_observation_invariance_to_common_heading_and_translation(self):
        root=torch.zeros(1,3)
        q=torch.tensor([[1.,0,0,0]])
        bottles=torch.tensor([[[.46,.16,.15],[.46,-.16,.15]]])
        grasps=bottles-.02
        bq=q[:,None,:].expand(1,2,4).clone()
        velocities=torch.tensor([[[.1,0,0],[0,.1,0]]])
        goals=bottles+.1
        before=relative_bottle_features(root,q,grasps,bottles,bq,velocities,goals)
        yaw=torch.tensor([[2**-.5,0,0,2**-.5]])
        rotate=lambda x:quat_apply_wxyz(yaw[:,None,:],x)
        shift=torch.tensor([[[2.,3.,0.]]])
        after=relative_bottle_features(shift[:,0,:],yaw,rotate(grasps)+shift,
                                      rotate(bottles)+shift,yaw[:,None,:].expand(1,2,4),
                                      rotate(velocities),rotate(goals)+shift)
        self.assertEqual(tuple(before.shape),(1,30))
        self.assertTrue(torch.allclose(before,after,atol=1e-6))


if __name__=='__main__':unittest.main()
