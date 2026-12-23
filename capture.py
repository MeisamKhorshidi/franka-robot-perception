"""Re-render saved scene states with MuJoCo RGB-D cameras.

Default benchmark uses the recorded observations and requires no GL context.
This optional script recreates the same scene and static observations rather
than re-running the manipulation controller.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from geometry import intrinsics, wrist_pose

HERE=Path(__file__).resolve().parent
WIDTH, HEIGHT, FOVY = 640, 480, 50.
CAMERA="agentview"
CAMERA_POS=np.array([1.12,-.65,.85])
LOOK_AT=np.array([.48,.05,.40])
TABLE_HEIGHT, TABLE_THICKNESS, CUBE_SIZE = .35,.05,.05
CUBE_X,CUBE_Y=.5545,0.


def camera_axes(position,target):
    forward=target-position
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.])
    if np.linalg.norm(right)<1e-8:
        raise ValueError("Viewing direction parallel to vertical up")
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    return right,up


def build_model(arm_xml=None, hand_xml=None):
    if arm_xml is None or hand_xml is None:
        import mujoco_menagerie as mm
        arm_xml=arm_xml or mm.get("franka_fr3").path()/"scene.xml"
        hand_xml=hand_xml or mm.get("franka_emika_panda").path()/"hand.xml"
    spec=mujoco.MjSpec.from_file(str(arm_xml))
    hand=mujoco.MjSpec.from_file(str(hand_xml))
    spec.attach(hand,site=spec.site("attachment_site"),prefix="grip_")
    spec.body("grip_hand").add_site(name="grasp_tcp",pos=[0,0,.103],
                                    size=[.008]*3,rgba=[.1,1,.1,1])
    box=mujoco.mjtGeom.mjGEOM_BOX
    spec.worldbody.add_geom(name="tabletop",type=box,
        pos=[CUBE_X,CUBE_Y,TABLE_HEIGHT-TABLE_THICKNESS/2],
        size=[.22,.22,TABLE_THICKNESS/2],rgba=[.55,.55,.55,1],
        friction=[.8,.005,.0001],condim=3,contype=1,conaffinity=1)
    leg_height=TABLE_HEIGHT-TABLE_THICKNESS
    for i,dx in enumerate([-.18,.18]):
        for j,dy in enumerate([-.18,.18]):
            spec.worldbody.add_geom(name=f"table_leg_{i}_{j}",type=box,
                pos=[CUBE_X+dx,CUBE_Y+dy,leg_height/2],
                size=[.025,.025,leg_height/2],rgba=[.35,.35,.35,1],contype=1,conaffinity=1)
    cube=spec.worldbody.add_body(name="cube",
        pos=[CUBE_X,CUBE_Y,TABLE_HEIGHT+CUBE_SIZE/2+.08])
    cube.add_joint(name="cube_free",type=mujoco.mjtJoint.mjJNT_FREE)
    cube.add_geom(name="cube_geom",type=box,size=[CUBE_SIZE/2]*3,mass=.1,
                  rgba=[.9,.35,.1,1],friction=[.8,.005,.0001],condim=3,contype=1,conaffinity=1)
    right,up=camera_axes(CAMERA_POS,LOOK_AT)
    spec.worldbody.add_camera(name=CAMERA,pos=CAMERA_POS.tolist(),
                             xyaxes=np.r_[right,up].tolist(),fovy=FOVY)
    model=spec.compile()
    if model.nq!=16 or model.cam_bodyid[model.camera(CAMERA).id]!=0:
        raise RuntimeError("Expected original 16-coordinate scene and fixed world camera")
    model.vis.global_.offwidth=max(WIDTH,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(HEIGHT,model.vis.global_.offheight)
    return model


def restore_state(model,data,qpos):
    if qpos.shape!=(model.nq,) or not np.all(np.isfinite(qpos)):
        raise ValueError("Invalid saved scene state")
    data.qpos[:]=qpos
    data.qvel[:]=0
    mujoco.mj_forward(model,data)


def capture_rgbd(renderer,data,options):
    renderer.disable_depth_rendering()
    renderer.update_scene(data,camera=CAMERA,scene_option=options)
    rgb=renderer.render().copy()
    renderer.enable_depth_rendering()
    try:
        renderer.update_scene(data,camera=CAMERA,scene_option=options)
        depth=renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    return rgb,depth


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE/"data")
    parser.add_argument("--out",type=Path,default=Path("runs/captured"))
    parser.add_argument("--arm-xml",type=Path)
    parser.add_argument("--hand-xml",type=Path)
    args=parser.parse_args()
    if args.out.resolve()==args.data.resolve():
        parser.error("Choose an output folder separate from recorded fixtures")
    args.out.mkdir(parents=True,exist_ok=True)
    model=build_model(args.arm_xml,args.hand_xml)
    data=mujoco.MjData(model)
    cam=model.camera(CAMERA).id
    site=model.site("grasp_tcp").id
    K=intrinsics(WIDTH,HEIGHT,model.cam_fovy[cam])
    options=mujoco.MjvOption()
    options.sitegroup[:]=0
    near=model.vis.map.znear*model.stat.extent
    far=model.vis.map.zfar*model.stat.extent
    with mujoco.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        with np.load(args.data/"fixed_rgbd.npz",allow_pickle=False) as saved:
            images, depths, truths=[],[],[]
            for state in saved["states"]:
                restore_state(model,data,state)
                rgb,depth=capture_rgbd(renderer,data,options)
                images.append(rgb);depths.append(depth);truths.append(data.geom("cube_geom").xpos.copy())
            depths=np.stack(depths)
            valid=np.isfinite(depths)&(depths>=near)&(depths<.999*far)
            np.savez_compressed(args.out/"fixed_rgbd.npz",names=saved["names"],states=saved["states"],
                rgb=np.stack(images),depth=depths,valid=valid,truth=np.stack(truths),
                K=K,position=data.cam_xpos[cam].copy(),
                rotation=data.cam_xmat[cam].reshape(3,3).copy(),far_background_m=far)
        with np.load(args.data/"wrist_rgbd.npz",allow_pickle=False) as saved:
            mount=saved["T_tc"]
            original_pos=model.cam_pos[cam].copy()
            original_quat=model.cam_quat[cam].copy()
            log={key:[] for key in ("external_rgb","external_depth","external_positions","external_rotations",
                                    "wrist_rgb","wrist_depth","wrist_positions","wrist_rotations",
                                    "tcp_positions","tcp_rotations")}
            for state in saved["states"]:
                restore_state(model,data,state)
                rgb,depth=capture_rgbd(renderer,data,options)
                values=(rgb,depth,data.cam_xpos[cam].copy(),data.cam_xmat[cam].reshape(3,3).copy())
                for key,value in zip(("external_rgb","external_depth","external_positions","external_rotations"),values):
                    log[key].append(value)
                p=data.site_xpos[site].copy();R=data.site_xmat[site].reshape(3,3).copy()
                log["tcp_positions"].append(p);log["tcp_rotations"].append(R)
                pose=wrist_pose(p,R,mount)
                q=np.zeros(4);mujoco.mju_mat2Quat(q,pose[:3,:3].copy().ravel())
                try:
                    model.cam_pos[cam]=pose[:3,3];model.cam_quat[cam]=q
                    mujoco.mj_forward(model,data)
                    rgb,depth=capture_rgbd(renderer,data,options)
                    values=(rgb,depth,data.cam_xpos[cam].copy(),data.cam_xmat[cam].reshape(3,3).copy())
                    for key,value in zip(("wrist_rgb","wrist_depth","wrist_positions","wrist_rotations"),values):
                        log[key].append(value)
                finally:
                    model.cam_pos[cam]=original_pos;model.cam_quat[cam]=original_quat
                    mujoco.mj_forward(model,data)
            np.savez_compressed(args.out/"wrist_rgbd.npz",**{k:np.stack(v) for k,v in log.items()},
                times=saved["times"],stage_names=saved["stage_names"],states=saved["states"],T_tc=mount)
    print("Re-rendered RGB-D fixtures in",args.out)


if __name__=="__main__":
    main()
