import argparse
import dataclasses
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image
from ml_collections import ConfigDict
from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config
from openpi_client.rolling_rtc_protocol import Request
from conf.server_conf import get_vla_server_config
from server.core.vla_server import VLAServer
from server.core.zmq_server import ZMQServer
from server.models.openpi.rolling_rtc_adapter import infer_rolling


def observation(obs):
    state = np.asarray(obs["state"], dtype=np.float32)
    if state.shape != (20,) or not np.isfinite(state).all():
        raise ValueError("Expected 20 finite G1 RAIL positions")
    prompt = obs["language"]
    if isinstance(prompt, (list, tuple)) and len(prompt) == 1:
        prompt = prompt[0]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected one nonempty task instruction")
    cameras = {}
    for key, train_key in (("cam.head", "cam_high"), ("cam.hand_left", "cam_left_wrist"), ("cam.hand_right", "cam_right_wrist")):
        frame = np.asarray(obs[key])
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError(f"{key} must be a decoded RGB image")
        # Match training geometry. Avoid an additional interpolation for 224x224.
        h, w = frame.shape[:2]
        if (h, w) != (224, 224):
            scale = 224 / max(h, w)
            width, height = max(1,round(w*scale)), max(1,round(h*scale))
            image = Image.fromarray(frame).resize((width,height), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (224,224))
            canvas.paste(image, ((224-width)//2,(224-height)//2))
            frame = np.asarray(canvas)
        cameras[train_key] = np.ascontiguousarray(frame.transpose(2,0,1))
    return {"images": cameras, "state": state, "prompt": prompt}


class G1RollFlow:
    def __init__(self, checkpoint):
        self.cfg = ConfigDict({"model_path": str(checkpoint)})
        cfg = get_config("pi05_g1_rail20_rollflow_v62")
        assets = dataclasses.replace(cfg.data.assets, assets_dir=str(checkpoint / "assets"))
        cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, assets=assets))
        self.policy = create_trained_policy(cfg, checkpoint)
        m = self.policy.metadata["rolling_rtc"]
        if (m["action_layout"],m["action_dim"],m["policy_hz"],m["horizon"],m["chunk_size"]) != ("g1_rail_qpos20",20,30,50,10):
            raise ValueError(f"Unexpected rolling contract {m}")
        self.policy.rolling_rail_observation = observation

    def infer(self, sequence):
        return infer_rolling(self.policy, sequence)

    def reset(self):
        self.policy.reset()

    def prewarm(self):
        episode = uuid4().hex
        obs = {"state": np.zeros(20,np.float32), "language":["pick the apple to the plate"]}
        for key in ("cam.head","cam.hand_left","cam.hand_right"):
            obs[key] = np.zeros((224,224,3),np.uint8)
        try:
            for i in range(2):
                k = 10*i
                req = Request(episode, str(i), i,k,k,k,k,(bool(i),)*10,30.)
                frame = dict(obs=obs, rolling_rtc=req.to_dict(),rolling_rtc_action_layout="g1_rail_qpos20",ref_timestamp=0.,loc_timestamp=0.)
                started = perf_counter()
                result = self.infer([frame])
                assert result["ext"]["rolling_rtc"]["roll/nfe"] in ((4,) if i == 0 else (1, 4))
                print(f"prewarm {i=} seconds={perf_counter()-started:.3f}", flush=True)
        finally:
            self.reset()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--port",type=int,default=5572)
    args=p.parse_args()
    model=G1RollFlow(args.checkpoint)
    model.prewarm()
    config=get_vla_server_config()
    config.max_infer_workers=1
    config.image_pad_and_resize=False
    config.zmq.port=str(args.port)
    config.models.type=type(config.models.type).PI05
    server=VLAServer(config,ZMQServer(config.zmq),model)
    print(f"READY {args.port=} model={args.checkpoint}",flush=True)
    try:
        server.run()
    finally:
        server.close()

if __name__=="__main__":
    main()

