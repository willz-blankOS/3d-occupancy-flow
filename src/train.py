import os
from pathlib import Path
from typing import List

CURR_DIR = Path(__file__).parent
JAX_CACHE_DIR = Path(CURR_DIR.parent, "..", ".jax_cache")

os.environ["XLA_CLIENT_MEM_FRACTION"] = "0.9"
os.environ["XLA_FLAGS"] = (
    '--xla_gpu_triton_gemm_any=true '
    '--xla_gpu_enable_latency_hiding_scheduler=true '
    '--xla_gpu_enable_command_buffer="" '
)
os.environ["JAX_ENABLE_COMPILATION_CACHE"] = 'yes'
os.environ["JAX_COMPILATION_CACHE_DIR"] = JAX_CACHE_DIR.as_posix()
os.environ["TF_CPP_MIN_LOG_LEVEL"]='0'

import random

import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import optax

from flax.metrics import tensorboard

import rerun as rr

from mamba3.mamba3 import Mamba3_Config
from model import Encoder, OccupancyFlowDecoder

from util import sample_raycast

ENV_DIR = Path(CURR_DIR, "..", "data", "2025-11-10-15-53-51")
TENSORBOARD_DIR = Path(CURR_DIR, "..", ".logs", "tensorboard")
RR_DIR = Path(CURR_DIR, "..", ".logs", "rerun")

RPLIDAR_N_POINTS = 1972
RPLIDAR_MIN_ANGLE = -180
RPLIDAR_MAX_ANGLE = 180
RPLIDAR_MAX_DIST = 30
RPLIDAR_MIN_DIST = 0.2

BATCH_SIZE = 32

class EncoderDecoder(nnx.Module):
    def __init__(self, encoder: nnx.Module, decoder: nnx.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def __call__(self, points: List[jax.Array], poses: jax.Array, query: jax.Array, delta: jax.Array):
        representation = self.encoder(points, poses)
        occupancy_logits, flow = self.decoder(representation, query)
        flow = jnp.concatenate([flow, jnp.ones((flow.shape[0], 1))], axis=-1)
        flow_occupancy, _ = self.decoder(representation, query + flow * delta)
        return occupancy_logits, flow_occupancy

def load_env(env_dir: Path):
    """Each scan is separated by 0.05s (50 milliseconds)"""
    point_buffer = []
    poses_buffer = []

    scan_files = os.listdir(Path(env_dir, "scans_lidar_rplidar").as_posix())
    scan_files.sort(key=lambda s: int(s[:-4]))
    for scan_file in scan_files:
        scans = np.load(Path(env_dir, "scans_lidar_rplidar", scan_file))
        pose = np.load(Path(env_dir, "positions", scan_file))
        array_angles = np.linspace(RPLIDAR_MIN_ANGLE, RPLIDAR_MAX_ANGLE, num=RPLIDAR_N_POINTS)
        point_x = scans * np.cos(array_angles)
        point_y = scans * np.sin(array_angles)
        point = np.stack([point_x, point_y], axis=-1)
        point_buffer.append(point)
        poses_buffer.append(pose)

    return jnp.array(point_buffer), jnp.array(poses_buffer)

def build_dataset(points, poses):
    """
    points: (T,L,2)
    poses: ()
    """
    num_points = points.shape[0]

    points = points[num_points%20:]
    poses = poses[num_points%20:]

    # Chunk into 1 second (20 ticks) buffers
    points = jnp.stack(jnp.split(points, 20), axis=1)
    poses = jnp.stack(jnp.split(poses, 20), axis=1)

    rel_time = jnp.linspace(0, 1, 20)
    rel_time = rel_time[None,:].repeat(poses.shape[0], axis=0)

    delta_pose = poses - poses[:,-1,None,:]
    # Concat relative time to poses
    delta_pose = jnp.concatenate([delta_pose, rel_time[:,:,None]], axis=-1)

    return points, delta_pose

def mask_points_by_dist(x, e, center=None):
    """Keep rows of x (shape (L, 2)) whose L2 distance from center is > e."""
    if center is None:
        center = jnp.zeros(2)
    dist = jnp.linalg.norm(x - center, axis=-1)  # shape (L,)
    mask = dist > e                              # shape (L,) boolean
    return x * mask[:,None], mask                               

@jax.jit
def encode(encoder: Encoder, points: jax.Array, poses: jax.Array):
    return encoder(points, poses)

@jax.jit
def decode(decoder: OccupancyFlowDecoder, represenation: jax.Array, query: jax.Array):
    occupancy, _ = decoder(represenation, query)
    return occupancy

@jax.jit
def loss_fn(model, points, poses, queries, delta, lam = 0.1):
    occupancy_logits, flow_occupancy = model(points, poses, queries, delta)
    occupancy_labels = jnp.concatenate([jnp.ones((queries.shape[0]//2, 1)), jnp.zeros((queries.shape[0]//2, 1))], axis=0)
    loss_occupancy = optax.sigmoid_binary_cross_entropy(occupancy_logits, occupancy_labels).mean()
    loss_flow = optax.sigmoid_binary_cross_entropy(flow_occupancy, jax.nn.sigmoid(occupancy_logits)).mean()
    return loss_occupancy + lam * loss_flow

if __name__ == "__main__":
    rr.init("occupancy_map")
    server_uri = rr.serve_grpc(grpc_port=9089)
    rr.serve_web_viewer(connect_to=server_uri)
    print(f"Rerun uri: {server_uri}")
    #os.remove(Path(RR_DIR, "occupancy.rrd").as_posix())
    #rr.save(Path(RR_DIR, "occupancy.rrd"))

    writer = tensorboard.SummaryWriter(TENSORBOARD_DIR.as_posix())

    points, poses = load_env(ENV_DIR)
    points, delta_pose = build_dataset(points, poses)
    points = points / RPLIDAR_MAX_DIST

    # Filter for empty points
    ds_query_points, ds_query_poses = [], []
    for i, chunk in enumerate(points):
        query_points_chnk, query_poses_chnk = [], []
        for j, points_t in enumerate(chunk):
            points_t, mask = mask_points_by_dist(points_t, RPLIDAR_MIN_DIST)
            query_points_t = points_t[mask]
            query_poses_t = delta_pose[i][j]
            query_poses_t = jnp.repeat(query_poses_t[None,:], query_points_t.shape[0], axis=0)

            if (jnp.sum(mask) > 0).all():
                query_points_chnk.append(query_points_t)
                query_poses_chnk.append(query_poses_t)

        query_points_chnk = jnp.concatenate(query_points_chnk, axis=0)
        query_poses_chnk = jnp.concatenate(query_poses_chnk, axis=0)

        ds_query_points.append(query_points_chnk)
        ds_query_poses.append(query_poses_chnk)

    print(f"points shape: {points.shape}")
    print(f"poses shape: {delta_pose.shape}")
    print(f"queries shape: {len(ds_query_points)}")
    print(f"query poses shape: {len(ds_query_poses)}")

    encoder_cfg = Mamba3_Config(
        hidden_dims=128,
        state_dims=16,
        heads=8,
        mlp_inner_dims=480,
        num_mamba_layers=2
    )
    decoder_cfg = Mamba3_Config(
            hidden_dims=128,
            state_dims=16,
            heads=8,
            mlp_inner_dims=480,
            num_mamba_layers=4
    )

    rngs = nnx.Rngs(param=42, default=35)
    encoder = Encoder(encoder_cfg, bottleneck_lens=(16,32), rngs=rngs)
    decoder = OccupancyFlowDecoder(decoder_cfg, bottleneck_lens=(16,32), rngs=rngs)
    model = EncoderDecoder(encoder, decoder)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.warmup_cosine_decay_schedule(
            1e-5, 5e-3, warmup_steps=5_000, decay_steps=30_000, end_value=1e-4
        ))
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    ds_pnts_random = random.Random(35)
    ds_ps_random = random.Random(35)
    ds_queries_random = random.Random(35)
    ds_queries_ps_random = random.Random(35)

    # Randomize order of chunks
    ds_points = list(points)
    ds_poses = list(delta_pose)
    ds_pnts_random.shuffle(list(ds_points))
    ds_ps_random.shuffle(list(ds_poses))
    ds_queries_random.shuffle(ds_query_points)
    ds_queries_ps_random.shuffle(ds_query_poses)

    iterations = 0
    for i, (points, poses, queries, query_poses) in enumerate(zip(ds_points, ds_poses, ds_query_points, ds_query_poses)):
        rr.set_time("TIME_IDX", sequence=i)

        # Randomize order of points
        perm_key = rngs()
        points = jnp.stack(
            [jax.random.permutation(perm_key, points_t) for points_t in points], axis=0
        )

        print(f"processed queries shape: {queries.shape}")
        print(f"processed query poses shape: {query_poses.shape}")

        queries = jax.random.permutation(perm_key, queries)
        query_poses = jax.random.permutation(perm_key, query_poses)

        batch_pos_queries = jnp.array_split(queries, queries.shape[0] // BATCH_SIZE * 2)
        batch_sample_poses = jnp.array_split(query_poses, queries.shape[0] // BATCH_SIZE * 2)

        for pos_queries, sample_poses in zip(batch_pos_queries, batch_sample_poses):
            neg_queries = sample_raycast(rngs(), jnp.zeros_like(pos_queries), pos_queries, 1)
            neg_queries = neg_queries.reshape(pos_queries.shape[0] * 1, -1)

            sample_queries = jnp.concatenate([pos_queries, neg_queries], axis=0)
            sample_poses = jnp.concatenate([sample_poses, sample_poses], axis=0)
            delta = sample_poses[:,-1,None]
            queries = jnp.concatenate([sample_queries, delta], axis=-1)

            loss, grads = jax.value_and_grad(loss_fn)(
                model, points[::5,:], poses[::5,:], queries, random.uniform(0,1), lam=0.1
            )
            optimizer.update(model, grads)

            writer.add_scalar("loss", float(loss), iterations+1)
            iterations += 1

        x, y = jnp.linspace(-1,1,BATCH_SIZE*5), jnp.linspace(-1,1,BATCH_SIZE*5)
        X, Y = jnp.meshgrid(x, y)
        grid = jnp.stack([X, Y, jnp.zeros_like(X)], axis=-1)

        rep = encode(points, poses)
        occupancy_grid = []
        for row in grid:
            occupancy_logits, _ = decode(rep, row)
            occupancy_grid.append(jax.nn.sigmoid(occupancy_logits))
        occupancy_grid = jnp.stack(occupancy_grid, axis=0)

        occupancy_points = grid[occupancy_grid > 0.5]
        occupancy_points = occupancy_points.reshape(occupancy_points.shape[0] * occupancy_points.shape[1], -1)

        rr.log("map/occupancy", rr.Points2D(occupancy_grid))
        rr.log("map/lidar_points", rr.Points2D(points))
        