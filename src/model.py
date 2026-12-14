from typing import List, Tuple

import jax
import jax.numpy as jnp
import flax.nnx as nnx

from mamba3.mamba3 import Mamba3, Mamba3_Config
from mamba3.nn.norm import RMSNorm


class MLP(nnx.Module):
    def __init__(
            self,
            in_features: int,
            hidden_features: int,
            out_features: int,
            param_dtype = jnp.float32,
            *,
            rngs: nnx.Rngs
    ):
        self.fc1 = nnx.Linear(
            in_features=in_features,
            out_features=hidden_features,
            param_dtype=param_dtype,
            rngs=rngs
        )

        self.fc2 = nnx.Linear(
            in_features=hidden_features,
            out_features=out_features,
            param_dtype=param_dtype,
            rngs=rngs
        )

    def __call__(self, x: jax.Array):
        x = self.fc1(x)
        x = jax.nn.swish(x)
        x = self.fc2(x)
        return x

class SwiGLUFFN(nnx.Module):
    def __init__(
        self,
        in_dims: int,
        hidden_dims: int,
        use_bias: bool = True,
        param_dtype = jnp.float32,
        *,
        rngs: nnx.Rngs
    ):
        swiglu_features = (hidden_dims * 2) // 3
        
        self.fc1 = nnx.Linear(
            in_features=in_dims,
            out_features=swiglu_features,
            use_bias=use_bias,
            param_dtype=param_dtype,
            rngs=rngs
        )

        self.fc2 = nnx.Linear(
            in_features=in_dims,
            out_features=swiglu_features,
            use_bias=use_bias,
            param_dtype=param_dtype,
            rngs=rngs
        )

        self.fc3 = nnx.Linear(
            in_features=swiglu_features,
            out_features=in_dims,
            use_bias=use_bias,
            param_dtype=param_dtype,
            rngs=rngs
        )

    def __call__(self, x: jax.Array):
        x1 = self.fc1(x)
        x2 = self.fc2(x)
        x = nnx.silu(x1) * x2
        x = self.fc3(x)
        return x

class Mamba3Block(nnx.Module):
    def __init__(
            self,
            mamba_cfg: Mamba3_Config,
            *,
            rngs: nnx.Rngs
        ):
        super().__init__()
        self.mamba = Mamba3(mamba_cfg, rngs=rngs)
        self.mamba_norm = RMSNorm(mamba_cfg.hidden_dims, rngs=rngs)
        self.ffn = SwiGLUFFN(mamba_cfg.hidden_dims, mamba_cfg.hidden_dims * 4, rngs=rngs)
        self.ffn_norm = RMSNorm(mamba_cfg.hidden_dims, rngs=rngs)

    def __call__(self, x: jax.Array):
        x = x + self.mamba(self.mamba_norm(x))[-1]
        x = x + self.ffn(self.ffn_norm(x))
        return x

class Encoder(nnx.Module):
    def __init__(self, mamba_cfg: Mamba3_Config, bottleneck_lens: Tuple[int, int] = (4, 1), *, rngs: nnx.Rngs):
        self.hidden_dims = mamba_cfg.hidden_dims
        self.bottleneck_lens = bottleneck_lens
        self.bottleneck_len_local, self.bottleneck_len_global = bottleneck_lens

        self.in_proj = nnx.Linear(2, mamba_cfg.hidden_dims, rngs=rngs)
        self.pose_mlp = MLP(
            4, mamba_cfg.hidden_dims // 2, mamba_cfg.hidden_dims, rngs=rngs
        )
        
        self.local_padding = nnx.Param(
            nnx.initializers.normal()(
                rngs(), (self.bottleneck_len_local, mamba_cfg.hidden_dims)
            )
        )
        self.global_padding = nnx.Param(
            nnx.initializers.normal()(
                rngs(), (self.bottleneck_len_global, mamba_cfg.hidden_dims)
            )
        )

        local_mamba_blocks = []
        for _ in range(mamba_cfg.num_mamba_layers):
            local_mamba_blocks.append(Mamba3Block(mamba_cfg, rngs=rngs))
        self.local_mamba_blocks = nnx.List(local_mamba_blocks)

        global_mamba_blocks = []
        for _ in range(mamba_cfg.num_mamba_layers // 2):
            global_mamba_blocks.append(Mamba3Block(mamba_cfg, rngs=rngs))
        self.global_mamba_blocks = nnx.List(local_mamba_blocks)

    def __call__(self, x: jax.Array, delta_poses: jax.Array):      
        x = self.in_proj(x)
        pos_embeddings = self.pose_mlp(delta_poses)[:,None,:]
        x = x + pos_embeddings.repeat(x.shape[1], axis=1)

        local_blocks = jnp.concatenate([
            x, self.local_padding.get_value()[None,:].repeat(x.shape[0], axis=0)
        ], axis=1)

        for mamba_block in self.local_mamba_blocks:
            local_blocks = mamba_block(local_blocks)

        local_blocks = local_blocks[:,-self.bottleneck_len_local:]
        local_blocks = local_blocks.reshape(local_blocks.shape[0] * local_blocks.shape[1], -1)
        x = local_blocks[None,:]

        for mamba_block in self.global_mamba_blocks:
            x = mamba_block(x)

        x = x[0,-self.bottleneck_len_global:]
        representation = jnp.concatenate([x, local_blocks], axis=0)
        
        return representation

class OccupancyFlowDecoder(nnx.Module):
    def __init__(
            self, 
            mamba_cfg: Mamba3_Config, 
            bottleneck_lens: Tuple[int, int] = (3,1),
            *, 
            rngs: nnx.Rngs
        ):
        super().__init__()
        self.bottleneck_len_local, self.bottleneck_len_global = bottleneck_lens

        self.local_embeddings = nnx.Param(
            nnx.initializers.normal()(rngs(), (self.bottleneck_len_local, mamba_cfg.hidden_dims))
        )
        self.global_embeddings = nnx.Param(
            nnx.initializers.normal()(rngs(), (self.bottleneck_len_global, mamba_cfg.hidden_dims))
        )
        self.query_token = nnx.Param(
            nnx.initializers.normal()(rngs(), (1,mamba_cfg.hidden_dims))
        )

        self.query_mlp = MLP(
            3, mamba_cfg.hidden_dims // 2, mamba_cfg.hidden_dims, rngs=rngs
        )

        mamba_blocks = []
        for _ in range(mamba_cfg.num_mamba_layers):
            mamba_blocks.append(Mamba3Block(mamba_cfg, rngs=rngs))
        self.mamba_blocks = nnx.List(mamba_blocks)

        self.head = MLP(
            mamba_cfg.hidden_dims,
            mamba_cfg.hidden_dims * 4,
            3,
            rngs=rngs
        )

    def __call__(self, x: jax.Array, query: jax.Array):
        B, _ = query.shape
        L, _ = x.shape
        L_L = L - self.bottleneck_len_global
        
        local_embeddings = self.local_embeddings.get_value().repeat(
            L_L//self.bottleneck_len_local, axis=0
        )[None,:].repeat(B, axis=0)
        global_embeddings = self.global_embeddings.get_value()[None,:].repeat(
            B, axis=0
        )
        embeddings = jnp.concatenate([local_embeddings, global_embeddings], axis=1)

        x = x[None,:].repeat(B, axis=0)
        x = x + embeddings
        query = self.query_mlp(query)
        query_start_token = self.query_token.get_value()[None,:].repeat(B, axis=0)
        x = jnp.concatenate([x, query_start_token, query[:,None,:]], axis=1)

        for mamba_block in self.mamba_blocks:
            x = x + mamba_block(x)

        query_hat = x[:,-1,:]
        query_hat = self.head(query_hat)
        occupancy = query_hat[:,0,None]
        flow = query_hat[:,1:]

        return occupancy, flow
