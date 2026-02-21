import dataclasses

import jax
import jax.numpy as jnp
from flax import nnx


@dataclasses.dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class CausalSelfAttention(nnx.Module):
    def __init__(self, config: GPTConfig, *, rngs: nnx.Rngs):
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head
        self.c_attn = nnx.Linear(config.n_embd, 3 * config.n_embd, rngs=rngs)
        self.c_proj = nnx.Linear(config.n_embd, config.n_embd, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        B, T, C = x.shape

        qkv = self.c_attn(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)

        q = q.reshape(B, T, self.n_head, self.head_size).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, self.head_size).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, self.head_size).transpose(0, 2, 1, 3)

        scores = (q @ jnp.swapaxes(k, -2, -1)) * (self.head_size ** -0.5)
        mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))
        scores = jnp.where(mask, scores, jnp.finfo(scores.dtype).min)
        weights = jax.nn.softmax(scores, axis=-1)
        out = weights @ v

        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.c_proj(out)


class MLP(nnx.Module):
    def __init__(self, config: GPTConfig, *, rngs: nnx.Rngs):
        self.c_fc = nnx.Linear(config.n_embd, 4 * config.n_embd, rngs=rngs)
        self.c_proj = nnx.Linear(4 * config.n_embd, config.n_embd, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.c_fc(x)
        x = jax.nn.gelu(x, approximate=True)
        return self.c_proj(x)


class Block(nnx.Module):
    def __init__(self, config: GPTConfig, *, rngs: nnx.Rngs):
        self.ln_1 = nnx.LayerNorm(config.n_embd, rngs=rngs)
        self.attn = CausalSelfAttention(config, rngs=rngs)
        self.ln_2 = nnx.LayerNorm(config.n_embd, rngs=rngs)
        self.mlp = MLP(config, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nnx.Module):
    def __init__(self, config: GPTConfig, *, rngs: nnx.Rngs):
        self.config = config
        self.wte = nnx.Embed(config.vocab_size, config.n_embd, rngs=rngs)
        self.wpe = nnx.Embed(config.block_size, config.n_embd, rngs=rngs)
        self.h = nnx.List([Block(config, rngs=rngs) for _ in range(config.n_layer)])
        self.ln_f = nnx.LayerNorm(config.n_embd, rngs=rngs)

    def __call__(self, idx: jax.Array) -> jax.Array:
        B, T = idx.shape
        assert T <= self.config.block_size

        tok_emb = self.wte(idx)
        pos_emb = self.wpe(jnp.arange(T))
        x = tok_emb + pos_emb

        for block in self.h:
            x = block(x)

        x = self.ln_f(x)
        logits = self.wte.attend(x)
        return logits

    def generate(
        self,
        idx: jax.Array,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        rng_key: jax.Array,
    ) -> jax.Array:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                k = min(top_k, logits.shape[-1])
                top_vals, _ = jax.lax.top_k(logits, k)
                logits = jnp.where(
                    logits < top_vals[:, -1:],
                    jnp.finfo(logits.dtype).min,
                    logits,
                )

            rng_key, sample_key = jax.random.split(rng_key)
            idx_next = jax.random.categorical(sample_key, logits)[:, None]
            idx = jnp.concatenate([idx, idx_next], axis=1)

        return idx

    @classmethod
    def from_pretrained(cls, model_type: str) -> "GPT":
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        from transformers import GPT2LMHeadModel

        print(f"Loading weights from pretrained GPT-2: {model_type}")

        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),
        }[model_type]
        config_args["vocab_size"] = 50257
        config_args["block_size"] = 1024

        config = GPTConfig(**config_args)
        model = cls(config, rngs=nnx.Rngs(0))

        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd = model_hf.state_dict()

        def to_jnp(key):
            return jnp.array(sd[key].detach().cpu().numpy())

        model.wte.embedding.value = to_jnp("transformer.wte.weight")
        model.wpe.embedding.value = to_jnp("transformer.wpe.weight")

        for i in range(config.n_layer):
            p = f"transformer.h.{i}"
            b = model.h[i]

            b.ln_1.scale.value = to_jnp(f"{p}.ln_1.weight")
            b.ln_1.bias.value = to_jnp(f"{p}.ln_1.bias")
            b.ln_2.scale.value = to_jnp(f"{p}.ln_2.weight")
            b.ln_2.bias.value = to_jnp(f"{p}.ln_2.bias")

            b.attn.c_attn.kernel.value = to_jnp(f"{p}.attn.c_attn.weight")
            b.attn.c_attn.bias.value = to_jnp(f"{p}.attn.c_attn.bias")
            b.attn.c_proj.kernel.value = to_jnp(f"{p}.attn.c_proj.weight")
            b.attn.c_proj.bias.value = to_jnp(f"{p}.attn.c_proj.bias")

            b.mlp.c_fc.kernel.value = to_jnp(f"{p}.mlp.c_fc.weight")
            b.mlp.c_fc.bias.value = to_jnp(f"{p}.mlp.c_fc.bias")
            b.mlp.c_proj.kernel.value = to_jnp(f"{p}.mlp.c_proj.weight")
            b.mlp.c_proj.bias.value = to_jnp(f"{p}.mlp.c_proj.bias")

        model.ln_f.scale.value = to_jnp("transformer.ln_f.weight")
        model.ln_f.bias.value = to_jnp("transformer.ln_f.bias")

        print(f"Successfully loaded {model_type}")
        return model

if __name__ == "__main__":
    import tiktoken

    model = GPT.from_pretrained("gpt2")
    enc = tiktoken.get_encoding("gpt2")

    prompt = "Hello, I'm a language model,"
    tokens = enc.encode(prompt)
    idx = jnp.array([tokens])

    rng_key = jax.random.PRNGKey(42)
    generated = model.generate(
        idx, max_new_tokens=30, temperature=0.8, top_k=40, rng_key=rng_key
    )
    print(enc.decode(generated[0].tolist()))
