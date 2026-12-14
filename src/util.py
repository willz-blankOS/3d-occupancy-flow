import jax

def sample_raycast(key, p1, p2, num_samples):
    """
    Sample points along a ray from p1 to p2.

    Args:
        key: JAX random key.
        p1: Starting point of the ray (3D coordinates).
        p2: Ending point of the ray (3D coordinates).
        num_samples: Number of samples to generate along the ray.
    """
    # Generate random samples along the ray
    B = p1.shape[0]
    t = jax.random.uniform(key, shape=(num_samples, 1), minval=0.0, maxval=1.0)
    samples = p1 + t * (p2 - p1)
    return samples

