
import numpy as np
import torch

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.neuralbandit2 import NeuralBandit2
from algorithms.neuralbandit3 import NeuralBandit3


def main():

    torch.set_num_threads(1)

    context = np.ones(94, dtype=np.float32)
    probability = 0.005 / 7

    default = NeuralBandit1(
        input_dim=94,
        n_arms=7,
        seed=42
    )

    clipped = NeuralBandit1(
        input_dim=94,
        n_arms=7,
        seed=42,
        importance_clip=5.0
    )

    unclipped = NeuralBandit1(
        input_dim=94,
        n_arms=7,
        seed=42,
        importance_clip=None
    )

    default_loss = default.update(
        context, 0, 1, probability
    )

    clipped_loss = clipped.update(
        context, 0, 1, probability
    )

    unclipped_loss = unclipped.update(
        context, 0, 1, probability
    )

    print("Selection probability:", probability)
    print("Clipped importance weight:", 5.0)
    print("Unclipped importance weight:", 1 / probability)

    print("\nDefault loss:", default_loss)
    print("Clipped loss:", clipped_loss)
    print("Unclipped loss:", unclipped_loss)

    ratio = unclipped_loss / clipped_loss

    print("Loss ratio:", ratio)

    assert np.isclose(default_loss, clipped_loss)
    assert np.isclose(ratio, 280.0)

    print("\nNB1 importance clipping test passed.")

    for algorithm in [NeuralBandit2, NeuralBandit3]:

        for clip in [5.0, None]:

            model = algorithm(
                input_dim=94,
                n_arms=7,
                importance_clip=clip,
                seed=42
            )

            assert all(
                member.importance_clip == clip
                for member in model.models
            )

            arm, p = model.select_arm(context)

            loss = model.update(
                context, arm, 1, p
            )

            assert np.isfinite(loss)

            print(
                f"{algorithm.__name__} | "
                f"Clip: {clip} | "
                f"Test passed"
            )

    print("\nAll importance clipping tests passed.")


if __name__ == "__main__":
    main()
