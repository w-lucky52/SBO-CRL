
import numpy as np
import torch
import random
from sklearn.cluster import KMeans
from utils import evaluation

# Fix random seeds
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

# Load existing cached features
img_features = np.load(
    "data/cards/suits_image_embedding.npy"
)
common_texts = np.load(
    "data/cards/suits_common_texts.npy"
)
img_labels = np.loadtxt(
    "data/cards/suits_labels.txt"
)

# Original CRL feature construction
img_features = torch.from_numpy(img_features).float()
common_texts = torch.from_numpy(common_texts).float()

sim_features = img_features @ common_texts.T

sim_features /= torch.norm(
    sim_features, p=2, dim=1, keepdim=True
)

features = sim_features.numpy()
k = len(set(img_labels))

print("Features:", features.shape)
print("Clusters:", k)

# KMeans initialization sensitivity
for n_init in ["auto", 1, 5, 10, 20]:

    print("\n" + "=" * 50)
    print("n_init:", n_init)

    results = []

    for seed in range(20):

        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=n_init
        ).fit(features)

        nmi, ari, _, acc = evaluation.evaluate(
            img_labels, model.labels_
        )

        results.append([
            nmi * 100,
            acc * 100,
            ari * 100
        ])

        print(
            f"Seed {seed:02d}: "
            f"NMI={nmi * 100:.2f}, "
            f"ACC={acc * 100:.2f}, "
            f"ARI={ari * 100:.2f}"
        )

    results = np.array(results)
    mean = results.mean(axis=0)
    std = results.std(axis=0)

    print(
        f"SUMMARY n_init={n_init}: "
        f"NMI={mean[0]:.2f}, "
        f"ACC={mean[1]:.2f}, "
        f"ARI={mean[2]:.2f}"
    )

    print(
        f"STD: "
        f"NMI={std[0]:.2f}, "
        f"ACC={std[1]:.2f}, "
        f"ARI={std[2]:.2f}"
    )

    if n_init == "auto":
        expected = np.array([38.65, 64.57, 35.95])
        if not np.allclose(
            mean.round(2), expected,
            atol=0.001, rtol=0
        ):
            print("Baseline mismatch. Stop diagnosis.")
            break

print("\nDiagnostic experiment finished.")
