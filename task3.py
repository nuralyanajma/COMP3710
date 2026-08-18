import torch
import matplotlib.pyplot as plt

def generate_barnsley_fern_torch(n_points=200_000, device=None):
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
            
    print(f"Generating on device: {device}")

    transforms = torch.tensor([
        [0.00,  0.00,  0.00, 0.16, 0.00, 0.00],  # f1: Stem
        [0.85,  0.04, -0.04, 0.85, 0.00, 1.60],  # f2: Main leaf
        [0.20, -0.26,  0.23, 0.22, 0.00, 1.60],  # f3: Left leaflet
        [-0.15, 0.28,  0.26, 0.24, 0.00, 0.44]   # f4: Right leaflet
    ], device=device)

    probs = torch.tensor([0.01, 0.85, 0.07, 0.07], device=device)

    choices = torch.multinomial(probs, num_samples=n_points, replacement=True)

    x = torch.zeros(n_points, device=device)
    y = torch.zeros(n_points, device=device)

    
    for i in range(1, n_points):
        rule = transforms[choices[i]]
        a, b, c, d, e, f = rule[0], rule[1], rule[2], rule[3], rule[4], rule[5]
        
        prev_x, prev_y = x[i-1], y[i-1]
        x[i] = a * prev_x + b * prev_y + e
        y[i] = c * prev_x + d * prev_y + f

    x_cpu = x.cpu().numpy()
    y_cpu = y.cpu().numpy()

    plt.figure(figsize=(6, 10))
    plt.scatter(x_cpu, y_cpu, s=0.1, c='forestgreen', marker='.')
    plt.axis('off')
    plt.title(f"Barnsley Fern ({n_points:,} points via PyTorch)", fontsize=10)
    plt.tight_layout()
    plt.show()

generate_barnsley_fern_torch()