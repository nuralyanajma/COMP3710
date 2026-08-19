import numpy as np
import matplotlib.pyplot as plt

# Parameters for the Gaussian
mu_x = 0.0
mu_y = 0.0
sigma_x = 1.0
sigma_y = 1.0

# Create a grid of (x, y) values
x = np.linspace(-5, 5, 300)
y = np.linspace(-5, 5, 300)
X, Y = np.meshgrid(x, y)

# Compute the 2D Gaussian
Z = np.exp(
    -(((X - mu_x) ** 2) / (2 * sigma_x ** 2)
      + ((Y - mu_y) ** 2) / (2 * sigma_y ** 2))
)

# Plot
plt.figure(figsize=(6, 5))
contour = plt.contourf(X, Y, Z, levels=50, cmap="viridis")
plt.colorbar(contour, label="Gaussian Value")

plt.title("2D Gaussian Function")
plt.xlabel("x")
plt.ylabel("y")
plt.axis("equal")

plt.show()