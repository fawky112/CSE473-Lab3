import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("results", exist_ok=True)


# Function 1

x = np.linspace(-2 * np.pi, 2 * np.pi, 500)
y = np.linspace(-2 * np.pi, 2 * np.pi, 500)

X, Y = np.meshgrid(x, y)

F = np.sin(X)**2 + np.cos(Y)**2

minima = []
maxima = []

for n in range(-3, 4):
    for m in range(-3, 4):

        xmin = n * np.pi
        ymin = np.pi / 2 + m * np.pi

        xmax = np.pi / 2 + n * np.pi
        ymax = m * np.pi

        if x.min() <= xmin <= x.max() and y.min() <= ymin <= y.max():
            minima.append([xmin, ymin])

        if x.min() <= xmax <= x.max() and y.min() <= ymax <= y.max():
            maxima.append([xmax, ymax])

minima = np.array(minima)
maxima = np.array(maxima)

plt.figure(figsize=(9, 7))

plt.contourf(X, Y, F, levels=50, cmap="viridis")
plt.colorbar(label="F(x,y)")
plt.contour(X, Y, F, levels=15, colors="black", alpha=0.3)

plt.scatter(minima[:, 0], minima[:, 1],
            color="cyan", edgecolors="black",
            marker="o", s=70, label="Local Minima")

plt.scatter(maxima[:, 0], maxima[:, 1],
            color="red", edgecolors="black",
            marker="x", s=70, label="Local Maxima")

plt.title("Function 1: sin²(x) + cos²(y)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.axis("equal")
plt.tight_layout()

plt.savefig("results/function_1.png", dpi=300)


# Function 2

x = np.linspace(0, 7, 501)
y = np.linspace(0, 7, 501)

X, Y = np.meshgrid(x, y)

D1 = np.sqrt((X - 2)**2 + (Y - 4)**2)
D2 = np.sqrt((X - 5)**2 + (Y - 2)**2)
D3 = np.sqrt((X - 4)**2 + (Y - 5)**2)

with np.errstate(divide="ignore"):
    G = 9 / D1 + 12 / D2 + 25 / D3

G = np.ma.masked_invalid(G)

singularities = np.array([
    [2, 4],
    [5, 2],
    [4, 5]
])

plt.figure(figsize=(9, 7))

levels = np.geomspace(G.min(), 500, 50)

plt.contourf(X, Y, G, levels=levels,
             cmap="plasma", extend="max")

plt.colorbar(label="G(x,y)")

plt.contour(X, Y, G, levels=levels[::4],
            colors="black", alpha=0.3)

plt.scatter(singularities[:, 0], singularities[:, 1],
            color="red", edgecolors="white",
            marker="X", s=100, label="Singularities")

for px, py in singularities:
    plt.annotate(f"({px}, {py})", (px, py),
                 xytext=(8, 8), textcoords="offset points")

plt.title("Function 2: Weighted Inverse Distances")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.axis("equal")
plt.tight_layout()

plt.savefig("results/function_2.png", dpi=300)


# Function 3

H = D1 / 9 + D2 / 12 + D3 / 25

xmin = 2
ymin = 4

minimum_value = (
    np.sqrt((xmin - 2)**2 + (ymin - 4)**2) / 9
    + np.sqrt((xmin - 5)**2 + (ymin - 2)**2) / 12
    + np.sqrt((xmin - 4)**2 + (ymin - 5)**2) / 25
)

plt.figure(figsize=(9, 7))

plt.contourf(X, Y, H, levels=50, cmap="viridis")
plt.colorbar(label="H(x,y)")

plt.contour(X, Y, H, levels=20,
            colors="black", alpha=0.3)

plt.scatter(xmin, ymin,
            color="red", edgecolors="white",
            marker="o", s=120, label="Global Minimum")

plt.annotate(f"Minimum ({xmin}, {ymin})",
             (xmin, ymin),
             xytext=(10, 10),
             textcoords="offset points",
             color="white")

plt.title("Function 3: Weighted Euclidean Distances")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.axis("equal")
plt.tight_layout()

plt.savefig("results/function_3.png", dpi=300)


# Print Results

print("Function 1:")
print("Minimum value = 0")
print("Maximum value = 2")

print("\nFunction 2:")
print("Singularities: (2,4), (5,2), (4,5)")
print("No finite local maxima or local minima")

print("\nFunction 3:")
print(f"Global minimum position = ({xmin}, {ymin})")
print(f"Global minimum value = {minimum_value:.6f}")
print("No local maxima")

plt.show()