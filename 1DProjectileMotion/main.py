import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_generator import generate_data
from model import HeightEstimator

torch.manual_seed(42)

device = "cpu" 


##Ground to Ground projectile thrown upward with no horizontal velocity
v0 = 25.0
h0 = 0.0
t_min = 0.0
t_max = 5.0
g = 9.8


data_path = generate_data(v0, h0, t_min, t_max,N=50,noise=0.3)
df = pd.read_csv(data_path)


t_raw = torch.tensor(
    df["t"].values,
    dtype=torch.float32,
    device=device
).reshape(-1, 1)

t_scale = (t_max - t_min)
t_tensor = (t_raw - t_min) / t_scale
t_tensor.requires_grad_(True)


y_raw = torch.tensor(
    df["y"].values,
    dtype=torch.float32,
    device=device
).reshape(-1, 1)

y_mean = y_raw.mean()
y_std  = y_raw.std() + 1e-6
y_tensor = (y_raw - y_mean) / y_std


model = HeightEstimator().to(device)


lr = 1e-4
steps = 12000
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


##physics based scaling
g_scaled  = (g  * t_scale**2) / y_std
v0_scaled = (v0 * t_scale)    / y_std


for step in range(steps):
    optimizer.zero_grad()

    # Forward
    y_pred = model(t_tensor)
    data_loss = nn.MSELoss()(y_pred, y_tensor)

    # First derivative dy/dτ
    y_t = torch.autograd.grad(
        y_pred, t_tensor,
        grad_outputs=torch.ones_like(y_pred),
        create_graph=True
    )[0]

    # Second derivative d²y/dτ²
    y_tt = torch.autograd.grad(
        y_t, t_tensor,
        grad_outputs=torch.ones_like(y_t),
        create_graph=True
    )[0]

    # Physics residual
    physics_loss = torch.mean((y_tt + g_scaled) ** 2)

    # Initial conditions
    initial_height_loss  = (y_pred[0] - (h0 - y_mean) / y_std).pow(2)
    initial_velocity_loss = (y_t[0] - v0_scaled).pow(2)
    initial_loss = initial_height_loss + initial_velocity_loss

    # Total loss
    loss = (
        5.0 * data_loss +
        10.0 * physics_loss +
        10.0 * initial_loss
    )

    # Backprop
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    # Logging
    if step % 500 == 0:
        print(
            f"Step {step:5d} | "
            f"Total: {loss.item():.5f} | "
            f"Data: {data_loss.item():.5f} | "
            f"Physics: {physics_loss.item():.5f} | "
            f"IC: {initial_loss.item():.5f}"
        )


model.eval()
with torch.no_grad():
    y_pred_norm = model(t_tensor)
    y_pred = y_pred_norm * y_std + y_mean
    y_pred = y_pred.cpu().numpy().flatten()


t_np = df["t"].values
y_true = df["y"].values
y_analytic = h0 + v0 * t_np - 0.5 * g * t_np**2

difference = (y_analytic - y_pred)**2

fig,ax = plt.subplots(1,2)

ax[0].plot(t_np, y_true, label="Noisy Data",marker='*')
ax[0].plot(t_np, y_pred, label="PINN Prediction", linewidth=2)
ax[0].plot(t_np, y_analytic, "--", label="Analytic", linewidth=2)
ax[0].set_xlabel("Time (s)")
ax[0].set_ylabel("Height")
ax[0].legend()
ax[0].grid(alpha=0.3)

ax[1].plot(t_np,difference)
ax[1].set_title('Squared Error between Prediction and Analytical solution at each time step')
plt.tight_layout()
plt.show()
