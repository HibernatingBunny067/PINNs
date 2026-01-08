import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_generator import generate_data
from model import twoDProjectileEstimator

torch.manual_seed(42)
device = "cpu"

# PHYSICS PARAMETERS
x0, y0 = 0.0, 0.0
v0 = 20.0
theta_deg = 45.0
theta = np.deg2rad(theta_deg)      

vx = v0 * np.cos(theta)
vy = v0 * np.sin(theta)

g = 9.8
t_min = 0.0
t_max = 2 * vy / g


data_path = generate_data(v0, theta_deg, x0, y0, t_min, t_max,N=50,noise=0.5)
df = pd.read_csv(data_path)


t_raw = torch.tensor(df["t"].values, dtype=torch.float32, device=device).reshape(-1,1)
t_scale = (t_max - t_min)
t_tensor = (t_raw - t_min) / t_scale
t_tensor.requires_grad_(True)


x_raw = torch.tensor(df["x"].values, dtype=torch.float32, device=device).reshape(-1,1)
x_mean = x_raw.mean()
x_std  = x_raw.std() + 1e-6
x_tensor = (x_raw - x_mean) / x_std


y_raw = torch.tensor(df["y"].values, dtype=torch.float32, device=device).reshape(-1,1)
y_mean = y_raw.mean()
y_std  = y_raw.std() + 1e-6
y_tensor = (y_raw - y_mean) / y_std


model = twoDProjectileEstimator().to(device)


lr = 3e-4
steps = 3000
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


g_scaled  = (g  * t_scale**2) / y_std
vx_scaled = (vx * t_scale) / x_std
vy_scaled = (vy * t_scale) / y_std


for step in range(steps):
    optimizer.zero_grad()

    xy_pred = model(t_tensor)          
    x_pred = xy_pred[:, 0:1]
    y_pred = xy_pred[:, 1:2]

    data_loss = nn.MSELoss()(x_pred, x_tensor) + nn.MSELoss()(y_pred, y_tensor)

    x_t = torch.autograd.grad(
        x_pred, t_tensor,
        grad_outputs=torch.ones_like(x_pred),
        create_graph=True
    )[0]

    x_tt = torch.autograd.grad(
        x_t, t_tensor,
        grad_outputs=torch.ones_like(x_t),
        create_graph=True
    )[0]

    y_t = torch.autograd.grad(
        y_pred, t_tensor,
        grad_outputs=torch.ones_like(y_pred),
        create_graph=True
    )[0]

    y_tt = torch.autograd.grad(
        y_t, t_tensor,
        grad_outputs=torch.ones_like(y_t),
        create_graph=True
    )[0]

    #total physics loss
    physics_loss_x = torch.mean(x_tt ** 2)                 # ax = 0
    physics_loss_y = torch.mean((y_tt + g_scaled) ** 2)    # ay = -g
    physics_loss = physics_loss_x + physics_loss_y


    x0_norm = (x0 - x_mean) / x_std
    y0_norm = (y0 - y_mean) / y_std

    ic_pos_x = (x_pred[0] - x0_norm).pow(2)
    ic_pos_y = (y_pred[0] - y0_norm).pow(2)
    ic_vel_x = (x_t[0] - vx_scaled).pow(2)
    ic_vel_y = (y_t[0] - vy_scaled).pow(2)

    initial_loss = ic_pos_x + ic_pos_y + ic_vel_x + ic_vel_y

    # ------------------ TOTAL LOSS
    loss = (
        5.0 * data_loss +
        10.0 * physics_loss +
        10.0 * initial_loss
    )/25.0

    loss.backward()
    # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 500 == 0:
        print(
            f"Step {step:5d} | "
            f"Total {loss.item():.5f} | "
            f"Data {data_loss.item():.5f} | "
            f"Physics {physics_loss.item():.5f} | "
            f"IC {initial_loss.item():.5f}"
        )

model.eval()
with torch.no_grad():
    xy_norm = model(t_tensor)
    x_pred = xy_norm[:,0:1] * x_std + x_mean
    y_pred = xy_norm[:,1:2] * y_std + y_mean

x_pred = x_pred.cpu().numpy().flatten()
y_pred = y_pred.cpu().numpy().flatten()


t_np = df["t"].values
x_true = df["x"].values
y_true = df["y"].values

x_analytic = x0+ vx * t_np
y_analytic = y0+vy * t_np - 0.5 * g * t_np**2


plt.figure(figsize=(7,6))
plt.title('2D Projectile, # of Points:50, Noise: 70%')
plt.plot(x_true, y_true,'r*',label="Data")
plt.plot(x_pred, y_pred, label="PINN", linewidth=2)
plt.plot(x_analytic, y_analytic, "--", label="Analytic", linewidth=2)
plt.plot(x_true,(y_analytic-y_pred)**2,label='Squared Error',color='black')
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
